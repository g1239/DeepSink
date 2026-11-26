"""Measure the Appendix J matched next-scale and raster endpoints."""

import argparse
import json
from itertools import islice
from math import prod
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from deepsink.edits import apply_edit
from deepsink.flip import cell_permutation

from .common import (
    Coco,
    cache_entry,
    compact_text,
    config,
    encode_text,
    image_transform,
    load_text,
    load_vq,
    raster_text,
    require_cuda,
)
from .infinity_model import SCALES
from .registers import ScaleScan, condition
from .train import build_infinity, build_llamagen, load_bsq, self_correction


class NextScaleProbe:
    """Tiny-model explicit FP32 QK and value readout with frozen BF16 caches."""

    def __init__(self, bias_model):
        self.bias_model = bias_model
        self.reset()

    def reset(self, collect=False, query_start=0, edit=None):
        self.collect, self.query_start, self.edit = collect, query_start, edit
        self.masses, self.sinks, self.biases = [], [], []
        self.layer = 0

    def __call__(self, *, query, key, value, scale, attn_mask, dropout_p):
        if attn_mask is not None or dropout_p:
            raise ValueError("Expected an unmasked scale read")
        return self.attend(query, key, value, scale)

    def variant(self, module, query, key, value, mask):
        if mask is not None:
            raise ValueError("Expected an unmasked scale read")
        bias = module.sink_bias if self.bias_model else None
        return self.attend(query, key, value, module.scale, bias)

    def attend(self, query, key, value, scale, bias=None):
        if self.edit is not None:
            value, _ = apply_edit(value, self.edit[self.layer], "zero_v")
        self.layer += 1
        keys = key.shape[-2]
        with torch.autocast("cuda", enabled=False):
            scores = (
                query.to(value.dtype).float()
                @ key.to(value.dtype).float().transpose(-1, -2)
            ) * scale
            if bias is not None:
                scores = torch.cat(
                    (scores, bias.view(1, -1, 1, 1).expand(*scores.shape[:-1], 1)),
                    dim=-1,
                )
            probabilities = scores.softmax(-1)
            physical = probabilities[..., :keys]
            if self.collect:
                read = physical[..., self.query_start :, :]
                mass = read.mean(-2)
                sink = ((read * keys).mean(-2) >= 4) & (
                    (read * keys > 2).float().mean(-2) >= 0.5
                )
                self.masses.append(mass)
                self.sinks.append(sink)
                if bias is not None:
                    self.biases.append(
                        probabilities[..., self.query_start :, -1].mean(-1)
                    )
            return (physical @ value.float()).to(value.dtype)

    def statistics(self):
        return torch.stack(self.masses, dim=1), torch.stack(self.sinks, dim=1)


def next_scale(model, text, x, targets, arm, flip_step, intervention):
    from infinity.models import basic

    mode = arm if arm in {"fixed", "dynamic"} else "none"
    probe = NextScaleProbe(arm == "sink_bias")
    sizes = [prod(shape) for shape in SCALES]
    cond, guided, cross, start = condition(model, text, False)
    with torch.autocast("cuda", enabled=False):
        embedded = [
            model.word_embed(model.norm0_ve(part.float()))
            for part in x.split(sizes[1:], dim=1)
        ]
    scan = ScaleScan(model, cond, guided, cross, SCALES, mode)
    attention = [block.sa for block in model.unregistered_blocks]
    result = {}
    try:
        if arm in {"sink_bias", "output_gate"}:
            for layer in attention:
                layer.attention_variant_kernel = probe.variant
        with patch.object(basic, "slow_attn", probe):
            for read, visual in enumerate((start, *embedded)):
                final = read == len(sizes) - 1
                query_start = (
                    4 if mode == "dynamic" or (mode == "fixed" and read == 0) else 0
                )
                probe.reset(collect=final or read == flip_step, query_start=query_start)
                if final and intervention:
                    history = [(layer.cached_k, layer.cached_v) for layer in attention]
                    state = scan.state, scan.offset, scan.old_register_offset
                logits = scan.step(visual, read)
                if not probe.collect:
                    continue
                mass, sink = probe.statistics()
                indices = torch.arange(sum(sizes[: read + 1]), device=x.device)
                if mode == "fixed":
                    indices += 4
                if mode == "dynamic":
                    indices[-sizes[read] :] += 4
                if read == flip_step:
                    result["flip"] = sink[..., indices[1:5]]
                if final:
                    result.update(
                        mass=mass, sink=sink, early=indices[:5], visual=indices
                    )
                    if probe.biases:
                        result["bias"] = torch.stack(probe.biases, dim=1).mean()
                    if intervention:
                        selected = torch.zeros_like(sink)
                        selected[..., indices[:5]] = sink[..., indices[:5]]
                        scan.state, scan.offset, scan.old_register_offset = state
                        for layer, (key, value) in zip(attention, history):
                            layer.cached_k, layer.cached_v = key, value
                        probe.reset(edit=selected.unbind(dim=1))
                        changed = scan.step(visual, read)
                        target = targets[:, -sizes[read] :]
                        result["delta_nll"] = bit_nll(changed, target) - bit_nll(
                            logits, target
                        )
    finally:
        scan.close()
        if arm in {"sink_bias", "output_gate"}:
            for layer in attention:
                del layer.attention_variant_kernel
    return result


def bit_nll(logits, target):
    return F.cross_entropy(logits.float().reshape(-1, 2), target.flatten()) * 32


def raster_forward(model, hidden, valid, start=0, history=None, edits=None):
    """Read one window with immutable preceding K/V, or run a full causal pass."""
    from .llamagen_model import apply_rotary_emb

    batch, length, width = hidden.shape
    device = hidden.device
    positions = torch.arange(start, start + length, device=device)
    key_positions = torch.arange(start + length, device=device)
    allowed = (key_positions <= positions[:, None]).expand(batch, -1, -1).clone()
    allowed[:, :, :120] &= valid[:, None, :]
    allowed[:, torch.arange(length, device=device), positions] = True
    allowed = allowed[:, None]
    freqs = model.freqs_cis.to(device)[positions]
    cache, masses, sinks = [], [], []
    for index, layer in enumerate(model.layers):
        attention = layer.attention
        q, k, v = attention.wqkv(layer.attention_norm(hidden)).split(width, dim=-1)
        q, k, v = (
            tensor.reshape(batch, length, attention.n_head, attention.head_dim)
            for tensor in (q, k, v)
        )
        q = apply_rotary_emb(q, freqs).transpose(1, 2)
        k = apply_rotary_emb(k, freqs).transpose(1, 2)
        v = v.transpose(1, 2)
        if history is not None:
            k = torch.cat((history[index][0][..., :start, :], k), dim=-2)
            v = torch.cat((history[index][1][..., :start, :], v), dim=-2)
        cache.append((k, v))
        if edits is not None:
            v, _ = apply_edit(v, edits[:, index], "zero_v")
        with torch.autocast("cuda", enabled=False):
            scores = (q.float() @ k.float().transpose(-1, -2)) / 8
            probabilities = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
            if start == 0:
                read = probabilities[..., -32:, :]
                visible = allowed[..., -32:, :]
                relative = read * visible.sum(-1, keepdim=True)
                masses.append(read.mean(-2))
                sinks.append(
                    (relative.mean(-2) >= 4) & ((relative > 2).float().mean(-2) >= 0.5)
                )
            output = (probabilities @ v.float()).to(q.dtype)
        hidden = hidden + attention.wo(
            output.transpose(1, 2).reshape(batch, length, width)
        )
        hidden = hidden + layer.feed_forward(layer.ffn_norm(hidden))
    return model.output(model.norm(hidden)).float(), cache, masses, sinks


def raster(model, codes, text, valid, intervention):
    hidden = torch.cat(
        (
            model.cls_embedding(text, train=False)[:, :120],
            model.tok_embeddings(codes[:, :-1]),
        ),
        dim=1,
    )
    _, history, masses, sinks = raster_forward(model, hidden, valid)
    mass, sink = torch.stack(masses, dim=1), torch.stack(sinks, dim=1)
    result = dict(
        mass=mass,
        sink=sink,
        early=slice(120, 125),
        visual=slice(120, None),
        flip=sink[..., 120:136],
    )
    if intervention:
        slots = torch.zeros_like(sink)
        slots[..., 120:125] = sink[..., 120:125]
        start = hidden.shape[1] - 32
        clean = raster_forward(model, hidden[:, start:], valid, start, history)[0]
        changed = raster_forward(
            model, hidden[:, start:], valid, start, history, slots
        )[0]
        target = codes[:, -32:].flatten()
        result["delta_nll"] = F.cross_entropy(
            changed.flatten(0, 1), target
        ) - F.cross_entropy(clean.flatten(0, 1), target)
    return result


def observation(native, mirrored, height, width, size):
    permutation = torch.as_tensor(
        cell_permutation(height, width).copy(), device=native["mass"].device
    )
    original, flipped = native["flip"], mirrored["flip"]
    asymmetric = original & ~original[..., permutation]
    stay = (asymmetric & flipped).sum()
    move = (asymmetric & flipped[..., permutation]).sum()
    chance = (asymmetric * flipped.float().mean(-1, keepdim=True)).sum()
    mass = native["mass"].masked_fill(~native["sink"], 0)
    early, visual = native["early"], native["visual"]
    return dict(
        early_mass=mass[..., early].sum().item(),
        mass=mass.sum().item(),
        visual_mass=mass[..., visual].sum().item(),
        early_count=native["sink"][..., early].sum().item(),
        count=native["sink"].sum().item(),
        stay=stay.item(),
        mirror=move.item(),
        asymmetric=asymmetric.sum().item(),
        chance=chance.item(),
        nll_change=native["delta_nll"].item() * size,
        bias=native["bias"].item() * size if "bias" in native else 0,
        images=size,
    )


def summarize(rows):
    total = {key: sum(row[key] for row in rows) for key in rows[0]}

    def ratio(numerator, denominator):
        return total[numerator] / total[denominator] if total[denominator] else None

    mass, count = ratio("early_mass", "mass"), ratio("early_count", "count")
    stay, mirror = ratio("stay", "asymmetric"), ratio("mirror", "asymmetric")
    return dict(
        early_mass_share=mass,
        early_count_share=count,
        early_mass_minus_count_pp=100 * (mass - count)
        if mass is not None and count is not None
        else None,
        early_visual_mass_share=ratio("early_mass", "visual_mass"),
        same_cell=stay,
        mirror_cell=mirror,
        stay_minus_mirror=stay - mirror if stay is not None else None,
        row_preserving_chance=ratio("chance", "asymmetric"),
        zero_v_delta_nll_per_position=ratio("nll_change", "images"),
        sink_bias_attention_share=ratio("bias", "images"),
        images=total["images"],
    )


@torch.no_grad()
def evaluate(args, path, architecture, dataset, rows):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["architecture"] != architecture:
        raise ValueError(f"Expected a {architecture} checkpoint")
    arm = checkpoint["arm"]
    transform = image_transform()
    if architecture == "infinity":
        vae = load_bsq(args.vae, args.infinity_source)
        model = build_infinity(
            vae, arm, 8, config("shared")["seeds"][checkpoint["seed"]]
        )
        tokenizer, encoder = load_text(args.text_encoder)
        bsc = self_correction(vae, 0)
        flip_step = 4 if checkpoint["seed"] == "B" else 6
        batch = 8
    else:
        model = build_llamagen(config("llamagen"))
        vq = load_vq(args.vq)
        batch = 16
    model.load_state_dict(checkpoint["model"])
    model.eval()
    results = []
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        images = torch.stack([transform(dataset.image(row[1])) for row in part]).cuda()
        if architecture == "infinity":
            text = compact_text(
                encode_text(tokenizer, encoder, [row[3] for row in part], 512)
            )

            def encode(pixels):
                raw = vae.encode_for_raw_features(pixels, scale_schedule=SCALES)[0]
                x, targets = bsc.flip_requant(SCALES, pixels, raw, "cuda")
                return x, torch.cat(targets, dim=1).long()

            x, target = encode(images)
            flip_x, flip_target = encode(images.flip(-1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native = next_scale(model, text, x, target, arm, flip_step, True)
                mirror = next_scale(
                    model, text, flip_x, flip_target, arm, flip_step, False
                )
            results.append(observation(native, mirror, 2, 2, len(part)))
        else:
            features = [
                torch.load(
                    cache_entry(args.cache, "captions", row[2]), weights_only=True
                )
                for row in part
            ]
            text, valid = (tensor.cuda() for tensor in raster_text(features))
            codes = (
                torch.stack(
                    [
                        torch.load(
                            cache_entry(args.cache, "codes", row[0]), weights_only=True
                        )
                        for row in part
                    ]
                )
                .cuda()
                .long()
            )
            flip_codes = vq.encode(images.flip(-1))[2][-1].reshape_as(codes).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native = raster(model, codes, text, valid, True)
                mirror = raster(model, flip_codes, text, valid, False)
            results.append(observation(native, mirror, 1, 16, len(part)))
    endpoint = {key: checkpoint[key] for key in ("seed", "step", "exposure")}
    return dict(architecture=architecture, arm=arm, **endpoint, **summarize(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--infinity-checkpoint", type=Path, action="append", default=[])
    parser.add_argument("--llamagen-checkpoint", type=Path)
    parser.add_argument("--infinity-source", type=Path)
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--text-encoder")
    parser.add_argument("--vq", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.infinity_checkpoint and args.llamagen_checkpoint is None:
        parser.error("Supply at least one checkpoint")
    if args.infinity_checkpoint and (args.vae is None or args.text_encoder is None):
        parser.error("Infinity measurement needs --vae and --text-encoder")
    if args.llamagen_checkpoint and (args.vq is None or args.cache is None):
        parser.error("LlamaGen measurement needs --vq and --cache")
    require_cuda()
    dataset = Coco(args.coco, "val2017")
    rows = list(islice(dataset.epoch(0, config("shared")["seeds"]["A"]), 64))
    metrics = [
        evaluate(args, path, "infinity", dataset, rows)
        for path in args.infinity_checkpoint
    ]
    if args.llamagen_checkpoint:
        metrics.append(
            evaluate(args, args.llamagen_checkpoint, "llamagen", dataset, rows)
        )
    if len({(row["seed"], row["step"], row["exposure"]) for row in metrics}) != 1:
        raise ValueError(
            "Matched comparisons require the same training seed, step and exposure"
        )
    result = dict(image_ids=[row[0] for row in rows], metrics=metrics)
    encoded = json.dumps(result, indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
