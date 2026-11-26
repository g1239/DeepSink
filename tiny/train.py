"""Train an Appendix J tiny model on the matched COCO exposure stream."""

import argparse
import json
import math
import random
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from deepsink.infinity import use_checkout

from .common import (
    Coco,
    atomic_save,
    cache_entry,
    compact_text,
    config,
    encode_text,
    image_transform,
    load_text,
    raster_mask,
    raster_text,
    require_cuda,
)
from .infinity_model import SCALES, build_model


def load_bsq(path, source):
    use_checkout(source)
    import infinity.utils.dist as dist
    from infinity.models.bsq_vae.vae import vae_model

    dist.set_gpu_id(0)
    state = torch.load(path, map_location="cpu", weights_only=False)
    return vae_model(state, "dynamic", 32, 2**32).cuda().eval().requires_grad_(False)


def build_infinity(vae, arm, microbatch, seed):
    position = arm if arm in {"prope50", "nope"} else "baseline"
    model = build_model(vae, microbatch, position)
    if arm in {"fixed", "dynamic"}:
        from .registers import install_registers

        install_registers(model, arm, seed)
    if arm in {"sink_bias", "output_gate"}:
        from .attention_variants import install_remedy

        install_remedy(model, arm)
    return model


def self_correction(vae, strength):
    from infinity.models.bitwise_self_correction import BitwiseSelfCorrection

    options = SimpleNamespace(
        noise_apply_layers=13,
        noise_apply_requant=1,
        noise_apply_strength=strength,
        apply_spatial_patchify=0,
        debug_bsc=0,
    )
    return BitwiseSelfCorrection(vae, options)


def build_llamagen(settings):
    from .llamagen_model import ModelArgs, Transformer

    return Transformer(
        ModelArgs(
            dim=settings["width"],
            n_layer=settings["depth"],
            n_head=settings["heads"],
            caption_dim=2048,
            model_type="t2i",
            cls_token_num=settings["text_slots"],
            block_size=settings["positions"],
        )
    ).cuda()


class InfinityTraining:
    def __init__(self, args, dataset, seed, microbatch):
        self.dataset = dataset
        self.vae = load_bsq(args.vae, args.infinity_source)
        self.model = build_infinity(self.vae, args.arm, microbatch, seed)
        self.tokenizer, self.encoder = load_text(args.text_encoder)
        self.bsc, self.transform = self_correction(self.vae, 0.3), image_transform()
        weights = torch.cat(
            [torch.full((h * w,), 16 / math.sqrt(h * w)) for _, h, w in SCALES]
        ).cuda()
        self.weights = weights / weights.sum()

    @torch.no_grad()
    def prepare(self, rows):
        images = torch.stack(
            [self.transform(self.dataset.image(row[1])) for row in rows]
        ).cuda()
        text = compact_text(
            encode_text(self.tokenizer, self.encoder, [row[3] for row in rows], 512)
        )
        raw = self.vae.encode_for_raw_features(images, scale_schedule=SCALES)[0]
        x, target = self.bsc.flip_requant(SCALES, images, raw, "cuda")
        return text, x, torch.cat(target, dim=1).long()

    def loss(self, text, x, target):
        logits = self.model(text, x, scale_schedule=SCALES)
        logits = logits.reshape(len(x), 521, 32, 2).permute(0, 3, 1, 2)
        loss = F.cross_entropy(logits, target, reduction="none")
        return loss.mean(-1).mul(self.weights).sum(-1).mean()

    def parameter_groups(self, decay):
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        return [
            {"params": [p for p in parameters if p.ndim >= 2], "weight_decay": decay},
            {"params": [p for p in parameters if p.ndim < 2], "weight_decay": 0.0},
        ]


class LlamaGenTraining:
    def __init__(self, args, settings):
        self.cache = args.cache
        self.model = build_llamagen(settings)

    def prepare(self, rows):
        codes = [
            torch.load(cache_entry(self.cache, "codes", row[0]), weights_only=True)
            for row in rows
        ]
        features = [
            torch.load(cache_entry(self.cache, "captions", row[2]), weights_only=True)
            for row in rows
        ]
        text, valid = raster_text(features)
        return torch.stack(codes).cuda().long(), text.cuda(), valid.cuda()

    def loss(self, codes, text, valid):
        return self.model(codes[:, :-1], text, targets=codes, mask=raster_mask(valid))[
            1
        ]

    def parameter_groups(self, decay):
        return [{"params": self.model.parameters(), "weight_decay": decay}]


def train(args, parser):
    shared, settings = config("shared"), config(args.model)
    if args.arm not in settings["arms"]:
        parser.error(f"{args.arm} is unavailable for {args.model}")
    if args.model == "infinity" and (args.vae is None or args.text_encoder is None):
        parser.error("Infinity needs --vae and --text-encoder")
    if args.model == "llamagen" and args.cache is None:
        parser.error("LlamaGen needs --cache from tiny.prepare_llamagen")
    microbatch = settings["microbatch"] if args.microbatch is None else args.microbatch
    end = shared["analysis_updates"] if args.steps is None else args.steps
    if not 0 < end <= shared["schedule_updates"] or microbatch < 1:
        parser.error(
            "Choose a positive microbatch and a step on the configured schedule"
        )
    require_cuda()
    seed = shared["seeds"][args.seed]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset = Coco(args.coco, "train2017")
    if len(dataset.images) != shared["training_images"]:
        raise ValueError("The matched schedule expects the full COCO train2017 split")
    run = (
        InfinityTraining(args, dataset, seed, microbatch)
        if args.model == "infinity"
        else LlamaGenTraining(args, settings)
    )
    model = run.model.train()
    optimizer = torch.optim.AdamW(
        run.parameter_groups(shared["weight_decay"]),
        lr=shared["peak_lr"],
        betas=tuple(settings["betas"]),
        fused=True,
    )
    saved_step, exposure = 0, 0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (saved["architecture"], saved["arm"], saved["seed"]) != (
            args.model,
            args.arm,
            args.seed,
        ):
            raise ValueError("Checkpoint architecture, arm and seed must match")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        saved_step, exposure = saved["step"], saved["exposure"]
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
    if saved_step >= end:
        raise ValueError("The requested endpoint must follow the saved update")
    rows = dataset.stream(exposure, seed)
    batch = shared["batch"]
    total = shared["schedule_updates"]
    warmup = (math.floor if args.model == "infinity" else math.ceil)(
        shared["warmup_fraction"] * total
    )
    checkpoints = {
        math.ceil(epoch * len(dataset.images) / batch)
        for epoch in (2, 5, 10, 20, 40, 60)
    }

    for step in range(saved_step + 1, end + 1):
        schedule_step = step - 1 if args.model == "infinity" else step
        progress = max(0, schedule_step - warmup) / (total - warmup)
        lr = shared["peak_lr"] * min(
            step / warmup, 0.5 * (1 + math.cos(math.pi * progress))
        )
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        size = min(batch, shared["schedule_epochs"] * len(dataset.images) - exposure)
        loss_total = 0.0
        for start in range(0, size, microbatch):
            count = min(microbatch, size - start)
            batch_inputs = run.prepare(list(islice(rows, count)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = run.loss(*batch_inputs)
            weight = count / size
            (weight * loss).backward()
            loss_total += weight * loss.item()
        norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["clip"])
        )
        if not math.isfinite(norm + loss_total):
            raise RuntimeError(f"Nonfinite loss or gradient at update {step}")
        optimizer.step()
        exposure += size
        if step == 1 or step % 25 == 0 or step == end:
            print(
                json.dumps(
                    dict(
                        step=step, exposure=exposure, loss=loss_total, lr=lr, norm=norm
                    )
                ),
                flush=True,
            )
        if (
            step in checkpoints
            or step == end
            or (args.save_every and step % args.save_every == 0)
        ):
            atomic_save(
                dict(
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    architecture=args.model,
                    arm=args.arm,
                    seed=args.seed,
                    step=step,
                    exposure=exposure,
                    torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                    python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(),
                ),
                args.output / f"step-{step:06d}.pt",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("infinity", "llamagen"))
    parser.add_argument("--arm", default="baseline")
    parser.add_argument("--seed", default="A", choices=("A", "B", "C"))
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--infinity-source", type=Path)
    parser.add_argument("--vae", type=Path)
    parser.add_argument("--text-encoder")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    train(parser.parse_args(), parser)


if __name__ == "__main__":
    main()
