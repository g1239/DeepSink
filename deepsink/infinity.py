"""Lazy adapter for Infinity's native BSQ32 teacher-forced inference."""

import json
import os
import sys
from argparse import Namespace
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MethodType, ModuleType
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.nn.attention import SDPBackend, sdpa_kernel

from .cache import expected_increment, one_step_nll, source_span
from .edits import apply_edit
from .flip import encode_pair

SAMPLER = "sample_with_top_k_top_p_also_inplace_modifying_logits_"


@dataclass(frozen=True)
class InfinityConfig:
    model_path: str
    vae_path: str
    text_encoder: str
    source: str | None = None

    @classmethod
    def load(cls, path=None):
        path = path or os.getenv("DEEPSINK_INFINITY_CONFIG")
        options = json.loads(Path(path).read_text()) if path else {}
        for field in cls.__dataclass_fields__:
            value = os.getenv(f"DEEPSINK_INFINITY_{field.upper()}")
            if value:
                options[field] = value
        return cls(**options)


def use_checkout(source):
    """Make an official source checkout importable when supplied."""
    if source:
        checkout = Path(source).expanduser().resolve()
        if not (checkout / "infinity" / "models").is_dir():
            raise ValueError("Expected an Infinity checkout containing infinity/models")
        if str(checkout) not in sys.path:
            sys.path.insert(0, str(checkout))


def load_infinity(config=None):
    """Load official Infinity-2B and its visual and text tokenizers on CUDA."""
    config = config or InfinityConfig.load()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Infinity-2B analysis requires CUDA with BF16 support")
    use_checkout(config.source)
    from infinity.models import basic
    from infinity.models import infinity as inference
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w
    from tools import run_infinity

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    options = Namespace(
        pn="1M",
        model_path=config.model_path,
        vae_path=config.vae_path,
        vae_type=32,
        model_type="infinity_2b",
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        rope2d_each_sa_layer=1,
        rope2d_normalized_by_hw=2,
        use_scale_schedule_embedding=0,
        text_channels=2048,
        apply_spatial_patchify=0,
        use_flex_attn=0,
        bf16=1,
        checkpoint_type="torch",
        enable_model_cache=0,
        cache_dir="",
    )
    vae = run_infinity.load_visual_tokenizer(options).eval().requires_grad_(False)
    model = correct_cached_rope_offsets(run_infinity.load_transformer(vae, options))
    tokenizer, encoder = run_infinity.load_tokenizer(config.text_encoder)
    schedule = tuple(
        (1, h, w) for _, h, w in dynamic_resolution_h_w[1.0]["1M"]["scales"]
    )

    @torch.inference_mode()
    def condition(prompt):
        return run_infinity.encode_prompt(tokenizer, encoder, prompt, False)

    return InfinityRuntime(model, vae, basic, inference, schedule), condition


def _block_with_scale(self, *args, **kwargs):
    self.sa._deepsink_scale_index = kwargs.get(
        "scale_ind", args[7] if len(args) > 7 else 0
    )
    return self._deepsink_native_forward(*args, **kwargs)


def _self_attention_with_scale(self, *args, **kwargs):
    # The non-fused upstream block omits this argument when calling attention.
    kwargs["scale_ind"] = self._deepsink_scale_index
    return self._deepsink_native_forward(*args, **kwargs)


def correct_cached_rope_offsets(model):
    for block in model.unregistered_blocks:
        if hasattr(block.sa, "_deepsink_scale_index"):
            continue
        block._deepsink_native_forward = block.forward
        block.forward = MethodType(_block_with_scale, block)
        block.sa._deepsink_native_forward = block.sa.forward
        block.sa._deepsink_scale_index = 0
        block.sa.forward = MethodType(_self_attention_with_scale, block.sa)
    return model


def read_image(path, resolution=1024):
    """Read the paper's square center crop as a BCHW tensor in [-1, 1]."""
    with Image.open(path) as source:
        image = source.convert("RGB")
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        crop = image.crop((left, top, left + side, top + side))
        array = np.array(
            crop.resize((resolution, resolution), Image.Resampling.LANCZOS)
        )
    return torch.from_numpy(array).permute(2, 0, 1)[None].float() / 127.5 - 1


def _copy_to(value, device, copy=False):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device, copy=copy)
    if isinstance(value, tuple):
        return tuple(_copy_to(item, device, copy) for item in value)
    return value


@dataclass
class Snapshot:
    read: int
    x: torch.Tensor
    block_condition: torch.Tensor
    cross_attention: tuple
    history: tuple
    head_condition: torch.Tensor | None = None


@dataclass(frozen=True)
class SourceEdit:
    source: int
    operation: str
    masks: dict
    values: dict | None = None


@dataclass
class InfinityRuntime:
    model: torch.nn.Module
    vae: torch.nn.Module
    basic: ModuleType
    inference: ModuleType
    schedule: tuple

    @property
    def device(self):
        return next(self.model.parameters()).device

    @property
    def blocks(self):
        return self.model.unregistered_blocks

    @torch.inference_mode()
    def encode(self, image):
        """Encode one preprocessed image to native [1, t, h, w, 32] bit targets."""
        if image.shape[:2] != (1, 3):
            raise ValueError("Expected one RGB image")
        features = self.vae.encode_for_raw_features(
            image.to(self.device), self.schedule
        )[0]
        _, _, bits, _, _, _ = self.vae.quantizer(features, scale_schedule=self.schedule)
        if len(bits) != len(self.schedule):
            raise RuntimeError("Tokenizer and generation scale counts differ")
        return tuple(
            value.reshape(1, *grid, 32).detach().cpu().long()
            for value, grid in zip(bits, self.schedule)
        )

    def encode_mirror(self, image, transform="lr"):
        return encode_pair(image, self.encode, transform)

    def _infer(self, condition, targets, last_read, cfg, temperature, seed):
        self.model.autoregressive_infer_cfg(
            vae=self.vae,
            scale_schedule=self.schedule,
            label_B_or_BLT=condition,
            B=1,
            g_seed=seed,
            cfg_list=[cfg] * len(self.schedule),
            tau_list=[temperature] * len(self.schedule),
            top_k=0,
            top_p=0,
            returns_vemb=1,
            cfg_insertion_layer=[0],
            vae_type=32,
            ret_img=False,
            inference_mode=True,
            sampling_per_bits=1,
            trunk_scale=last_read + 1,
            gt_leak=last_read if targets is not None else 0,
            gt_ls_Bl=targets,
        )

    @torch.inference_mode()
    def sample_history(self, condition, *, cfg=3.0, temperature=0.5, seed=0):
        """Return all targets from a native sampled trajectory for later replay."""
        original = getattr(self.inference, SAMPLER)
        targets = []

        def sample(*args, **kwargs):
            bits = original(*args, **kwargs)
            targets.append(bits.reshape(1, *self.schedule[len(targets)], 32).cpu())
            return bits

        with patch.object(self.inference, SAMPLER, sample), self._inference_context():
            self._infer(condition, None, len(self.schedule) - 1, cfg, temperature, seed)
        return tuple(targets)

    @contextmanager
    def _inference_context(self):
        try:
            with (
                torch.inference_mode(),
                torch.autocast(self.device.type, dtype=torch.bfloat16),
            ):
                yield
        finally:
            for block in self.blocks:
                block.sa.kv_caching(False)

    @contextmanager
    def _tap(self, active_read, observe=None, edit=None, matched_kernel=False):
        """Hook the non-flash native self-attention call with explicit layer identity."""
        if any(block.sa.using_flash or block.sa.use_flex_attn for block in self.blocks):
            raise RuntimeError("The lens requires Infinity's native SDPA path")
        kernel = self.basic.slow_attn
        layer = None

        def entering(index):
            def hook(*_):
                nonlocal layer
                layer = index

            return hook

        def attention(*, query, key, value, scale, attn_mask, dropout_p):
            read = active_read()
            if attn_mask is not None or dropout_p:
                raise RuntimeError("Expected unmasked next-scale inference")
            if observe is not None:
                observe(read, layer, query, key, value, scale)
            bias = None
            if edit is not None and layer in edit.masks:
                span = source_span(self.schedule, edit.source)
                slots = torch.zeros(
                    value.shape[:-1], dtype=torch.bool, device=value.device
                )
                local_mask = edit.masks[layer].to(value.device)
                if local_mask.shape != slots[0, :, span].shape:
                    raise ValueError(
                        "Source masks must be [head, source slot] for branch 0"
                    )
                slots[0, :, span] = local_mask
                replacement = None
                if edit.operation in {"mean_v", "donor_v"}:
                    if edit.values is None:
                        raise ValueError("Replacement values are required")
                    local = edit.values[layer].to(value)
                    if local.shape != value[0, :, span].shape:
                        raise ValueError("Replacement must match branch-0 source V")
                    replacement = value.clone()
                    replacement[0, :, span] = local
                value, bias = apply_edit(
                    value, slots, edit.operation, replacement=replacement
                )
            if matched_kernel or bias is not None:
                return _masked_attention(kernel, query, key, value, scale, bias)
            return kernel(query=query, key=key, value=value, scale=scale, dropout_p=0)

        with ExitStack() as stack:
            for index, block in enumerate(self.blocks):
                handle = block.sa.register_forward_pre_hook(entering(index))
                stack.callback(handle.remove)
            stack.enter_context(patch.object(self.basic, "slow_attn", attention))
            yield

    @torch.inference_mode()
    def capture(
        self,
        condition,
        targets,
        reads=(),
        *,
        observe=None,
        last_read=None,
        cfg=3.0,
        temperature=0.5,
        seed=0,
    ):
        """Teacher-force native targets and capture requested CPU prefix snapshots.

        observe(read, layer, q, k, v, scale) sees all visible post-RoPE keys.
        Pass an empty reads iterable and a last_read for a streaming census.
        """
        reads = set(reads)
        last = (
            max(reads, default=len(self.schedule) - 1)
            if last_read is None
            else last_read
        )
        if not 0 <= last < len(self.schedule) or any(
            not 0 <= read <= last for read in reads
        ):
            raise ValueError("Reads must be within the requested trajectory")
        if len(targets) != len(self.schedule):
            raise ValueError("Provide one target tensor per scheduled scale")
        targets = _copy_to(tuple(targets), self.device)
        snapshots = {}
        read = 0
        get_logits = self.model.get_logits

        def entering(_module, _args, kwargs):
            if read in reads:
                history = tuple(
                    (block.sa.cached_k, block.sa.cached_v) for block in self.blocks
                )
                x, cond, ca, history = _copy_to(
                    (kwargs["x"], kwargs["cond_BD"], kwargs["ca_kv"], history),
                    "cpu",
                    copy=True,
                )
                snapshots[read] = Snapshot(read, x, cond, ca, history)

        def record_logits(x, condition):
            nonlocal read
            result = get_logits(x, condition)
            if read in snapshots:
                snapshots[read].head_condition = _copy_to(condition, "cpu", copy=True)
            read += 1
            return result

        with ExitStack() as stack:
            stack.enter_context(self._inference_context())
            if observe is not None:
                stack.enter_context(self._tap(lambda: read, observe=observe))
            handle = self.blocks[0].register_forward_pre_hook(
                entering, with_kwargs=True
            )
            stack.callback(handle.remove)
            stack.enter_context(patch.object(self.model, "get_logits", record_logits))
            self._infer(condition, targets, last, cfg, temperature, seed)
        return snapshots

    def replay(self, snapshot, edit=None, *, matched_kernel=False):
        """Read only the captured step from its frozen, teacher-forced prefix."""
        if edit is not None and not 0 <= edit.source <= snapshot.read:
            raise ValueError("The edited source must be visible in this snapshot")
        with (
            self._inference_context(),
            self._tap(lambda: snapshot.read, edit=edit, matched_kernel=matched_kernel),
        ):
            for block, (key, value) in zip(self.blocks, snapshot.history):
                block.sa.kv_caching(True)
                block.sa.cached_k = _copy_to(key, self.device)
                block.sa.cached_v = _copy_to(value, self.device)
            hidden, cond, ca, head = _copy_to(
                (
                    snapshot.x,
                    snapshot.block_condition,
                    snapshot.cross_attention,
                    snapshot.head_condition,
                ),
                self.device,
            )
            for block in self.blocks:
                hidden = block(
                    x=hidden,
                    cond_BD=cond,
                    ca_kv=ca,
                    attn_bias_or_two_vector=None,
                    attn_fn=None,
                    scale_schedule=self.schedule,
                    rope2d_freqs_grid=self.model.rope2d_freqs_grid,
                    scale_ind=snapshot.read,
                )
            return self.model.get_logits(hidden, head).detach()

    @torch.inference_mode()
    def readout(
        self,
        logits,
        target,
        read,
        *,
        cfg=3.0,
        temperature=0.5,
        top_k=None,
        top_p=None,
        seed=0,
    ):
        """Return raw conditional NLL and the sampler's expected BSQ32 update."""
        nll = one_step_nll(logits[:1], target)
        logits = logits.mul(1 / temperature)
        guided = logits[:1] if cfg == 1 else cfg * logits[:1] + (1 - cfg) * logits[1:2]
        if guided.shape[0] != 1 or (cfg != 1 and logits.shape[0] != 2):
            raise ValueError(
                "Logit CFG requires both conditional and unconditional branches"
            )
        guided = guided.reshape(1, -1, 2).contiguous().clone()
        top_k = self.model.top_k if top_k is None else top_k
        top_p = self.model.top_p if top_p is None else top_p
        rng = torch.Generator(device=logits.device).manual_seed(seed)
        getattr(self.inference, SAMPLER)(
            guided, top_k=top_k, top_p=top_p, rng=rng, num_samples=1
        )
        probabilities = guided.softmax(dim=-1).float()
        update = expected_increment(
            self.vae,
            self.schedule,
            read,
            probabilities[..., 1] / probabilities.sum(dim=-1),
        )
        return nll, update


def _masked_attention(kernel, query, key, value, scale, bias):
    """Use the same additive-mask kernel for deletion and its all-kept control."""
    size = key.shape[-2]
    aligned = (size + 7) // 8 * 8
    aligned_bias = value.new_zeros((*value.shape[:-2], 1, aligned))[..., :size]
    if bias is not None:
        aligned_bias.copy_(bias)
    query, key = query.to(value.dtype), key.to(value.dtype)
    if value.is_cuda:
        params = torch.backends.cuda.SDPAParams(
            query, key, value, aligned_bias, 0.0, False, False
        )
        if torch.backends.cuda.can_use_efficient_attention(params):
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                return kernel(
                    query=query,
                    key=key,
                    value=value,
                    scale=scale,
                    attn_mask=aligned_bias,
                )
    with sdpa_kernel(SDPBackend.MATH):
        return torch.cat(
            [
                kernel(
                    query=chunk,
                    key=key,
                    value=value,
                    scale=scale,
                    attn_mask=aligned_bias,
                )
                for chunk in query.split(128, dim=-2)
            ],
            dim=-2,
        )
