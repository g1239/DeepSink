"""Shared native Infinity initialization and position modes for Appendix J."""

import math

import torch

from deepsink.infinity import correct_cached_rope_offsets

SCALES = [(1, s, s) for s in (1, 2, 4, 6, 8, 12, 16)]


def apply_position_mode(model, mode="baseline"):
    """Keep the native high-frequency half of each axis, without re-spacing it."""
    if mode not in ("baseline", "prope50", "nope"):
        raise ValueError(mode)
    if mode != "baseline":
        replacements = {}
        for key, cache in model.rope2d_freqs_grid.items():
            half = cache.shape[-1] // 2  # 32 complex pairs per spatial axis
            keep = half // 2 if mode == "prope50" else 0
            changed = cache.clone()
            for axis in (0, 1):
                changed[0, ..., axis * half + keep : (axis + 1) * half] = 1
                changed[1, ..., axis * half + keep : (axis + 1) * half] = 0
            replacements[key] = changed
        model.rope2d_freqs_grid = replacements
    return model


def build_model(vae, microbatch=8, position_mode="baseline", device="cuda"):
    from infinity.models.infinity import Infinity
    from infinity.models.init_param import init_weights

    model = Infinity(
        vae,
        text_channels=2048,
        text_maxlen=512,
        embed_dim=512,
        depth=8,
        num_heads=4,
        mlp_ratio=4.0,
        shared_aln=True,
        cos_attn=True,
        rope2d_each_sa_layer=1,
        rope2d_normalized_by_hw=2,
        pn="0.06M",
        train_h_div_w_list=[1.0],
        use_bit_label=1,
        cond_drop_rate=0.1,
        raw_scale_schedule=[1, 2, 4, 6, 8, 12, 16],
        batch_size=microbatch,
        block_chunks=8,
    ).to(device)
    init_weights(model, other_std=math.sqrt(1 / 512 / 3))
    model.special_init(
        aln_init=0.001, aln_gamma_init=5e-6, scale_head=0.02, scale_proj=1
    )
    return correct_cached_rope_offsets(
        fp32_input_interfaces(apply_position_mode(model, position_mode))
    )


def _forward_fp32(self, *args, **kwargs):
    with torch.amp.autocast("cuda", enabled=False):
        return self._deepsink_native_forward(*args, **kwargs)


def fp32_input_interfaces(model):
    """Use the training input precision for both conditional and visual sampling inputs."""
    import types

    for name in ("text_proj_for_sos", "text_proj_for_ca", "word_embed"):
        module = getattr(model, name)
        if not hasattr(module, "_deepsink_native_forward"):
            module._deepsink_native_forward = module.forward
            module.forward = types.MethodType(_forward_fp32, module)
    return model
