"""Four s0-phase registers; fixed parallel training or differentiable scale scan.

Caches are normal autograd tensors. Dynamic replacement removes only the previous
four register entries; all historical visual K/V remain attached to the graph.
"""

import random
import types

import torch


def blocks(model):
    return model.unregistered_blocks


def clear_cache(model, enabled):
    for b in blocks(model):
        b.sa.kv_caching(enabled)


def condition(model, labels, drop):
    compact, lens, cu, maximum = labels
    # Native dropout mutates the provided compact tensor; clone to permit replay.
    compact = compact.clone()
    if drop:
        offset = 0
        for length in lens:
            if random.random() < model.cond_drop_rate:
                compact[offset : offset + length] = model.cfg_uncond[:length]
            offset += length
    with torch.amp.autocast("cuda", enabled=False):
        compact = model.text_norm(compact.float()).contiguous()
        cond = model.text_proj_for_sos((compact, cu, maximum)).float().contiguous()
        compact = model.text_proj_for_ca(compact).contiguous()
        compact[0, 0] += model.cfg_uncond[0, 0] * 0
        gss = model.shared_ada_lin(cond).contiguous()
        sos = cond[:, None] + model.pos_start
    return cond, gss, (compact, cu, maximum), sos


def rope_for(model, scales, start, length, registers=0):
    cache = model.rope2d_freqs_grid[str(tuple(scales))]
    visual = cache[..., start : start + length, :]
    if registers:
        visual = torch.cat(
            (
                cache[..., :1, :].expand(*cache.shape[:-2], registers, cache.shape[-1]),
                visual,
            ),
            -2,
        )
    return {str(tuple(scales)): visual}


def run_blocks(model, x, cond_gss, ca, scales, rope, bias=None):
    for i, block in enumerate(blocks(model)):
        x = block(
            x=x,
            cond_BD=cond_gss,
            ca_kv=ca,
            attn_bias_or_two_vector=bias,
            attn_fn=None,
            scale_schedule=scales,
            rope2d_freqs_grid=rope,
            scale_ind=0,
        )
    return x


def parallel_fixed(model, cond, gss, ca, visual, scales):
    """Register and s0 are one causal group; other visual slots keep native order."""
    B, L, _ = visual.shape
    ids = torch.cat(
        [
            torch.full((t * h * w,), i, device=visual.device, dtype=torch.long)
            for i, (t, h, w) in enumerate(scales)
        ]
    )
    regs = model.register_tokens.expand(B, -1, -1)
    x = torch.cat((regs, visual), 1)
    levels = torch.cat((ids.new_zeros(4), ids))
    bias = torch.where(levels[:, None] >= levels[None, :], 0.0, -torch.inf)[
        None, None
    ].to(x)
    x = x + model.lvl_embed(levels)[None]
    x = run_blocks(model, x, gss, ca, scales, rope_for(model, scales, 0, L, 4), bias)
    return model.get_logits(x[:, 4:], cond)


class ScaleScan:
    def __init__(self, model, cond, gss, ca, scales, mode):
        self.model, self.cond, self.gss, self.ca = model, cond, gss, ca
        self.scales, self.mode = scales, mode
        self.state = (
            model.register_tokens.expand(cond.shape[0], -1, -1)
            if mode != "none"
            else None
        )
        self.offset, self.old_register_offset = 0, None
        clear_cache(model, True)

    def step(self, visual, si):
        m = self.model
        n = visual.shape[1]
        use_regs = self.mode == "dynamic" or (self.mode == "fixed" and si == 0)
        if self.mode == "dynamic" and si:
            # Previous layout: [older visual, previous registers, previous visual].
            p = self.old_register_offset
            for block in blocks(m):
                sa = block.sa
                dim = 1 if sa.using_flash else 2
                for name in ("cached_k", "cached_v"):
                    value = getattr(sa, name)
                    setattr(
                        sa,
                        name,
                        torch.cat(
                            (
                                value.narrow(dim, 0, p),
                                value.narrow(dim, p + 4, value.shape[dim] - p - 4),
                            ),
                            dim,
                        ),
                    )
        visual = visual + m.lvl_embed.weight[si]
        if use_regs:
            x = torch.cat((self.state + m.lvl_embed.weight[0], visual), 1)
            self.old_register_offset = self.offset
        else:
            x = visual
        x = run_blocks(
            m,
            x,
            self.gss,
            self.ca,
            self.scales,
            rope_for(m, self.scales, self.offset, n, 4 if use_regs else 0),
        )
        if use_regs:
            self.state = x[:, :4]  # Deliberately no detach: full cross-scale BPTT.
            x = x[:, 4:]
        self.offset += n
        return m.get_logits(x, self.cond)

    def close(self):
        clear_cache(self.model, False)


def scanned(model, cond, gss, ca, visual, scales, mode):
    scan = ScaleScan(model, cond, gss, ca, scales, mode)
    outputs, offset = [], 0
    try:
        for si, (t, h, w) in enumerate(scales):
            n = t * h * w
            outputs.append(scan.step(visual[:, offset : offset + n], si))
            offset += n
    finally:
        scan.close()
    return torch.cat(outputs, 1)


def forward(self, label_B_or_BLT, x_BLC_wo_prefix, scale_schedule):
    cond, gss, ca, sos = condition(self, label_B_or_BLT, self.training)
    with torch.amp.autocast("cuda", enabled=False):
        visual = torch.cat(
            (sos, self.word_embed(self.norm0_ve(x_BLC_wo_prefix.float()))), 1
        )
    if self.register_mode == "fixed":
        return parallel_fixed(self, cond, gss, ca, visual, scale_schedule)
    return scanned(self, cond, gss, ca, visual, scale_schedule, self.register_mode)


def install_registers(model, arm, seed=20261107):
    assert arm in ("fixed", "dynamic")
    assert not model.use_flex_attn and not model.customized_flash_attn
    assert model.add_lvl_embeding_only_first_block == 1
    assert not model.checkpointing, (
        "Cache-mutating scan cannot use block checkpoint recomputation."
    )
    with torch.random.fork_rng(devices=[model.pos_start.device.index]):
        torch.manual_seed(seed + 7319)
        param = torch.empty(1, 4, model.C, device=model.pos_start.device)
        torch.nn.init.trunc_normal_(param, std=(1 / model.C / 3) ** 0.5)
    model.register_tokens = torch.nn.Parameter(param)
    model.register_mode = arm
    model.forward = types.MethodType(forward, model)
    return model
