# Infinity-derived attention, Copyright (c) 2024 FoundationVision. See LICENSES/Infinity.txt.
"""Attention variants, installed after shared native initialization with RNG preserved."""

import types

import torch
import torch.nn.functional as F
from torch import nn


def attention_forward(
    self,
    x,
    attn_bias_or_two_vector,
    attn_fn=None,
    scale_schedule=None,
    rope2d_freqs_grid=None,
    scale_ind=0,
):
    from infinity.models.basic import apply_rotary_emb

    assert not self.using_flash and not self.use_flex_attn
    if self.caching:
        scale_ind = self._deepsink_scale_index
    b, l, c = x.shape
    q, k, v = (
        F.linear(
            x,
            self.mat_qkv.weight,
            torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)),
        )
        .view(b, l, 3, self.num_heads, self.head_dim)
        .permute(2, 0, 3, 1, 4)
        .unbind(0)
    )
    if self.cos_attn:
        q = (
            F.normalize(q, dim=-1, eps=1e-12)
            .mul(self.scale_mul_1H11.clamp_max(self.max_scale_mul).exp())
            .contiguous()
        )
        k = F.normalize(k, dim=-1, eps=1e-12).contiguous()
    if rope2d_freqs_grid is not None:
        q, k = apply_rotary_emb(
            q,
            k,
            scale_schedule,
            rope2d_freqs_grid,
            self.pad_to_multiplier,
            self.rope2d_normalized_by_hw,
            scale_ind,
        )
    if self.caching:
        if self.cached_k is not None:
            k = torch.cat((self.cached_k, k), 2)
            v = torch.cat((self.cached_v, v), 2)
        self.cached_k, self.cached_v = k, v
    # Hook receives real keys only. The learned denominator-only bias is added by
    # the kernel so attention/census and interventions share identical arithmetic.
    kernel = getattr(self, "attention_variant_kernel", remedy_kernel)
    gate = None
    if hasattr(self, "output_gate"):
        with torch.autocast(device_type=x.device.type, enabled=False):
            gate = (
                torch.sigmoid(self.output_gate(x.float())).transpose(1, 2).unsqueeze(-1)
            )
    heads = kernel(self, q, k, v, attn_bias_or_two_vector)
    if gate is not None:
        heads = heads * gate
    return self.proj_drop(self.proj(heads.transpose(1, 2).reshape(b, l, c)))


def remedy_kernel(self, q, k, v, mask):
    if hasattr(self, "sink_bias"):
        k = torch.cat((k, torch.zeros_like(k[:, :, :1])), 2)
        v = torch.cat((v, torch.zeros_like(v[:, :, :1])), 2)
        shape = (q.shape[0], q.shape[1], q.shape[2], k.shape[2])
        if mask is None:
            mask = q.new_zeros(shape)
        else:
            assert isinstance(mask, torch.Tensor)
            mask = F.pad(
                mask.expand(shape[0], shape[1], shape[2], shape[3] - 1), (0, 1), value=0
            )
        mask = mask + F.pad(
            self.sink_bias.view(1, -1, 1, 1).expand(*shape[:-1], 1), (shape[-1] - 1, 0)
        )
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=0, scale=self.scale
    )


def install_remedy(model, arm):
    assert arm in ("sink_bias", "output_gate")
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    with torch.random.fork_rng(devices=devices):
        for block in model.unregistered_blocks:
            sa = block.sa
            assert not sa.using_flash and not sa.use_flex_attn
            if arm == "sink_bias":
                sa.sink_bias = nn.Parameter(sa.q_bias.new_zeros(sa.num_heads))
            else:
                sa.output_gate = nn.Linear(
                    sa.mat_qkv.in_features, sa.num_heads, device=sa.q_bias.device
                )
                nn.init.zeros_(sa.output_gate.weight)
                nn.init.constant_(sa.output_gate.bias, 12.0)  # sigmoid=0.9999938558
            sa.forward = types.MethodType(attention_forward, sa)
    return model
