from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from deepsink.cache import SourceRead, fixed_mass, fixed_sink_set
from deepsink.infinity import InfinityRuntime, SourceEdit


def test_fixed_final_mask_is_reused_at_earlier_age():
    final = SourceRead(
        12,
        2,
        torch.tensor([0.2, 0.1]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([True, False]),
        torch.empty(2, 1),
    )
    earlier = SourceRead(
        5,
        2,
        torch.tensor([0.05, 0.4]),
        torch.tensor([0.0, 1.0]),
        torch.tensor([False, True]),
        torch.empty(2, 1),
    )

    fixed = fixed_sink_set(final)
    assert earlier.age == 3
    torch.testing.assert_close(fixed_mass(earlier, fixed), torch.tensor(0.05))


def test_one_step_replay_preserves_history_and_unedited_branch():
    basic = SimpleNamespace(slow_attn=F.scaled_dot_product_attention)

    class Attention(nn.Module):
        using_flash = use_flex_attn = False

        def kv_caching(self, enabled):
            self.cached_k = self.cached_v = None

        def forward(self, inputs):
            query = inputs[:, None]
            value = (
                query
                if self.cached_v is None
                else torch.cat((self.cached_v, query), dim=-2)
            )
            self.cached_k = self.cached_v = value
            return basic.slow_attn(
                query=query,
                key=value,
                value=value,
                scale=1,
                attn_mask=None,
                dropout_p=0,
            ).squeeze(1)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.sa = Attention()

        def forward(self, *, x, **_):
            return self.sa(x)

    class Native(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.ones(()))
            self.unregistered_blocks = nn.ModuleList([Block(), Block()])
            self.rope2d_freqs_grid = {}

        def get_logits(self, hidden, condition):
            return torch.cat((-hidden, hidden), dim=-1)

        def autoregressive_infer_cfg(self, *, gt_ls_Bl, gt_leak, trunk_scale, **_):
            assert gt_leak == 1
            for block in self.unregistered_blocks:
                block.sa.kv_caching(True)
            self.outputs = []
            x = torch.ones(2, 1, 1)
            for read in range(trunk_scale):
                for block in self.unregistered_blocks:
                    x = block(x=x, cond_BD=self.anchor, ca_kv=(), scale_ind=read)
                self.outputs.append(self.get_logits(x, self.anchor))
                if read < gt_leak:
                    x = gt_ls_Bl[read].expand_as(x)

    model = Native()
    runtime = InfinityRuntime(
        model, nn.Identity(), basic, SimpleNamespace(), ((1, 1, 1),) * 2
    )
    targets = (torch.full((1, 1, 1), 2.0), torch.zeros(1, 1, 1))
    snapshot = runtime.capture(None, targets, reads=(1,))[1]
    native = runtime.replay(snapshot)
    edited = runtime.replay(
        snapshot, SourceEdit(0, "zero_v", {0: torch.tensor([[True]])})
    )

    torch.testing.assert_close(native, model.outputs[1])
    torch.testing.assert_close(edited[1], native[1])
    assert not torch.equal(edited[0], native[0])
    torch.testing.assert_close(runtime.replay(snapshot), native)
    assert all(block.sa.cached_k is None for block in runtime.blocks)


def test_coarse_band_uses_cycles_per_image():
    from deepsink.cache import coarse_reference_alignment

    samples = torch.arange(16, dtype=torch.float64) + 0.5
    reference = torch.cos(torch.pi * 4 * samples / 16).expand(16, -1)
    detail = torch.cos(torch.pi * 6 * samples / 16).expand(16, -1)
    result = coarse_reference_alignment(
        reference + 3 * detail, reference, source_width=6
    )
    torch.testing.assert_close(result, torch.ones_like(result))
