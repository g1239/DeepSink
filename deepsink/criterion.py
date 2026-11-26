"""The paper's sink rule over all visible keys."""

from dataclasses import dataclass

import torch
from torch import Tensor

# The census compares relative-to-uniform weights rounded to four decimals.
_QUANTIZATION = 10_000


@dataclass(frozen=True)
class SinkStatistics:
    mean: Tensor
    breadth: Tensor
    mask: Tensor

    def by_source(self, sizes):
        """Reduce the last axis to [source, metric] with leading axes intact.

        Metrics are sink count, sink mass, per-token sink rate and total budget.
        """
        if any(size < 1 for size in sizes) or sum(sizes) != self.mean.shape[-1]:
            raise ValueError("Source sizes must partition the visible keys")
        rows = []
        for mean, mask in zip(
            self.mean.split(sizes, dim=-1), self.mask.split(sizes, dim=-1)
        ):
            count = mask.sum(-1)
            rows.append(
                torch.stack(
                    (
                        count,
                        mean.masked_fill(~mask, 0).sum(-1),
                        count.double() / mean.shape[-1],
                        mean.sum(-1),
                    ),
                    dim=-1,
                )
            )
        return torch.stack(rows, dim=-2)


def from_moments(mean, breadth):
    """Apply the census criterion to per-key query mean and breadth tensors."""
    keys = mean.shape[-1]
    mask = (torch.round(mean * keys * _QUANTIZATION) >= 40_000) & (breadth >= 0.5)
    return SinkStatistics(mean, breadth, mask)


def _accumulate(blocks, queries, keys):
    mass, hits = None, None
    for probabilities in blocks:
        block_mass = probabilities.sum(dim=-2, dtype=torch.float64)
        block_hits = (torch.round(probabilities * keys * _QUANTIZATION) > 20_000).sum(
            dim=-2
        )
        if mass is None:
            mass, hits = block_mass, block_hits
        else:
            mass += block_mass
            hits += block_hits
    return from_moments(mass / queries, hits.double() / queries)


def from_attention(attention: Tensor) -> SinkStatistics:
    """Measure normalized weights in [..., query, visible key] order."""
    queries, keys = attention.shape[-2:]
    if not queries or not keys:
        raise ValueError("At least one query and key are needed")
    return _accumulate((attention,), queries, keys)


@torch.inference_mode()
def from_qk(query: Tensor, key: Tensor, *, scale=None, chunk_size=64) -> SinkStatistics:
    """Query-chunked FP32 softmax with FP64 query sums.

    Q and K are post-position tensors with shape [..., sequence, channel].
    Each query chunk attends to the entire key axis in a single softmax.
    """
    queries, channels = query.shape[-2:]
    keys = key.shape[-2]
    if (
        not queries
        or not keys
        or not channels
        or chunk_size < 1
        or query.shape[:-2] != key.shape[:-2]
        or channels != key.shape[-1]
    ):
        raise ValueError("Incompatible query/key layout or chunk size")
    multiplier = channels**-0.5 if scale is None else scale
    with torch.autocast(device_type=query.device.type, enabled=False):
        transposed_keys = key.float().transpose(-1, -2)

        def probabilities():
            for block in query.split(chunk_size, dim=-2):
                weights = ((block.float() * multiplier) @ transposed_keys).softmax(-1)
                if not torch.isfinite(weights).all():
                    raise ValueError("Nonfinite global attention")
                yield weights

        return _accumulate(probabilities(), queries, keys)
