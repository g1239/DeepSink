"""Teacher-forced frozen-cache measurements and age alignment."""

from dataclasses import dataclass
from math import prod, sqrt

import torch
from torch.nn import functional as F

from .criterion import from_qk


def source_span(schedule, source):
    sizes = [prod(grid) for grid in schedule]
    if not 0 <= source < len(sizes):
        raise ValueError("Source is outside the scale schedule")
    start = sum(sizes[:source])
    return slice(start, start + sizes[source])


def age(read, source):
    if not 0 <= source <= read:
        raise ValueError("The source must be visible at the read step")
    return read - source


@dataclass(frozen=True)
class SourceRead:
    read: int
    source: int
    mass: torch.Tensor
    breadth: torch.Tensor
    sinks: torch.Tensor
    value: torch.Tensor

    @property
    def age(self):
        return age(self.read, self.source)


def measure_source(
    read, schedule, source, query, key, value, scale=None, chunk_size=64
):
    """Measure current reads of one source using the whole attention denominator."""
    age(read, source)
    if key.shape[-2] != sum(prod(grid) for grid in schedule[: read + 1]):
        raise ValueError("K must contain every source visible at this read")
    span = source_span(schedule, source)
    result = from_qk(query, key, scale=scale, chunk_size=chunk_size)
    return SourceRead(
        read,
        source,
        result.mean[..., span].cpu(),
        result.breadth[..., span].cpu(),
        result.mask[..., span].cpu(),
        value[..., span, :].detach().cpu().clone(),
    )


def fixed_sink_set(endpoint, *, final_step=12):
    """Reuse the step-12 source-local mask at every read of the same source."""
    if endpoint.read != final_step:
        raise ValueError(f"Expected a sink mask measured at step {final_step}")
    return endpoint.sinks.clone()


def fixed_mass(measurement, mask):
    """Sum attention mass on a fixed set, retaining the head and branch axes."""
    if measurement.mass.shape != mask.shape:
        raise ValueError("The fixed set must use the same source-local slots")
    return measurement.mass.masked_fill(~mask, 0).sum(-1)


def hard_increment(vae, schedule, step, bits):
    quantizer = vae.quantizer
    grid = bits.reshape(1, *schedule[step], quantizer.lfq.codebook_dim)
    code = quantizer.lfq.indices_to_codes(grid, label_type="bit_label")
    if step < len(schedule) - 1:
        return F.interpolate(code, size=schedule[-1], mode=quantizer.z_interplote_up)
    return code


def prefix_sum(vae, schedule, targets, read):
    """Accumulated latent before the source at read is written."""
    device = next(vae.parameters()).device
    return sum(
        hard_increment(vae, schedule, step, bits.to(device))
        for step, bits in enumerate(targets[:read])
    )


def expected_increment(vae, schedule, read, probability_one):
    """Expected BSQ32 update, upsampled to the shared latent grid."""
    quantizer = vae.quantizer
    lfq = quantizer.lfq
    if lfq.codebook_dim != 32 or lfq.num_codebooks != 1:
        raise ValueError("The expected update requires one BSQ32 codebook")
    probabilities = probability_one.reshape(1, *schedule[read], 32).float()
    normalized_mean = (probabilities * 2 - 1) / sqrt(32)
    mean = lfq.project_out(normalized_mean).movedim(-1, 1).contiguous()
    if read < len(schedule) - 1:
        return F.interpolate(mean, size=schedule[-1], mode=quantizer.z_interplote_up)
    return mean


def one_step_nll(logits, target):
    """NLL in nats per bit from one conditional or logit-guided read."""
    return F.cross_entropy(
        logits.double().reshape(-1, 2), target.to(logits.device).long().flatten()
    )


def alignment(delta, reference):
    """Cosine of a donor-V output change with a content direction."""
    delta, reference = delta.flatten().double(), reference.flatten().double()
    delta_norm = torch.linalg.vector_norm(delta)
    reference_norm = torch.linalg.vector_norm(reference)
    if delta_norm <= 1e-12 or reference_norm <= 1e-12:
        return delta_norm.new_full((), torch.nan)
    return torch.dot(delta, reference) / reference_norm / delta_norm


def coarse_reference_alignment(delta, reference, source_width):
    """Cosine in the non-DC DCT band of radius two, clipped by source Nyquist."""
    if delta.shape != reference.shape or delta.shape[-1] != delta.shape[-2]:
        raise ValueError("Both directions must share the same square latent grid")
    width = delta.shape[-1]
    indices = torch.arange(width, device=delta.device, dtype=torch.float64)
    frequencies = indices / 2
    basis = torch.cos((2 * torch.pi / width) * frequencies[:, None] * (indices + 0.5))
    basis *= sqrt(2 / width)
    basis[0] /= sqrt(2)
    radius = torch.hypot(frequencies[:, None], frequencies)
    limit = (source_width - 1) / 2
    band = (
        (radius > 0)
        & (radius <= 2)
        & (frequencies[:, None] <= limit)
        & (frequencies <= limit)
    )
    transformed = [
        (basis @ x.to(basis) @ basis.T)[..., band] for x in (delta, reference)
    ]
    return alignment(*transformed)
