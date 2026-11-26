"""Selective K/V-cache interventions used in the paper."""

import torch


def mean_value(pool, *, exclude=None):
    """Mean V at the same layer, branch, head and position over other images.

    Axis 0 indexes the mean bank. Use exclude for a recipient in that bank.
    """
    pool = pool.float()
    if exclude is None:
        if not len(pool):
            raise ValueError("The mean value bank must contain another image")
        return pool.sum(dim=0) / len(pool)
    if not 0 <= exclude < len(pool):
        raise IndexError("Recipient index is outside the value bank")
    if len(pool) == 1:
        raise ValueError("The mean value bank must contain another image")
    return (pool.sum(dim=0) - pool[exclude]) / (len(pool) - 1)


def apply_edit(value, slots, operation, *, replacement=None):
    """Return (edited V, additive mask) for tensors shaped [..., key, channel].

    slots is boolean with the shape of V excluding its channel dimension.
    K stays unchanged. Deletion suppresses selected K/V pairs in the softmax.
    """
    if slots.shape != value.shape[:-1] or slots.dtype != torch.bool:
        raise ValueError("The boolean slot mask must match V's non-channel axes")
    slots = slots.to(value.device)
    if operation == "delete":
        if slots.all(dim=-1).any():
            raise ValueError("Deletion would leave an attention head without keys")
        bias = value.new_zeros((*slots.shape[:-1], 1, slots.shape[-1]))
        return value, bias.masked_fill(slots.unsqueeze(-2), -torch.inf)
    if operation == "zero_v":
        return value.masked_fill(slots.unsqueeze(-1), 0), None
    if operation in {"mean_v", "donor_v"}:
        if replacement is None or replacement.shape != value.shape:
            raise ValueError("Replacement V must match the complete V layout")
        return torch.where(slots.unsqueeze(-1), replacement.to(value), value), None
    raise ValueError(f"Unknown edit: {operation}")


def shared_value_recovery(native, mean, zero):
    """Return R on the supplied output tensors, or NaN for a null zero-V effect."""
    mean_error = torch.linalg.vector_norm((mean - native).float())
    zero_error = torch.linalg.vector_norm((zero - native).float())
    if zero_error <= 1e-12:
        return zero_error.new_full((), torch.nan)
    return 1 - mean_error / zero_error
