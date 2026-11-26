"""Pixel-space mirror controls and row-major cell comparisons."""

from dataclasses import dataclass

import numpy as np

_AXES = {"identity": (), "lr": (-1,), "ud": (-2,), "r180": (-2, -1)}


def transform_image(image, transform):
    """Transform a preprocessed [..., channel, height, width] image tensor."""
    axes = _AXES[transform]
    return image.flip(axes) if axes else image


def encode_pair(image, encode, transform="lr"):
    """Independently tokenize the original and transformed pixels."""
    return encode(image), encode(transform_image(image, transform))


def cell_permutation(height, width, transform="lr"):
    """Map a flattened cell index to its mirror within the same grid."""
    cells = np.arange(height * width).reshape(height, width)
    return np.flip(cells, axis=_AXES[transform]).ravel()


@dataclass(frozen=True)
class CellComparison:
    same_cell: np.ndarray
    mirror_cell: np.ndarray
    distinguishable: np.ndarray


def compare_cells(original, transformed, height, width, transform="lr"):
    """Pointwise transformed-minus-original differences for both hypotheses.

    The arrays may be mass or breadth maps. Index the result by the original
    sink mask to compare hypotheses on the original sink set.
    """
    original, transformed = np.asarray(original), np.asarray(transformed)
    permutation = cell_permutation(height, width, transform)
    if original.shape != transformed.shape or original.shape[-1] != permutation.size:
        raise ValueError("Both inputs must share the same flattened grid")
    return CellComparison(
        transformed - original,
        transformed[..., permutation] - original,
        permutation != np.arange(permutation.size),
    )
