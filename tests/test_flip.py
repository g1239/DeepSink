import numpy as np
import pytest
import torch

from deepsink.flip import cell_permutation, compare_cells, encode_pair


@pytest.mark.parametrize(
    ("transform", "expected"),
    [
        ("identity", [0, 1, 2, 3, 4, 5]),
        ("lr", [2, 1, 0, 5, 4, 3]),
        ("ud", [3, 4, 5, 0, 1, 2]),
        ("r180", [5, 4, 3, 2, 1, 0]),
    ],
)
def test_cell_permutation(transform, expected):
    np.testing.assert_array_equal(cell_permutation(2, 3, transform), expected)
    image = torch.arange(6).reshape(1, 1, 2, 3)
    inputs = []

    def tokenizer(pixels):
        inputs.append(pixels.tolist())
        return pixels.square()

    native, transformed = encode_pair(image, tokenizer, transform)
    assert len(inputs) == 2
    assert transformed.flatten().tolist() == [index**2 for index in expected]

    paired = compare_cells(native.flatten(), transformed.flatten(), 2, 3, transform)
    np.testing.assert_array_equal(paired.mirror_cell, np.zeros(6))
    np.testing.assert_array_equal(paired.distinguishable, np.arange(6) != expected)


def test_same_cell_map():
    image = np.array([4, 2, 8, 0])
    paired = compare_cells(image, image, 2, 2)
    np.testing.assert_array_equal(paired.same_cell, np.zeros(4))
    np.testing.assert_array_equal(paired.mirror_cell, [-2, 2, -8, 8])
