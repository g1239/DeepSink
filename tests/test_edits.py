import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from deepsink.edits import apply_edit, mean_value, shared_value_recovery


@pytest.mark.parametrize(
    ("operation", "fill"), [("mean_v", 3), ("zero_v", 0), ("donor_v", 9)]
)
def test_value_edits_replace_only_selected_slots(operation, fill):
    native = torch.tensor([[[[1.0, 2.0], [4.0, 5.0], [7.0, 8.0]]]])
    slots = torch.tensor([[[False, True, False]]])
    replacement = None if operation == "zero_v" else torch.full_like(native, fill)

    edited, bias = apply_edit(native, slots, operation, replacement=replacement)

    assert bias is None
    assert edited.tolist() == [[[[1, 2], [fill, fill], [7, 8]]]]
    assert native[0, 0, 1].tolist() == [4, 5]


def test_delete_masks_key_and_renormalizes():
    value = torch.tensor([[[[2.0], [100.0], [8.0]]]])
    slots = torch.tensor([[[False, True, False]]])
    edited, bias = apply_edit(value, slots, "delete")
    assert edited is value
    assert bias.tolist() == [[[[0, -torch.inf, 0]]]]

    query = torch.zeros(1, 1, 1, 1)
    key = torch.zeros_like(value)
    output = scaled_dot_product_attention(query, key, edited, attn_mask=bias)
    torch.testing.assert_close(output, torch.tensor([[[[5.0]]]]))
    with pytest.raises(ValueError, match="without keys"):
        apply_edit(value, torch.ones_like(slots), "delete")


def test_cross_image_mean_and_recovery():
    pool = torch.tensor([[1.0, 3.0], [3.0, 5.0], [8.0, 10.0]])
    torch.testing.assert_close(mean_value(pool, exclude=2), torch.tensor([2.0, 4.0]))
    native, mean, zero = (torch.tensor([value]) for value in (4.0, 3.0, 0.0))
    assert shared_value_recovery(native, mean, zero) == 0.75
    assert torch.isnan(shared_value_recovery(native, mean, native))
