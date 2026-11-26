import torch

from deepsink.criterion import from_attention, from_qk


def test_count_and_mass_use_all_visible_keys():
    attention = torch.empty(4, 16, dtype=torch.float64)
    attention[:, 0] = 0.25
    attention[:, 1] = torch.tensor([0.75, 0.125, 0.125, 0])
    attention[:, 2] = torch.tensor([0, 0.25, 0.25, 0.25])
    attention[:, 3:] = (1 - attention[:, :3].sum(-1, keepdim=True)) / 13
    stats = from_attention(attention)

    assert stats.mask.tolist() == [True] + [False] * 15
    assert stats.breadth[:3].tolist() == [1, 0.25, 0.75]
    assert stats.mean[:3].tolist() == [0.25, 0.25, 0.1875]
    observed = stats.by_source([1, 3, 12])
    assert observed[:, 0].tolist() == [1, 0, 0]
    assert observed[:, 1].tolist() == [0.25, 0, 0]
    torch.testing.assert_close(
        observed[:, 3].sum(), torch.tensor(1.0, dtype=torch.float64)
    )


def test_half_of_queries_is_sufficient():
    weights = torch.empty(4, 16, dtype=torch.float64)
    weights[:, 0] = torch.tensor([0.5, 0.5, 0, 0])
    weights[:, 1:] = (1 - weights[:, :1]) / 15
    stats = from_attention(weights)
    assert stats.breadth[0] == 0.5
    assert stats.mask.tolist() == [True] + [False] * 15


def test_chunked_softmax_matches_full_visible_keys():
    query = torch.tensor(
        [[[1.0, 0.0], [1.5, 0.0], [2.0, 0.0], [-1.0, 0.0], [0.1, 0.0]]]
    )
    key = torch.zeros((1, 16, 2))
    key[0, 0, 0] = 4
    scale = 0.8

    expected = from_attention(((query * scale) @ key.transpose(-1, -2)).softmax(-1))
    actual = from_qk(query, key, chunk_size=2, scale=scale)

    torch.testing.assert_close(actual.mean, expected.mean)
    torch.testing.assert_close(actual.breadth, expected.breadth)
    torch.testing.assert_close(actual.mask, expected.mask)
    assert actual.mask.sum() == 1
    assert actual.by_source([1, 15])[0, 1, 1] == 0
