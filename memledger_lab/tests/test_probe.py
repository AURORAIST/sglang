import pytest

pytest.importorskip("torch")

import torch
from torch import nn

from memledger_lab.characterization import fork_consistency
from memledger_lab.characterization.layer_probe import (
    LayerProbe,
    analyze,
    divergence,
    first_divergence,
    layer_share,
)
from memledger_lab.characterization.memory_divergence import sessions, tail


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])

    def forward(self, x):
        for layer in self.layers:
            x = torch.tanh(layer(x))
        return x


def capture(model, tokens, length=6):
    probe = LayerProbe(model.layers)
    ids = torch.tensor([tokens[:length]], dtype=torch.float32).unsqueeze(-1).repeat(1, 1, 8)
    return probe.capture(lambda: model(ids))


def test_identical_runs_have_zero_divergence():
    model = Toy()
    tokens = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    left = capture(model, tokens)
    right = capture(model, tokens)
    metrics = divergence(left, right)
    assert [item.layer for item in metrics] == [0, 1, 2, 3]
    assert max(item.max_abs for item in metrics) == 0.0
    assert first_divergence(metrics) is None


def test_a_different_memory_diverges_from_the_first_layer():
    model = Toy()
    tokens = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    other = [0.9, 0.1, 0.7, 0.2, 0.4, 0.3]
    metrics = divergence(capture(model, tokens), capture(model, other))
    assert metrics[0].relative_l2 > 0
    assert first_divergence(metrics) is not None


def test_a_fork_is_bit_identical_by_construction():
    model = Toy()
    tokens = [0.2] * 6
    left = capture(model, tokens)
    fork = capture(model, tokens)
    check = fork_consistency.compare(left, fork)
    assert check.identical is True
    assert check.max_abs == 0.0
    assert fork_consistency.summarize({"A-C": check.to_dict()}).startswith("fork is")


def test_sessions_share_the_query_suffix():
    built = sessions([1, 2, 3], [7, 8], [9, 9])
    assert built["A"][-3:] == [1, 2, 3]
    assert built["B"][-3:] == [1, 2, 3]
    assert built["A"] == built["C"]
    assert built["A"][:2] == [7, 8]


def test_tail_keeps_only_the_query_positions():
    states = [torch.zeros(1, 10, 4), torch.zeros(2, 10, 4)]
    sliced = tail(states, 3)
    assert [tuple(item.shape) for item in sliced] == [(1, 3, 4), (2, 3, 4)]


def test_analyze_reports_first_divergence_per_pair():
    model = Toy()
    a = capture(model, [0.1] * 6)
    b = capture(model, [0.9] * 6)
    result = analyze({"A": a, "B": b, "C": a}, cosine_floor=0.999, l2_ceiling=1e-6)
    assert set(result.first_divergence) == {"A-B", "A-C"}
    assert result.first_divergence["A-C"] is None
    assert result.first_divergence["A-B"] == 0


def test_layer_share_is_a_fraction_of_the_model():
    assert layer_share(3, 40) == pytest.approx(0.075)
    assert layer_share(None, 40) == 0.0
    with pytest.raises(ValueError):
        layer_share(1, 0)


def test_shape_mismatch_is_an_error():
    with pytest.raises(ValueError, match="shapes"):
        divergence([torch.zeros(1, 4)], [torch.zeros(1, 5)])


def test_probe_detects_a_missing_capture():
    class Broken(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])

        def forward(self, x):
            return self.layers[0](x)

    broken = Broken()
    with pytest.raises(RuntimeError, match="captured 1 of 2"):
        LayerProbe(broken.layers).capture(lambda: broken(torch.zeros(1, 2, 8)))
