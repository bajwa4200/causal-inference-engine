import numpy as np
from causalengine.core import partial_corr, causal_score, rank_edges

def test_partial_self_control():
    x = np.linspace(0, 1, 50)
    z = np.linspace(0, 2, 50)
    y = 0.5 * x + 0.5 * z
    assert abs(partial_corr(x, y, z)) < 0.2

def test_causal_positive():
    x = np.arange(20, dtype=float)
    y = np.roll(x, -1)[:-1]
    x = x[:-1]
    assert causal_score(x, y) > 0.5

def test_rank_edges_nonempty():
    d = {"a": np.random.default_rng(0).normal(size=30),
         "b": np.random.default_rng(1).normal(size=30)}
    assert len(rank_edges(d)) >= 2

def test_partial_bounds():
    pc = partial_corr(np.arange(10), np.arange(10) * 2, np.linspace(0, 1, 10))
    assert -1 <= pc <= 1

def test_edge_tuple():
    e = rank_edges({"x": np.arange(15.0), "y": np.arange(15.0) * 2})
    assert len(e[0]) == 3
