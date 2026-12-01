"""Shared split/state caches are RPE-agnostic; RPE tensors are variant-keyed."""

from __future__ import annotations

import numpy as np

from piggn_grit_v10.task11_data import (
    _rpe_tensor_cache_path,
    _split_states_cache_path,
    _topo_struct_cache_path,
    _ybus_fingerprint,
)


def test_ybus_fingerprint_stable():
    y = np.eye(3, dtype=np.complex128) * (1 + 2j)
    assert _ybus_fingerprint(y) == _ybus_fingerprint(y.copy())


def test_rpe_cache_paths_differ_by_variant():
    fp = "abc123"
    p4 = _rpe_tensor_cache_path(fp, "a4", 0.5)
    p5 = _rpe_tensor_cache_path(fp, "a5", 0.5)
    p0 = _rpe_tensor_cache_path(fp, "a0", 0.5)
    assert p4 != p5 != p0
    assert "a4" in p4.name and "a5" in p5.name


def test_topo_struct_path_variant_free():
    p = _topo_struct_cache_path("deadbeef", 57)
    assert p.name.startswith("topo_")


class _Net:
    def __init__(self):
        self.ybus = __import__("torch").eye(2, dtype=__import__("torch").complex64)


class _Split:
    def __init__(self):
        self.count = 3
        self.networks = [_Net()]


def test_states_cache_path_uses_tag_not_variant():
    split = _Split()
    a = _split_states_cache_path(split, "train_n_4860_abc")
    b = _split_states_cache_path(split, "train_n_4860_abc")
    assert a == b
    assert a.name.startswith("states_")
