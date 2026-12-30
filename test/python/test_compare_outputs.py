#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

import numpy as np
import pytest
from conftest import compare_outputs


@pytest.mark.parametrize(
    "expected, actual", [((12800, 4), (80, 80, 1, 8)), ((2, 6), (3, 4))]
)
def test_rejects_reshaped_output(expected, actual):
    ref = np.ones(expected, dtype=np.float32)
    ok, report = compare_outputs([ref], [ref.reshape(actual)], ["out"], "reshape")
    assert not ok
    assert f"out: SHAPE MISMATCH {expected} vs {actual}" in report


def test_matching_output():
    ref = np.ones((2, 6), dtype=np.float32)
    ok, _ = compare_outputs([ref], [ref.copy()], ["out"], "matching")
    assert ok


def test_kv_cache_checks_full_shape_but_only_valid_values():
    ref = np.ones((1, 2, 4, 8), dtype=np.float32)
    actual = ref.copy()
    actual[:, :, 2:, :] = -1
    names = ["present.0.key"]
    ok, _ = compare_outputs([ref], [actual], names, "cache", valid_seq=2)
    assert ok
    ok, _ = compare_outputs([ref], [actual[:, :, :2, :]], names, "cache", valid_seq=2)
    assert not ok
