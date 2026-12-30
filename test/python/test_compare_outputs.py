#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

import sys

import numpy as np
import pytest
from check_output_sizes_log import check_log_files, run_and_check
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


def test_run_and_check_passes_clean_zero_exit(tmp_path):
    log = tmp_path / "clean.log"
    rc = run_and_check(
        [sys.executable, "-c", "print('ok')"],
        log_path=log,
    )
    assert rc == 0
    assert "ok" in log.read_text(encoding="utf-8")


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_run_and_check_fails_zero_exit_with_verify_output_sizes(tmp_path, stream):
    log = tmp_path / f"{stream}.log"
    code = (
        f"import sys; print('[W:onnxruntime:, VerifyOutputSizes] mismatch', "
        f"file=sys.{stream})"
    )
    rc = run_and_check([sys.executable, "-c", code], log_path=log)
    assert rc != 0
    assert "VerifyOutputSizes" in log.read_text(encoding="utf-8")


def test_run_and_check_preserves_nonzero_exit(tmp_path):
    log = tmp_path / "fail.log"
    rc = run_and_check(
        [sys.executable, "-c", "import sys; sys.exit(3)"],
        log_path=log,
    )
    assert rc == 3


def test_check_log_files_detects_warning(tmp_path):
    clean = tmp_path / "ok.log"
    warn = tmp_path / "warn.log"
    clean.write_text("all good\n", encoding="utf-8")
    warn.write_text(
        "[W:onnxruntime:, ExecutionFrame::VerifyOutputSizes] mismatch\n",
        encoding="utf-8",
    )
    assert check_log_files([clean]) == 0
    assert check_log_files([clean, warn]) == 1
