#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for the ONNX TopK op (values + indices outputs).

Constant K and runtime-input K are both covered. Dynamic output extents exercise
the runtime path that reuses the already-resolved output dimension instead of
reading K from device memory a second time. `largest` and `sorted` are covered.

Outputs are compared bit-exact against the ORT CPU reference (atol=0).
K above 256 runs on the GPU for full contiguous last-axis sorts and on the host
otherwise; both are covered. The NaN cases check the GPU policy directly
because ONNX does not define NaN ordering.
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from framework.comparator import compare_outputs
from framework.onnx_utils import make_model_from_nodes, np_to_onnx_type


def _make_topk_model(
    x_shape: list[int],
    k: int,
    axis: int,
    largest: int,
    sorted_: int,
    dtype=np.float32,
):
    out_shape = list(x_shape)
    out_shape[axis] = k
    X = helper.make_tensor_value_info("x", np_to_onnx_type(dtype), list(x_shape))
    values = helper.make_tensor_value_info("values", np_to_onnx_type(dtype), out_shape)
    indices = helper.make_tensor_value_info(
        "indices", np_to_onnx_type(np.int64), out_shape
    )
    k_init = numpy_helper.from_array(np.array([k], dtype=np.int64), name="k")
    node = helper.make_node(
        "TopK",
        ["x", "k"],
        ["values", "indices"],
        axis=axis,
        largest=largest,
        sorted=sorted_,
    )
    return make_model_from_nodes([node], [X], [values, indices], initializers=[k_init])


def _make_dynamic_topk_model(
    x_shape: list[int],
    axis: int,
    dtype=np.float16,
):
    out_shape = list(x_shape)
    out_shape[axis] = None
    X = helper.make_tensor_value_info("x", np_to_onnx_type(dtype), list(x_shape))
    k = helper.make_tensor_value_info("k", np_to_onnx_type(np.int64), [1])
    values = helper.make_tensor_value_info("values", np_to_onnx_type(dtype), out_shape)
    indices = helper.make_tensor_value_info(
        "indices", np_to_onnx_type(np.int64), out_shape
    )
    node = helper.make_node(
        "TopK",
        ["x", "k"],
        ["values", "indices"],
        axis=axis,
        largest=1,
        sorted=1,
    )
    return make_model_from_nodes([node], [X, k], [values, indices])


def _distinct_rows(rng, rows: int, cols: int) -> np.ndarray:
    """Each row is a shuffled arange -> globally distinct within a row, so
    TopK has no ties to break."""
    out = np.empty((rows, cols), dtype=np.float32)
    for r in range(rows):
        out[r] = rng.permutation(cols).astype(np.float32) + rng.uniform(
            -0.25, 0.25, cols
        ).astype(np.float32)
    return out


class TestTopK:
    def test_topk_dynamic_k_reuses_dynamic_output_extent(self, model_runner):
        x_shape = [2, 3, 257]
        model = _make_dynamic_topk_model(x_shape, axis=2)
        x = (
            np.random.default_rng(607)
            .permutation(np.prod(x_shape))
            .astype(np.float16)
            .reshape(x_shape)
        )
        k = np.array([17], dtype=np.int64)
        actual, expected = model_runner.run_sample(model, [x, k])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("sorted_", [1])
    def test_topk_axis1(self, model_runner, largest, sorted_):
        x_shape = [3, 8]
        k = 3
        model = _make_topk_model(x_shape, k, axis=1, largest=largest, sorted_=sorted_)
        rng = np.random.default_rng(601)
        x = _distinct_rows(rng, x_shape[0], x_shape[1])
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_topk_large_full_sort_f16(self, model_runner):
        """f16 values are represented exactly by the f32 workspace keys."""
        cols = 1024
        model = _make_topk_model(
            [1, cols], cols, axis=1, largest=0, sorted_=1, dtype=np.float16
        )
        x = (
            np.random.default_rng(605)
            .permutation(cols)
            .astype(np.float16)[np.newaxis, :]
        )
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "rows,cols,k",
        [
            (2, 32000, 1),  # argmax / argmin over a vocab row
            (3, 1000, 16),  # one block per row
            (2, 20000, 32),  # rows past 8192 take the chunked two-pass path
            (2, 248320, 128),  # 32 < k <= 256 stays on the two-pass path
            (1, 100000, 256),
            (1, 768, 768),  # k == axis > 256: GPU full sort
            (1, 3072, 1000),  # partial k > 256 runs on the host
            (1, 49152, 1000),
            (2, 12288, 2000),
        ],
    )
    def test_topk_last_axis_vocab(self, model_runner, rows, cols, k, largest):
        model = _make_topk_model([rows, cols], k, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(603)
        x = _distinct_rows(rng, rows, cols)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_large_k_axis0(self, model_runner, largest):
        """k > 256 along a non-last axis (strided rows)."""
        model = _make_topk_model([5000, 3], 941, axis=0, largest=largest, sorted_=1)
        rng = np.random.default_rng(604)
        x = np.ascontiguousarray(_distinct_rows(rng, 3, 5000).T)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_topk_full_k(self, model_runner):
        """k == axis length -> a full sort of each row."""
        x_shape = [4, 5]
        k = 5
        model = _make_topk_model(x_shape, k, axis=1, largest=1, sorted_=1)
        rng = np.random.default_rng(602)
        x = _distinct_rows(rng, x_shape[0], x_shape[1])
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("cols,k", [(18, 18), (1026, 3)])
    def test_topk_small_k_nan_indices(self, model_runner, largest, cols, k):
        x_shape = [1, 2, cols]
        model = _make_topk_model(
            x_shape, k, axis=2, largest=largest, sorted_=1, dtype=np.float16
        )
        x = np.full(x_shape, np.nan, dtype=np.float16)
        x[0, 0, [2, cols - 3]] = [-np.inf, np.inf]
        actual, _ = model_runner.run_sample(model, [x])

        for row in range(x_shape[1]):
            scores = x[0, row]
            ranked_scores = -scores if largest else scores
            expected_indices = sorted(
                range(cols),
                key=lambda i: (
                    bool(np.isnan(scores[i])),
                    0.0 if np.isnan(scores[i]) else float(ranked_scores[i]),
                    i,
                ),
            )[:k]
            np.testing.assert_array_equal(actual[1][0, row], expected_indices)
            np.testing.assert_array_equal(actual[0][0, row], scores[expected_indices])

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_small_k_threshold_handles_nan_and_ties(self, model_runner, largest):
        # A single lane sees these keys in order and fills its local list with
        # a NaN before it sees better, worse, and tied finite candidates.
        block_size = 256
        keys = np.array([5, 4, np.nan, 6, 3, 4, 7, 5], dtype=np.float16)
        x_shape = [1, (len(keys) - 1) * block_size + 1]
        x = np.full(x_shape, np.nan, dtype=np.float16)
        x[0, ::block_size] = keys if largest else -keys
        model = _make_topk_model(
            x_shape, 3, axis=1, largest=largest, sorted_=1, dtype=np.float16
        )
        actual, _ = model_runner.run_sample(model, [x])
        indices = [6 * block_size, 3 * block_size, 0]
        np.testing.assert_array_equal(actual[1][0], indices)
        np.testing.assert_array_equal(actual[0][0], x[0, indices])

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "axis_size,k",
        [
            pytest.param(300, 257, id="partial-k257"),
            pytest.param(257, 257, id="full-axis"),
        ],
    )
    def test_topk_host_non_last_axis_with_ties(
        self, model_runner, axis_size, k, largest
    ):
        model = _make_topk_model([axis_size, 3], k, axis=0, largest=largest, sorted_=1)
        tied = (np.arange(axis_size, dtype=np.float32) // 2).astype(np.float32)
        x = np.stack((tied, np.roll(tied, 7), -tied), axis=1)

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    def test_topk_host_f64_preserves_comparison_precision(self, model_runner):
        x = np.concatenate(
            (
                np.array([1.0, 1.0 + 2.0**-30], dtype=np.float64),
                np.full(256, 2.0, dtype=np.float64),
            )
        )
        model = _make_topk_model(
            [x.size], 257, axis=0, largest=1, sorted_=1, dtype=np.float64
        )

        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("cols", [33, 64, 128, 163, 256, 257, 1024, 9460])
    def test_topk_large_full_sort(self, model_runner, cols, largest):
        """Full sorts cover the short-row and K=256/257 dispatch boundaries."""
        x_shape = [2, cols]
        model = _make_topk_model(x_shape, cols, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(604)
        x = _distinct_rows(rng, x_shape[0], x_shape[1])
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("cols", [33, 128, 256, 512])
    def test_topk_large_full_sort_nan_policy(self, model_runner, largest, cols):
        """Finite values precede NaNs; ties, including NaNs, use lower indices."""
        model = _make_topk_model([1, cols], cols, axis=1, largest=largest, sorted_=1)
        x = (np.arange(cols, dtype=np.float32) % 17)[np.newaxis, :]
        x[0, [3, cols // 2, cols - 1]] = np.nan
        actual, _ = model_runner.run_sample(model, [x])

        expected_indices = sorted(
            range(cols),
            key=lambda i: (
                bool(np.isnan(x[0, i])),
                0.0
                if np.isnan(x[0, i])
                else (-float(x[0, i]) if largest else float(x[0, i])),
                i,
            ),
        )
        np.testing.assert_array_equal(
            actual[1][0], np.asarray(expected_indices, dtype=np.int64)
        )
        finite_count = cols - 3
        assert not np.isnan(actual[0][0, :finite_count]).any()
        assert np.isnan(actual[0][0, finite_count:]).all()

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "rows,cols,k",
        [
            (2, 1280, 150),  # short last-axis row with 32 < k <= 256
            (3, 4000, 100),
            (1, 8192, 256),  # axis at the two-pass threshold, still one block
            (4, 300, 33),  # smallest k past the small-row kernel limit
        ],
    )
    def test_topk_short_row_rank_kernel(self, model_runner, rows, cols, k, largest):
        model = _make_topk_model([rows, cols], k, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(606)
        x = _distinct_rows(rng, rows, cols)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_short_non_last_axis_rank_kernel(self, model_runner, largest):
        """k in the 33..256 range along a strided (non-last) axis."""
        model = _make_topk_model([300, 3], 150, axis=0, largest=largest, sorted_=1)
        rng = np.random.default_rng(607)
        x = np.ascontiguousarray(_distinct_rows(rng, 3, 300).T)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_short_row_ties_rank_kernel(self, model_runner, largest):
        """Ties resolve to the lower index, matching the reference."""
        cols = 1280
        model = _make_topk_model([2, cols], 150, axis=1, largest=largest, sorted_=1)
        tied = (np.arange(cols, dtype=np.float32) // 4).astype(np.float32)
        x = np.stack((tied, np.roll(tied, 11)))
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_short_row_nan_policy_rank_kernel(self, model_runner, largest):
        """Same policy as the full sort: finite values first, then NaNs, with
        ties (NaNs included) by lower index. Half the row is NaN and k exceeds
        the finite count, so NaNs are selected."""
        cols, k = 200, 120
        model = _make_topk_model([1, cols], k, axis=1, largest=largest, sorted_=1)
        x = (np.arange(cols, dtype=np.float32) % 17)[np.newaxis, :]
        x[0, 0::2] = np.nan
        actual, _ = model_runner.run_sample(model, [x])

        def rank_key(i):
            value = x[0, i]
            if np.isnan(value):
                return (1, 0.0, i)
            return (0, -float(value) if largest else float(value), i)

        expected_indices = sorted(range(cols), key=rank_key)[:k]
        np.testing.assert_array_equal(
            actual[1][0], np.asarray(expected_indices, dtype=np.int64)
        )
        finite_count = cols // 2
        assert not np.isnan(actual[0][0, :finite_count]).any()
        assert np.isnan(actual[0][0, finite_count:]).all()

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "rows,cols,k",
        [
            (1, 12000, 150),  # rank two-pass: 3 chunks of 4096
            (2, 12000, 150),  # rows * N at the two-pass work limit
            (3, 12000, 150),  # past the work limit: round-based two-pass
            (1, 8192, 256),
            (2, 5000, 33),  # smallest k past the small-row kernel limit
            (1, 4096, 256),  # widest row ranked in a single pass
            (1, 4097, 256),  # one past it: two-pass, 1-element last chunk
            (1, 32768, 256),  # widest rank two-pass row
            (1, 32769, 150),  # one past it: round-based two-pass
            (1, 30000, 150),
            (2, 20000, 150),  # past the work limit: round-based two-pass
        ],
    )
    def test_topk_rank_two_pass(self, model_runner, rows, cols, k, largest):
        model = _make_topk_model([rows, cols], k, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(608)
        x = _distinct_rows(rng, rows, cols)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "cols,k",
        [
            pytest.param(1280, 150, id="single-pass"),
            pytest.param(12000, 150, id="two-pass"),
        ],
    )
    def test_topk_rank_f16(self, model_runner, cols, k, largest):
        model = _make_topk_model(
            [2, cols], k, axis=1, largest=largest, sorted_=1, dtype=np.float16
        )
        rng = np.random.default_rng(609)
        x = np.stack([rng.permutation(cols) for _ in range(2)]).astype(np.float16)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_rank_two_pass_ties_across_chunks(self, model_runner, largest):
        """Runs of equal values straddle the chunk boundaries; ties must still
        resolve to the lower index."""
        cols = 12000
        model = _make_topk_model([2, cols], 150, axis=1, largest=largest, sorted_=1)
        tied = (np.arange(cols, dtype=np.float32) // 700).astype(np.float32)
        x = np.stack((tied, np.roll(tied, 333)))
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_rank_two_pass_nan_policy(self, model_runner, largest):
        """Finite values first, then NaNs by lower index, as in the full sort.
        Only 100 finite values exist, so k=150 selects 50 NaNs across chunks."""
        cols, k, finite = 6000, 150, 100
        model = _make_topk_model([1, cols], k, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(610)
        x = np.full((1, cols), np.nan, dtype=np.float32)
        positions = np.sort(rng.choice(cols, size=finite, replace=False))
        x[0, positions] = (np.arange(finite) % 17).astype(np.float32)
        actual, _ = model_runner.run_sample(model, [x])

        def rank_key(i):
            value = x[0, i]
            if np.isnan(value):
                return (1, 0.0, i)
            return (0, -float(value) if largest else float(value), i)

        expected_indices = sorted(range(cols), key=rank_key)[:k]
        np.testing.assert_array_equal(
            actual[1][0], np.asarray(expected_indices, dtype=np.int64)
        )
        assert not np.isnan(actual[0][0, :finite]).any()
        assert np.isnan(actual[0][0, finite:]).all()

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_rank_non_last_axis(self, model_runner, largest):
        """Rank selection over a strided axis with several rows."""
        model = _make_topk_model([1500, 5], 100, axis=0, largest=largest, sorted_=1)
        rng = np.random.default_rng(611)
        x = np.ascontiguousarray(_distinct_rows(rng, 5, 1500).T)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("k", [1, 5, 32])
    def test_topk_generic_block_kernel_wide_non_last_axis(
        self, model_runner, k, largest
    ):
        """k <= 32 over a wide strided axis never takes the rank paths: it runs
        the generic block-per-row selection, whose per-thread scan is long
        here and whose outputs are written with a column stride."""
        rows, cols = 3, 20000
        model = _make_topk_model([cols, rows], k, axis=0, largest=largest, sorted_=1)
        rng = np.random.default_rng(612)
        x = np.ascontiguousarray(_distinct_rows(rng, rows, cols).T)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_generic_block_kernel_ties_non_last_axis(self, model_runner, largest):
        """Runs of equal values along a wide strided axis resolve to the lower
        index in the generic block kernel."""
        rows, cols, k = 2, 20000, 32
        model = _make_topk_model([cols, rows], k, axis=0, largest=largest, sorted_=1)
        tied = (np.arange(cols, dtype=np.float32) // 3).astype(np.float32)
        x = np.ascontiguousarray(np.stack((tied, np.roll(tied, 7))).T)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_generic_block_kernel_wide_last_axis(self, model_runner, largest):
        """A last-axis row too wide for the rank and two-pass kernels (62
        chunks * k=150 exceeds the per-thread candidate budget) also falls
        back to the generic block kernel."""
        cols, k = 250000, 150
        model = _make_topk_model([1, cols], k, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(613)
        x = _distinct_rows(rng, 1, cols)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "axis_size,lines,k",
        [
            (2, 100000, 1),  # very short axis, many lines
            (8, 4096, 3),
            (16, 383, 5),  # one line below the thread-per-row threshold
            (16, 384, 5),  # at the threshold
            (32, 2000, 16),
            (64, 70000, 40),  # k > 32 with too many lines for the rank kernel
        ],
    )
    def test_topk_narrow_axis_many_lines(
        self, model_runner, axis_size, lines, k, largest
    ):
        """Many short strided lines are selected one thread per line."""
        model = _make_topk_model(
            [axis_size, lines], k, axis=0, largest=largest, sorted_=1
        )
        rng = np.random.default_rng(614)
        x = np.ascontiguousarray(_distinct_rows(rng, lines, axis_size).T)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_narrow_axis_ties(self, model_runner, largest):
        """Equal values resolve to the lower index in the per-line kernel."""
        axis_size, lines, k = 16, 1000, 5
        model = _make_topk_model(
            [axis_size, lines], k, axis=0, largest=largest, sorted_=1
        )
        rng = np.random.default_rng(615)
        x = rng.integers(0, 4, size=(axis_size, lines)).astype(np.float32)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_narrow_axis_nan_policy(self, model_runner, largest):
        """Finite values first, then NaNs, ties by lower index."""
        axis_size, lines, k = 12, 500, 8
        model = _make_topk_model(
            [axis_size, lines], k, axis=0, largest=largest, sorted_=1
        )
        rng = np.random.default_rng(616)
        x = rng.integers(0, 4, size=(axis_size, lines)).astype(np.float32)
        x[rng.random(x.shape) < 0.5] = np.nan
        actual, _ = model_runner.run_sample(model, [x])

        expected_indices = np.empty((k, lines), dtype=np.int64)
        for col in range(lines):

            def rank_key(i):
                value = x[i, col]
                if np.isnan(value):
                    return (1, 0.0, i)
                return (0, -float(value) if largest else float(value), i)

            expected_indices[:, col] = sorted(range(axis_size), key=rank_key)[:k]
        np.testing.assert_array_equal(actual[1], expected_indices)
        expected_values = np.take_along_axis(x, expected_indices, axis=0)
        np.testing.assert_array_equal(actual[0], expected_values)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_narrow_axis_f16(self, model_runner, largest):
        axis_size, lines, k = 16, 2000, 4
        model = _make_topk_model(
            [axis_size, lines],
            k,
            axis=0,
            largest=largest,
            sorted_=1,
            dtype=np.float16,
        )
        rng = np.random.default_rng(617)
        x = np.stack([rng.permutation(axis_size) for _ in range(lines)]).T
        x = np.ascontiguousarray(x.astype(np.float16))
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "axis_size,k",
        [
            pytest.param(12288, 150, id="max-lds-k150"),
            pytest.param(12288, 256, id="max-lds-k256"),
            pytest.param(12289, 150, id="one-past-max"),
        ],
    )
    def test_topk_rank_single_pass_axis_limit(
        self, model_runner, axis_size, k, largest
    ):
        """The single-pass rank kernel stages the whole axis in LDS, so 12288
        elements (48 KiB) is its largest launch. A non-last axis never takes
        the two-pass path, which makes this size reachable; one element more
        falls back to the generic kernel."""
        model = _make_topk_model([axis_size, 1], k, axis=0, largest=largest, sorted_=1)
        rng = np.random.default_rng(618)
        x = np.ascontiguousarray(_distinct_rows(rng, 1, axis_size).T)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize(
        "rows,axis_size",
        [
            pytest.param(16, 4096, id="budget-exact"),  # rows * N^2 == 2^28
            pytest.param(17, 4096, id="budget-exceeded"),
            pytest.param(5, 7300, id="wide-single-pass"),  # too much work for two-pass
            pytest.param(6, 7300, id="wide-budget-exceeded"),
        ],
    )
    def test_topk_rank_single_pass_budget_limit(
        self, model_runner, rows, axis_size, largest
    ):
        """The single-pass rank kernel is used while rows * N^2 stays within
        2^28 comparisons; just past that the generic kernel takes over."""
        model = _make_topk_model(
            [rows, axis_size], 150, axis=1, largest=largest, sorted_=1
        )
        rng = np.random.default_rng(619)
        x = _distinct_rows(rng, rows, axis_size)
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0, rtol=0)


def _assert_exact(actual, expected):
    """Integer outputs must match bit for bit. compare_outputs works in float64
    with a relative tolerance, which cannot tell 2**60 from 2**60 + 1."""
    assert len(actual) == len(expected)
    for act, exp in zip(actual, expected):
        np.testing.assert_array_equal(act, exp)


# uint16 is tested separately: ORT CPU has no uint16 TopK kernel.
_INT_DTYPES = [np.int8, np.uint8, np.int16, np.int32, np.int64]


class TestTopKInteger:
    """Integer TopK has no device kernel: it runs on the host, comparing each
    value exactly as int64 (a double key would round above 2**53)."""

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_i64_values_differing_above_2_53(self, model_runner, largest):
        base = 2**60
        x = np.array(
            [[base, base + 1, base - 1, base + 1, 0, -base, base + 2]], dtype=np.int64
        )
        model = _make_topk_model(
            [1, x.shape[1]], 5, axis=1, largest=largest, sorted_=1, dtype=np.int64
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("dtype", _INT_DTYPES)
    def test_topk_ties_keep_lowest_index(self, model_runner, dtype, largest):
        x = np.array([[3, 1, 3, 2, 3, 1, 2, 3], [5, 5, 5, 5, 0, 0, 0, 0]], dtype=dtype)
        model = _make_topk_model(
            list(x.shape), 5, axis=1, largest=largest, sorted_=1, dtype=dtype
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_i32_non_last_axis(self, model_runner, largest):
        tied = (np.arange(10, dtype=np.int32) // 2) - 2
        x = np.stack((tied, np.roll(tied, 3), -tied), axis=1)
        model = _make_topk_model(
            list(x.shape), 6, axis=0, largest=largest, sorted_=1, dtype=np.int32
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_i32_extremes(self, model_runner, largest):
        info = np.iinfo(np.int32)
        x = np.array([[info.min, -1, 0, info.max, 1, info.min, info.max]], np.int32)
        model = _make_topk_model(
            list(x.shape), 4, axis=1, largest=largest, sorted_=1, dtype=np.int32
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_negative_i8(self, model_runner, largest):
        x = np.array([[-128, -1, 0, 127, -100, 100, -1, 5]], dtype=np.int8)
        model = _make_topk_model(
            list(x.shape), 5, axis=1, largest=largest, sorted_=1, dtype=np.int8
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_u8_above_127(self, model_runner, largest):
        x = np.array([[0, 127, 128, 200, 255, 129, 128, 1]], dtype=np.uint8)
        model = _make_topk_model(
            list(x.shape), 5, axis=1, largest=largest, sorted_=1, dtype=np.uint8
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_u16_above_32767(self, model_runner, largest):
        # The reference casts to int64 around an int64 TopK, so the expected
        # order is the unsigned one, and a signed 16-bit load would differ.
        x = np.array(
            [[0, 32767, 32768, 65535, 40000, 32768, 65535, 1, 40000, 65534]],
            dtype=np.uint16,
        )
        model = _make_topk_model(
            list(x.shape), 6, axis=1, largest=largest, sorted_=1, dtype=np.uint16
        )
        reference = _make_u16_reference_model(list(x.shape), 6, 1, largest)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_u16_large_row_ties(self, model_runner, largest):
        rng = np.random.default_rng(2093)
        x = rng.integers(30000, 36000, size=(3, 700), dtype=np.uint16)
        model = _make_topk_model(
            list(x.shape), 300, axis=1, largest=largest, sorted_=1, dtype=np.uint16
        )
        reference = _make_u16_reference_model(list(x.shape), 300, 1, largest)
        actual, expected = model_runner.run_sample(
            model, [x], reference_model=reference
        )
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("dtype", [np.int32, np.int64])
    @pytest.mark.parametrize("k", [257, 600])
    def test_topk_k_above_256(self, model_runner, dtype, k, largest):
        # Many ties across a 1500-wide row exercise the partial sort.
        rng = np.random.default_rng(257)
        x = rng.integers(-400, 400, size=(2, 1500)).astype(dtype)
        model = _make_topk_model(
            list(x.shape), k, axis=1, largest=largest, sorted_=1, dtype=dtype
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_topk_i64_rank3_axes(self, model_runner, axis, largest):
        rng = np.random.default_rng(64 + axis)
        # Ties and values differing by 1 above 2**53, along every axis.
        sign = rng.choice(np.array([-1, 1], dtype=np.int64), size=(5, 40, 6))
        x = sign * (2**60 + rng.integers(0, 4, size=(5, 40, 6), dtype=np.int64))
        model = _make_topk_model(
            list(x.shape), 4, axis=axis, largest=largest, sorted_=1, dtype=np.int64
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_i64_rank3_non_last_axis_large_k(self, model_runner, largest):
        rng = np.random.default_rng(300)
        x = rng.integers(-50, 50, size=(3, 900, 2)).astype(np.int64)
        model = _make_topk_model(
            list(x.shape), 300, axis=1, largest=largest, sorted_=1, dtype=np.int64
        )
        actual, expected = model_runner.run_sample(model, [x])
        _assert_exact(actual, expected)


def _make_u16_reference_model(x_shape, k, axis, largest):
    """uint16 TopK through int64, which ORT CPU supports."""
    out_shape = list(x_shape)
    out_shape[axis] = k
    X = helper.make_tensor_value_info("x", np_to_onnx_type(np.uint16), list(x_shape))
    values = helper.make_tensor_value_info(
        "values", np_to_onnx_type(np.uint16), out_shape
    )
    indices = helper.make_tensor_value_info(
        "indices", np_to_onnx_type(np.int64), out_shape
    )
    k_init = numpy_helper.from_array(np.array([k], dtype=np.int64), name="k")
    int64 = np_to_onnx_type(np.int64)
    nodes = [
        helper.make_node("Cast", ["x"], ["x64"], to=int64),
        helper.make_node(
            "TopK",
            ["x64", "k"],
            ["values64", "indices"],
            axis=axis,
            largest=largest,
            sorted=1,
        ),
        helper.make_node(
            "Cast", ["values64"], ["values"], to=np_to_onnx_type(np.uint16)
        ),
    ]
    return make_model_from_nodes(nodes, [X], [values, indices], initializers=[k_init])
