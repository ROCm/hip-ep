#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Tests for the ONNX TopK op (values + indices outputs).

K is supplied as a constant initializer so the ONNX shape-inference resolves
the output extent (k) statically -- the runtime still reads k from the K
buffer at run time (real/top_k.cpp does a D2H copy of k), so the GPU kernel is
exercised. `largest` and `sorted` are both covered.

Outputs are compared bit-exact against the ORT CPU reference (atol=0).
K above 256 runs on the GPU for full contiguous last-axis sorts and on the host
otherwise; both are covered. ONNX leaves the order of NaN undefined, so the NaN
cases check the order of hip.top_k directly: NaN greater than every number,
ties (NaNs included, -0.0 equal to +0.0) by lower index, as PyTorch and NumPy.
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


def _distinct_rows(rng, rows: int, cols: int) -> np.ndarray:
    """Each row is a shuffled arange -> globally distinct within a row, so
    TopK has no ties to break."""
    out = np.empty((rows, cols), dtype=np.float32)
    for r in range(rows):
        out[r] = rng.permutation(cols).astype(np.float32) + rng.uniform(
            -0.25, 0.25, cols
        ).astype(np.float32)
    return out


_UINT_VIEW = {
    np.dtype(np.float16): np.uint16,
    np.dtype(np.float32): np.uint32,
    np.dtype(np.float64): np.uint64,
}

# NaN bit patterns of either sign, with and without payload, quiet and
# signaling.
_NAN_BITS = {
    np.dtype(np.float16): [0x7E00, 0xFE00, 0x7E5A, 0x7C01],
    np.dtype(np.float32): [0x7FC00000, 0xFFC00000, 0x7FC2A5A5, 0x7F800001],
    np.dtype(np.float64): [
        0x7FF8000000000000,
        0xFFF8000000000000,
        0x7FF80000DEADBEEF,
        0x7FF0000000000001,
    ],
}


def _nan_topk_order(lines: np.ndarray, largest: int) -> np.ndarray:
    """Indices of every line (last axis) in the order of hip.top_k: sorted by
    (NaN class, value, index), where largest puts NaN first and negates the
    value, smallest puts NaN last. NaNs share one value key, and -0.0 folds to
    +0.0, so both kinds of tie fall back to the index."""
    nan = np.isnan(lines)
    with np.errstate(invalid="ignore"):  # signaling NaN payloads
        value = lines.astype(np.float64)
    value_key = np.where(nan, 0.0, -value if largest else value) + 0.0
    nan_class = (~nan if largest else nan).astype(np.int8)
    index = np.broadcast_to(np.arange(lines.shape[-1]), lines.shape)
    return np.lexsort((index, value_key, nan_class), axis=-1)


def _assert_nan_topk(actual, x: np.ndarray, k: int, axis: int, largest: int):
    """Indices are the first k of _nan_topk_order on every line along axis,
    and values are bit-equal to the input at those indices."""
    lines = np.moveaxis(x, axis, -1)
    expected = _nan_topk_order(lines, largest)
    if k == lines.shape[-1] and not largest:
        np.testing.assert_array_equal(
            expected, np.argsort(lines, axis=-1, kind="stable")
        )
    expected = expected[..., :k]
    np.testing.assert_array_equal(np.moveaxis(actual[1], axis, -1), expected)
    view = _UINT_VIEW[x.dtype]
    np.testing.assert_array_equal(
        np.moveaxis(actual[0], axis, -1).view(view),
        np.take_along_axis(lines, expected, axis=-1).view(view),
    )


def _nan_input(rng, shape, axis: int, dtype, layout: str, values: str):
    """Numbers drawn by `values`, then NaN placed by `layout`.

    ints: integers in [-8, 8) (many ties) with about 3% +inf, 3% -inf and 9%
    -0.0. near (float32 only): +-1.0 and the 7 floats above it, whose order
    keys differ only in their low bits, so a key held in a float would merge
    them. one: a quiet NaN at index 1 of every line; many: each element NaN
    with probability 0.3; all: every element NaN. many and all cycle the bit
    patterns of _NAN_BITS."""
    dtype = np.dtype(dtype)
    if values == "ints":
        x = rng.integers(-8, 8, size=shape).astype(dtype)
        r = rng.random(shape)
        x[r < 0.03] = np.inf
        x[(r >= 0.03) & (r < 0.06)] = -np.inf
        x[(r >= 0.06) & (r < 0.15)] = -0.0
    elif values == "near":
        assert dtype == np.float32
        near = [np.float32(1.0)]
        for _ in range(7):
            near.append(np.nextafter(near[-1], np.float32(np.inf)))
        x = rng.choice(np.asarray(near, dtype=np.float32), size=shape)
        x = x * rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=shape)
        x = x.astype(np.float32)
    else:
        raise ValueError(values)

    if layout == "one":
        np.moveaxis(x, axis, -1)[..., 1] = np.nan
        return x
    if layout == "many":
        mask = rng.random(shape) < 0.3
    elif layout == "all":
        mask = np.ones(shape, dtype=bool)
    else:
        raise ValueError(layout)
    bits = np.asarray(_NAN_BITS[dtype], dtype=_UINT_VIEW[dtype])
    x.view(_UINT_VIEW[dtype])[mask] = bits[np.arange(int(mask.sum())) % len(bits)]
    return x


# (shape, axis, k) per execution path of the GPU kernel (launch_top_k) and the
# host fallback.
_NAN_ORDER_CASES = [
    pytest.param([2, 1000], -1, 1, id="top1"),
    pytest.param([2, 100], -1, 4, id="small-k4"),
    pytest.param([2, 16], -1, 16, id="small-sort16"),
    pytest.param([1, 8192], -1, 32, id="small-k32"),
    pytest.param([2, 10000], -1, 8, id="two-pass-k8"),
    pytest.param([1, 248320], -1, 32, id="two-pass-k32"),
    pytest.param([1, 12289], -1, 32, id="two-pass-short-chunk"),
    pytest.param([1, 40000], -1, 128, id="two-pass-k128"),
    pytest.param([2, 64], -1, 64, id="rank-sort64"),
    pytest.param([1, 200], -1, 120, id="rank-k120"),
    pytest.param([1, 6000], -1, 150, id="rank-two-pass"),
    pytest.param([2, 512], -1, 512, id="full-sort"),
    pytest.param([2000, 3], 0, 5, id="block"),
    pytest.param([16, 2], 0, 16, id="block-sort16"),
    pytest.param([12, 500], 0, 8, id="thread"),
    pytest.param([16, 400], 0, 16, id="thread-sort16"),
    pytest.param([300, 3], 0, 257, id="host-k257"),
    pytest.param([257, 3], 0, 257, id="host-sort257"),
]

_NAN_F64_CASES = [
    p
    for p in _NAN_ORDER_CASES
    if p.id in ("top1", "small-sort16", "host-k257", "host-sort257")
]


class TestTopK:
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
        """f16 values are represented exactly by the 32-bit workspace keys."""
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
    @pytest.mark.parametrize("cols", [256, 257, 1024, 9460])
    def test_topk_large_full_sort(self, model_runner, cols, largest):
        """Full sorts cover the K=256/257 dispatch boundary and large K."""
        x_shape = [2, cols]
        model = _make_topk_model(x_shape, cols, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(604)
        x = _distinct_rows(rng, x_shape[0], x_shape[1])
        actual, expected = model_runner.run_sample(model, [x])
        compare_outputs(actual, expected, atol=0)

    @pytest.mark.parametrize("largest", [1, 0])
    def test_topk_large_full_sort_nan_policy(self, model_runner, largest):
        """NaN is greater than every number: first for largest, after every
        number for smallest; ties, including NaNs, use lower indices."""
        cols = 512
        model = _make_topk_model([1, cols], cols, axis=1, largest=largest, sorted_=1)
        x = (np.arange(cols, dtype=np.float32) % 17)[np.newaxis, :]
        x[0, [3, 100, 400]] = np.nan
        actual, _ = model_runner.run_sample(model, [x])
        _assert_nan_topk(actual, x, cols, 1, largest)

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
        """Same order as the full sort: NaN greater than every number, ties
        (NaNs included) by lower index. Half the row is NaN and k exceeds
        half the row, so NaNs and numbers are both selected."""
        cols, k = 200, 120
        model = _make_topk_model([1, cols], k, axis=1, largest=largest, sorted_=1)
        x = (np.arange(cols, dtype=np.float32) % 17)[np.newaxis, :]
        x[0, 0::2] = np.nan
        actual, _ = model_runner.run_sample(model, [x])
        _assert_nan_topk(actual, x, k, 1, largest)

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
        """NaN greater than every number, NaNs by lower index, as in the full
        sort. Only 100 numbers exist, so k=150 selects NaNs across chunks in
        both directions."""
        cols, k, finite = 6000, 150, 100
        model = _make_topk_model([1, cols], k, axis=1, largest=largest, sorted_=1)
        rng = np.random.default_rng(610)
        x = np.full((1, cols), np.nan, dtype=np.float32)
        positions = np.sort(rng.choice(cols, size=finite, replace=False))
        x[0, positions] = (np.arange(finite) % 17).astype(np.float32)
        actual, _ = model_runner.run_sample(model, [x])
        _assert_nan_topk(actual, x, k, 1, largest)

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
        """NaN greater than every number, ties (NaNs included) by lower
        index."""
        axis_size, lines, k = 12, 500, 8
        model = _make_topk_model(
            [axis_size, lines], k, axis=0, largest=largest, sorted_=1
        )
        rng = np.random.default_rng(616)
        x = rng.integers(0, 4, size=(axis_size, lines)).astype(np.float32)
        x[rng.random(x.shape) < 0.5] = np.nan
        actual, _ = model_runner.run_sample(model, [x])
        _assert_nan_topk(actual, x, k, 0, largest)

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

    @pytest.mark.parametrize(
        "dtype,values",
        [
            pytest.param(np.float32, "ints", id="f32-ints"),
            pytest.param(np.float32, "near", id="f32-near"),
            pytest.param(np.float16, "ints", id="f16-ints"),
        ],
    )
    @pytest.mark.parametrize("layout", ["one", "many", "all"])
    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("shape,axis,k", _NAN_ORDER_CASES)
    def test_topk_nan_order(
        self, model_runner, shape, axis, k, largest, layout, dtype, values
    ):
        """Every execution path returns hip.top_k's order with NaN input: NaN
        greater than every number, ties (NaNs of any sign or payload, -0.0
        and +0.0) by lower index, values bit-equal to the input."""
        model = _make_topk_model(
            shape, k, axis=axis, largest=largest, sorted_=1, dtype=dtype
        )
        x = _nan_input(np.random.default_rng(620), shape, axis, dtype, layout, values)
        actual, _ = model_runner.run_sample(model, [x], reference="cpu")
        _assert_nan_topk(actual, x, k, axis, largest)

    @pytest.mark.parametrize("layout", ["one", "many", "all"])
    @pytest.mark.parametrize("largest", [1, 0])
    @pytest.mark.parametrize("shape,axis,k", _NAN_F64_CASES)
    def test_topk_nan_order_f64_host(
        self, model_runner, shape, axis, k, largest, layout
    ):
        """f64 always runs on the host, with the same order as the GPU."""
        model = _make_topk_model(
            shape, k, axis=axis, largest=largest, sorted_=1, dtype=np.float64
        )
        x = _nan_input(
            np.random.default_rng(621), shape, axis, np.float64, layout, "ints"
        )
        actual, _ = model_runner.run_sample(model, [x], reference="cpu")
        _assert_nan_topk(actual, x, k, axis, largest)

    @pytest.mark.parametrize(
        "n,k,nan_at,largest,expected",
        [
            pytest.param(1000, 1, 1, 1, [1], id="top1"),
            pytest.param(
                16,
                16,
                2,
                1,
                [2, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 1, 0],
                id="small-sort16",
            ),
            pytest.param(10000, 8, 1, 0, [0, 2, 3, 4, 5, 6, 7, 8], id="two-pass"),
        ],
    )
    def test_topk_nan_repro(self, model_runner, n, k, nan_at, largest, expected):
        """0..n-1 with one NaN: a NaN no longer drops or duplicates the
        candidates merged with it."""
        model = _make_topk_model([1, n], k, axis=1, largest=largest, sorted_=1)
        x = np.arange(n, dtype=np.float32)[np.newaxis, :]
        x[0, nan_at] = np.nan
        actual, _ = model_runner.run_sample(model, [x], reference="cpu")
        np.testing.assert_array_equal(
            actual[1][0], np.asarray(expected, dtype=np.int64)
        )
        if largest:
            assert np.isnan(actual[0][0, 0])
        np.testing.assert_array_equal(
            actual[0][0].view(np.uint32), x[0, expected].view(np.uint32)
        )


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
