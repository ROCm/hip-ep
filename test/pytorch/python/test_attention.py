#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Paged attention called directly from PyTorch.

Argument validation needs no GPU. The numeric tests run prefill and decode over
a batch of requests whose pages are scattered through the caches and compare
with an eager float32 attention, and they check that the caches change in
exactly the slots of the new tokens.
"""

import math

import pytest
import torch

from pytorch_hip import HipepError, HipepUnsupportedError
from pytorch_hip._attention import (
    _attention_failure,
    check_status,
    paged_attention,
)
from pytorch_hip._native import library_path

try:
    library_path()
    _HAVE_LIBRARY = True
except HipepUnsupportedError:
    _HAVE_LIBRARY = False

needs_gpu = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available() or not _HAVE_LIBRARY,
    reason="requires ROCm PyTorch, a GPU and the hip-ep native library",
)

BLOCK_SIZE = 16


def _cpu_arguments(dtype=torch.float16):
    meta = torch.zeros(2, dtype=torch.int32)
    return dict(
        query=torch.zeros(2, 4, 8, dtype=dtype),
        key=torch.zeros(2, 2, 8, dtype=dtype),
        value=torch.zeros(2, 2, 8, dtype=dtype),
        key_cache=torch.zeros(3, 16, 2, 8, dtype=dtype),
        value_cache=torch.zeros(3, 16, 2, 8, dtype=dtype),
        query_start=torch.zeros(2, dtype=torch.int32),
        past_lengths=meta[:1],
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        output=torch.zeros(2, 32, dtype=dtype),
        status=torch.zeros(1, dtype=torch.int32),
    )


def test_float32_is_unsupported():
    with pytest.raises(HipepUnsupportedError, match="query"):
        paged_attention(**_cpu_arguments(torch.float32))


def test_bfloat16_is_unsupported():
    with pytest.raises(HipepUnsupportedError, match="query"):
        paged_attention(**_cpu_arguments(torch.bfloat16))


def test_host_tensors_are_rejected():
    with pytest.raises(ValueError, match="HIP device"):
        paged_attention(**_cpu_arguments())


def test_check_status_requires_one_int32():
    with pytest.raises(ValueError, match="int32"):
        check_status(torch.zeros(1))
    with pytest.raises(ValueError, match="one element"):
        check_status(torch.zeros(2, dtype=torch.int32))


def test_check_status_ignores_only_a_write_conflict_and_only_if_told():
    conflict = torch.tensor([8], dtype=torch.int32)
    check_status(conflict, lambda: True)
    for ignore in (None, lambda: False):
        with pytest.raises(HipepError, match="status 8.*WRITE_CONFLICT"):
            check_status(conflict, ignore)
    with pytest.raises(HipepError, match="status 6"):
        check_status(torch.tensor([6], dtype=torch.int32), lambda: True)


def test_a_failed_call_raises_unless_the_status_holds_the_error():
    class Library:
        @staticmethod
        def hipep_pytorch_last_error():
            return b"native detail"

    clear, latched = (torch.tensor([code], dtype=torch.int32) for code in (0, 8))
    _attention_failure(Library, 3, latched)
    with pytest.raises(HipepError, match="native detail"):
        _attention_failure(Library, 3, clear)
    # Argument errors are never metadata errors of this call.
    with pytest.raises(HipepUnsupportedError, match="native detail"):
        _attention_failure(Library, 1, latched)
    with pytest.raises(HipepError, match="native detail"):
        _attention_failure(Library, 2, latched)


def test_check_status_names_the_code():
    check_status(torch.zeros(1, dtype=torch.int32))
    with pytest.raises(HipepError, match="status 6.*BAD_PAGE"):
        check_status(torch.tensor([6], dtype=torch.int32))
    with pytest.raises(HipepError, match="status 99"):
        check_status(torch.tensor([99], dtype=torch.int32))


# ---------------------------------------------------------------------------
# GPU


class _Batch:
    """Requests whose pages are scattered through shared KV caches.

    The simulation keeps each request's whole key/value history on the host as
    the reference input, writes any history that exists before the first call
    into the caches, and checks every call against it.
    """

    def __init__(self, heads, kv_heads, head_size, capacities, seed, scale=None):
        self.heads, self.kv_heads, self.head_size = heads, kv_heads, head_size
        self.scale = scale
        self.generator = torch.Generator().manual_seed(seed)
        self.batch = len(capacities)
        self.max_blocks = max(-(-c // BLOCK_SIZE) for c in capacities)
        self.num_blocks = self.batch * self.max_blocks + 5
        # A permutation, so a request's blocks are neither adjacent nor in order
        # and blocks of different requests interleave.
        ids = torch.randperm(self.num_blocks, generator=self.generator).tolist()
        self.blocks = [
            ids[b * self.max_blocks : (b + 1) * self.max_blocks]
            for b in range(self.batch)
        ]
        shape = (self.num_blocks, BLOCK_SIZE, kv_heads, head_size)
        # Random contents everywhere: a slot the call must not touch would show.
        self.key_cache = self._random(shape).cuda()
        self.value_cache = self._random(shape).cuda()
        self.keys = [self._random((0, kv_heads, head_size)) for _ in capacities]
        self.values = [self._random((0, kv_heads, head_size)) for _ in capacities]
        self.status = torch.zeros(1, dtype=torch.int32, device="cuda")

    def _random(self, shape):
        return (torch.randn(shape, generator=self.generator) * 0.5).half()

    def slot(self, request, position):
        return self.blocks[request][position // BLOCK_SIZE], position % BLOCK_SIZE

    def seed_history(self, request, length):
        """Give a request `length` tokens of history before any call."""
        self.keys[request] = self._random((length, self.kv_heads, self.head_size))
        self.values[request] = self._random((length, self.kv_heads, self.head_size))
        for position in range(length):
            block, offset = self.slot(request, position)
            self.key_cache[block, offset] = self.keys[request][position].cuda()
            self.value_cache[block, offset] = self.values[request][position].cuda()

    def table(self, totals):
        table = torch.full((self.batch, self.max_blocks), -1, dtype=torch.int32)
        for request, total in enumerate(totals):
            needed = -(-total // BLOCK_SIZE)
            table[request, :needed] = torch.tensor(self.blocks[request][:needed])
        return table

    def step(self, counts, table=None, output_3d=False):
        """Run one call with `counts[b]` new tokens per request; return a check."""
        pasts = [len(keys) for keys in self.keys]
        totals = [p + n for p, n in zip(pasts, counts)]
        tokens = sum(counts)
        query = self._random((tokens, self.heads, self.head_size))
        key = self._random((tokens, self.kv_heads, self.head_size))
        value = self._random((tokens, self.kv_heads, self.head_size))
        start = torch.tensor(
            [0, *torch.tensor(counts).cumsum(0).tolist()], dtype=torch.int32
        )
        table = self.table(totals) if table is None else table
        shape = (
            (tokens, self.heads, self.head_size)
            if output_3d
            else (tokens, self.heads * self.head_size)
        )
        output = torch.full(shape, float("nan"), dtype=torch.float16, device="cuda")
        before = (self.key_cache.clone(), self.value_cache.clone())
        arguments = dict(
            query=query.cuda(),
            key=key.cuda(),
            value=value.cuda(),
            key_cache=self.key_cache,
            value_cache=self.value_cache,
            query_start=start.cuda(),
            past_lengths=torch.tensor(pasts, dtype=torch.int32, device="cuda"),
            block_table=table.cuda(),
            output=output,
            scale=self.scale,
            status=self.status,
        )
        return arguments, before, (counts, pasts, query, key, value)

    def expected(self, before, plan, table):
        """Caches after the call, with each new token at its slot."""
        counts, pasts, _, key, value = plan
        key_cache, value_cache = (cache.clone() for cache in before)
        row = 0
        for request, (count, past) in enumerate(zip(counts, pasts)):
            for i in range(count):
                position = past + i
                block = int(table[request, position // BLOCK_SIZE])
                offset = position % BLOCK_SIZE
                key_cache[block, offset] = key[row].cuda()
                value_cache[block, offset] = value[row].cuda()
                row += 1
        return key_cache, value_cache

    def reference(self, plan):
        """Plain causal attention in float32 over each request's history."""
        counts, pasts, query, key, value = plan
        scale = self.scale or 1.0 / math.sqrt(self.head_size)
        group = self.heads // self.kv_heads
        rows, row = [], 0
        for request, (count, past) in enumerate(zip(counts, pasts)):
            self.keys[request] = torch.cat([self.keys[request], key[row : row + count]])
            self.values[request] = torch.cat(
                [self.values[request], value[row : row + count]]
            )
            for i in range(count):
                q = query[row + i].float()  # [heads, head_size]
                k = self.keys[request][: past + i + 1].float()  # [n, kv, d]
                v = self.values[request][: past + i + 1].float()
                k = k.repeat_interleave(group, dim=1)  # [n, heads, d]
                v = v.repeat_interleave(group, dim=1)
                scores = torch.einsum("hd,nhd->hn", q, k) * scale
                rows.append(torch.einsum("hn,nhd->hd", scores.softmax(-1), v))
            row += count
        return torch.stack(rows)


def _run_and_check(batch, counts, output_3d=False):
    arguments, before, plan = batch.step(counts, output_3d=output_3d)
    table = arguments["block_table"].cpu()
    paged_attention(**arguments)
    torch.cuda.synchronize()
    check_status(batch.status)
    key_cache, value_cache = batch.expected(before, plan, table)
    # Exactly the new tokens' slots changed; every other block is untouched.
    assert torch.equal(batch.key_cache, key_cache)
    assert torch.equal(batch.value_cache, value_cache)
    reference = batch.reference(plan)
    output = arguments["output"].reshape(reference.shape).float().cpu()
    torch.testing.assert_close(output, reference, atol=3e-3, rtol=2e-2)


@needs_gpu
@pytest.mark.parametrize(
    "heads, kv_heads, scale",
    [
        pytest.param(16, 8, None, id="gqa-16-8"),
        pytest.param(8, 8, None, id="mha-8"),
        pytest.param(16, 8, 0.05, id="gqa-explicit-scale"),
    ],
)
def test_prefill_then_decode(heads, kv_heads, scale):
    # Request 2 continues a 20 token history, so its prefill reads old pages and
    # starts mid-page; request 1 is a single new token.
    batch = _Batch(heads, kv_heads, 128, [41, 6, 36], seed=1, scale=scale)
    batch.seed_history(2, 20)
    _run_and_check(batch, [37, 5, 12])
    for step in range(4):
        # Alternate the accepted output layouts.
        _run_and_check(batch, [1, 1, 1], output_3d=bool(step % 2))
    assert [len(keys) for keys in batch.keys] == [41, 9, 36]


@needs_gpu
def test_decode_only_batch_across_page_boundary():
    # Lengths 15, 16 and 17 before the call: the new token lands in the last
    # slot of a page, the first of the next, and the second of the next.
    batch = _Batch(16, 8, 128, [20, 20, 20], seed=2)
    for request, length in enumerate((15, 16, 17)):
        batch.seed_history(request, length)
    _run_and_check(batch, [1, 1, 1])


@needs_gpu
def test_bad_block_id_is_reported_and_blocks_writes():
    batch = _Batch(16, 8, 128, [33, 33], seed=3)
    # Two ordinary calls of the same shape first, so the failing one takes the
    # steady-state path that only latches the status.
    warm = _Batch(16, 8, 128, [33, 33], seed=4)
    _run_and_check(warm, [33, 33])
    warm.keys = [warm._random((0, 8, 128)) for _ in range(2)]
    warm.values = [warm._random((0, 8, 128)) for _ in range(2)]
    _run_and_check(warm, [33, 33])

    arguments, before, _ = batch.step([33, 33])
    table = arguments["block_table"].cpu()
    table[1, 1] = batch.num_blocks  # one past the last block
    arguments["block_table"] = table.cuda()
    paged_attention(**arguments)
    torch.cuda.synchronize()
    with pytest.raises(HipepError, match="status 6.*BAD_PAGE"):
        check_status(batch.status)
    # The device found the error before the append and wrote nothing.
    assert torch.equal(batch.key_cache, before[0])
    assert torch.equal(batch.value_cache, before[1])
    assert torch.isnan(arguments["output"]).all()


@needs_gpu
def test_a_write_conflict_in_the_first_call_is_left_to_the_status():
    # No other test uses this geometry, so the native call itself fails. All
    # pages are block 0, as in vLLM's dummy batches.
    batch = _Batch(16, 8, 128, [50, 50, 50], seed=6)
    arguments, before, _ = batch.step(
        [50, 50, 50], table=torch.zeros(3, batch.max_blocks, dtype=torch.int32)
    )
    for _ in range(2):  # the layers of a step share the status
        paged_attention(**arguments)
    with pytest.raises(HipepError, match="status 8.*WRITE_CONFLICT"):
        check_status(batch.status)
    check_status(batch.status, lambda: True)
    assert torch.equal(batch.key_cache, before[0])
    assert torch.equal(batch.value_cache, before[1])
    assert torch.isnan(arguments["output"]).all()


@needs_gpu
def test_invalid_arguments_on_the_device():
    batch = _Batch(16, 8, 128, [20], seed=5)
    arguments, _, _ = batch.step([4])
    paged_attention(**arguments)  # the unmodified call is accepted

    def rejected(error, match, **changes):
        with pytest.raises(error, match=match):
            paged_attention(**{**arguments, **changes})

    rejected(ValueError, "contiguous", key=arguments["key"].transpose(0, 1))
    rejected(ValueError, "key must have shape", key=arguments["key"][:2])
    rejected(ValueError, "output must have shape", output=arguments["output"][:2])
    rejected(
        ValueError,
        "multiple of kv_heads",
        key=arguments["key"].new_zeros(4, 3, 128),
        value=arguments["value"].new_zeros(4, 3, 128),
        key_cache=arguments["key_cache"].new_zeros(8, 16, 3, 128),
        value_cache=arguments["value_cache"].new_zeros(8, 16, 3, 128),
    )
    rejected(ValueError, "query_start", query_start=arguments["query_start"][:1])
    rejected(ValueError, "block_table", block_table=arguments["block_table"][:, :0])
    rejected(ValueError, "scale", scale=0.0)
    rejected(ValueError, "scale", scale=float("nan"))
    rejected(ValueError, "HIP device", block_table=arguments["block_table"].cpu())
    rejected(
        HipepUnsupportedError,
        "block_table",
        block_table=arguments["block_table"].long(),
    )
    rejected(
        HipepUnsupportedError, "key_cache", key_cache=arguments["key_cache"].float()
    )
