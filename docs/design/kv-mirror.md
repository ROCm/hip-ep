<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# KV Mirror — Design

**Date:** 2026-12-15
**Document Type:** Design
**Status:** Draft

---

## Table of Contents

- [1. Overview](#1-overview)
- [2. Caller contract](#2-caller-contract)
- [3. Runtime flow](#3-runtime-flow)
- [4. Failure handling and compatibility](#4-failure-handling-and-compatibility)
- [5. Configuration](#5-configuration)
- [6. Tests and measurements](#6-tests-and-measurements)

---

## 1. Overview

With prefill and decode split across two generators (two processes, or two
devices), the decode side needs the KV cache and recurrent state the prefill
wrote. Copying them after prefill puts the whole copy on the path to the first
decode token. The KV mirror instead copies each layer's new cache rows from VRAM
into a host-accessible buffer while the prefill `Run` is still computing the
remaining layers. The decode side reads that buffer in place, so after prefill
only a small amount of state is left to hand over.

The caller (onnxruntime-genai) owns the buffer and its layout. The EP only
copies byte ranges it is told about, right after the op that wrote them.

## 2. Caller contract

The session is created with the provider option `kv_mirror=1`; without it the
EP ignores mirror tables. The caller publishes a `KvMirrorTable`
(`lib/Runtime/real/kv_mirror.h`) for a `Run` through the run option
`hipdnn_ep.kv_mirror`, set to the table's address in hex. No option, or `"0"`,
means no mirror. Only a trusted in-process caller can supply the address. The
EP checks the hex syntax and 8-byte alignment, not the allocation's lifetime
or size.

- The table lists entries. Each entry names the data pointer of a cache tensor an
  op writes (`device_base`), a destination in the host buffer, and one strided
  byte range: rows per KV head, with source and destination pitches. An empty
  range copies nothing.
- The caller refills the table before each `Run`, for the rows that `Run`
  writes. In the last prefill chunk it adds entries for the recurrent and conv
  state.
- `active = 0` makes the EP ignore the table for that `Run`. onnxruntime-genai
  sets it to 1 right before each mirrored `Run` and back to 0 after it.
- `flags = kKvMirrorMoreChunks` marks a `Run` followed by another chunk of the
  same prompt. On success all copies have been submitted, but may still be in
  flight. Keep the source and destination buffers alive until the drain.
  Later chunks write other rows, and the state is copied only in the last chunk.
- Otherwise, when `Run` returns, every copy issued for this prompt is in host
  memory.
- The EP sets `copied = 1` when it collects an entry. Check these marks only
  after a successful `Run` to detect cache tensors that no hooked op wrote.
  A mark by itself does not signal copy completion.
- `magic` and `version` must match the header. The layout is shared with
  onnxruntime-genai (`src/models/kv_mirror.h`); any change bumps the version.

## 3. Runtime flow

1. `MlirCustomOp::Compute` calls `hipdnn_ep_runtime_kv_mirror_begin` before
   `inference_compute`. The hook returns 1 for an installed table, 0 for no
   mirror, or -1 to stop the run. A missing, zero, inactive or rejected table
   drains deferred copies **before** compute can reuse the buffers.
2. Only after a successful kernel submission do op wrappers collect entries
   whose `device_base` matches a written tensor. Hooked ops: group query
   attention (K and V), linear attention (recurrent state) and causal conv (conv
   state). A tensor written by another op is not copied, and the caller sees
   that from its `copied` mark.
3. At the end of a layer (attention and linear attention), one event on the
   compute stream covers the layer's collected tensors. An op that runs as
   several launches, such as linear attention split by batch row or token block,
   publishes its state once, after the last launch.
4. A worker thread waits for each event on the host and then enqueues the copies
   on the mirror's copy stream, one `hipMemcpyAsync` per row.
5. After `inference_compute`, `hipdnn_ep_runtime_kv_mirror_finish` flushes what
   is left and waits for the worker's enqueue results, including the last job.
   Only a successful `kKvMirrorMoreChunks` run skips copy-stream synchronization.
   On failure the runtime attempts to drain the stream before returning the error.

Design choices (the first three were measured on gfx1201):

- The copy stream is created right after the compute stream, so HIP's
  round-robin queue assignment puts it on a different hardware queue. A stream
  created later can share the compute stream's queue, and its barriers then delay
  kernel dispatch. Only sessions with `kv_mirror=1` create it, so other sessions'
  streams keep their queue assignment.
- The wait for each event happens on a host thread. A `hipStreamWaitEvent` on
  the copy stream delays compute-stream kernels behind each wait.
- Rows are copied with one `hipMemcpyAsync` each. A strided `hipMemcpy2DAsync` to
  host memory delays every compute kernel by microseconds while it runs.
- Events are one per layer, not per tensor, and come from a ring of 256 that is
  reused only after the job that last used an event is done.

## 4. Failure handling and compatibility

- A table with a different magic or version, or a table for a session created
  without `kv_mirror=1`, is ignored, with one error message per process. The
  `Run` itself proceeds.
- A failed worker device selection, event, copy or synchronization fails the
  run and disables further mirroring for the session. The worker retires
  outstanding jobs without submitting more copies after a failure. A failed
  stream drain remains pending. A non-mirrored run can proceed only once a
  drain succeeds.
- If `inference_compute` throws, the EP clears the table and the mirror drains
  every copy, even in a chunk flagged `kKvMirrorMoreChunks`, before the
  exception propagates. If HIP cannot synchronize the stream, retain the
  buffers until successful synchronization or session teardown.
- Both `hipdnn_ep_runtime_kv_mirror_begin` and `hipdnn_ep_runtime_kv_mirror_finish`
  must be present. Older artifacts (including those with only the original
  void setter) run without mirroring and log a warning when it is requested.
  Rebuild the artifact to enable the pair. The OGA table layout is unchanged.

## 5. Configuration

| Setting | Kind | Effect |
|---|---|---|
| `kv_mirror` | provider option | `1` creates the copy stream with the session and enables the mirror. |
| `hipdnn_ep.kv_mirror` | run option | The table's address in hex for this `Run`; `0` or unset copies nothing. |

## 6. Tests and measurements

`test/runtime/test_kv_mirror.cpp` runs `kv_mirror.cpp` against CPU stand-ins for
the HIP calls it makes. It checks that an absent or inactive table does nothing,
entry matching by pointer, per-row copies with pitches, one event per flush,
conv and recurrent state sharing an event, cancellation after a failed op,
the drain before non-mirrored compute, retry after failed synchronization,
the session's copy stream, the version check, and latched worker failures on
both intermediate and final chunks.

`test/runtime/test_linear_attention_runtime.cpp` runs `linear_attention.cpp`
against CPU stand-ins for its kernels. It checks that every path (short burst,
chunked prefill, mixed types and gate prologue) publishes the finished recurrent
state exactly once, and that a failed op publishes nothing.

End to end, onnxruntime-genai's `test/python/test_kv_mirror.py` and its
`examples/c` `model_pd` example compare a prefill/decode handoff through the
mirror against a single generator.

On a gfx1201 GPU with Qwen3.5-9B, with the prefill and decode generators in one
process (`model_pd`), 8K prefill chunks, and prompts of 1K to 128K tokens:

- Prefill time changes by -0.2% to +0.8% with the mirror on.
- The wait from the end of prefill to the decode generator's first token is 1.7
  to 5.2 ms. Without the mirror, copying the whole KV after prefill makes it 4.3
  to 84 ms.
- Tokens match a single generator (`model_pd --check` at 1K, 16K and 64K, and at
  16K without the mirror).
- The decode generator in these runs reads its KV from the host buffer, which
  is the caller's choice: a decode step takes about 22 ms at 16K and 96 ms at
  128K, against 12 ms and 21 ms for a generator whose KV stays in VRAM.

An earlier revision, with prefill and decode in two processes sharing the
buffer, waited at most 0.35 ms for the copies in the last prefill chunk, and its
tokens matched too.
