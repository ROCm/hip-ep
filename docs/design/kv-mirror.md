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
means no mirror.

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
- The EP sets `copied = 1` on each entry it copied, so the caller can detect a
  cache tensor that no hooked op wrote.
- `magic` and `version` must match the header. The layout is shared with
  onnxruntime-genai (`src/models/kv_mirror.h`); any change bumps the version.

## 3. Runtime flow

1. `MlirCustomOp::Compute` reads the run option and installs the table with
   `hipdnn_ep_runtime_set_kv_mirror` before `inference_compute`. That call
   checks the table and the copy stream, and creates the events and the worker
   thread on first use. A missing, zero, inactive or rejected table drains
   deferred copies **before** compute can reuse the buffers.
2. Op wrappers that write cache or state tensors declare a `KvMirrorOnReturn`:
   when the wrapper returns, its kernels are enqueued, and the entries whose
   `device_base` is one of those tensors are collected. Hooked ops: group query
   attention (K and V), linear attention (recurrent state) and causal conv (conv
   state). A tensor written by another op is not copied, and the caller sees
   that from its `copied` mark.
3. At the end of a layer (attention and linear attention), one event on the
   compute stream covers the layer's collected tensors.
4. A worker thread waits for each event on the host and then enqueues the copies
   on the mirror's copy stream, one `hipMemcpyAsync` per row.
5. After `inference_compute`, `hipdnn_ep_runtime_kv_mirror_finish` flushes what
   is left and waits for the worker's enqueue results, including the last job.
   Only a successful `kKvMirrorMoreChunks` run skips copy-stream synchronization.
   On failure the runtime drains the stream before returning the error.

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
- A failed event creation, event record, copy or synchronize is latched: `Run`
  throws `KV mirror: a copy to the host buffer failed`. Every later `Run` that
  publishes a table copies nothing and throws the same error; `Run`s without a
  table are unaffected.
- If `inference_compute` throws, the EP clears the table and the mirror drains
  every copy, even in a chunk flagged `kKvMirrorMoreChunks`, before the
  exception propagates. No copy writes to the buffer afterwards, so the caller
  may free it.
- A model artifact compiled before these hooks existed does not export
  `hipdnn_ep_runtime_set_kv_mirror`. The EP then logs one warning and runs
  without the mirror.

## 5. Configuration

| Setting | Kind | Effect |
|---|---|---|
| `kv_mirror` | provider option | `1` creates the copy stream with the session and enables the mirror. |
| `hipdnn_ep.kv_mirror` | run option | The table's address in hex for this `Run`; `0` or unset copies nothing. |

## 6. Tests and measurements

`test/runtime/test_kv_mirror.cpp` runs `kv_mirror.cpp` against CPU stand-ins for
the HIP calls it makes. It checks that an absent or inactive table does nothing,
entry matching by pointer, per-row copies with pitches, one event per flush,
the drain before non-mirrored compute, the session's copy stream, the version
check, and latched worker failures on both intermediate and final chunks.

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
