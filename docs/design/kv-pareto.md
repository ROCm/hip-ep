<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Experimental KV-Pareto KV-cache compression for gfx1151 and gfx1201

See the [gfx1201 campaign](gfx1201-kv-cache.md) for Linux dGPU verification.

KV-Pareto ([paper](https://aclanthology.org/2026.eacl-industry.9/)) stores the
GQA KV cache in compressed form inside the graph's own past/present tensors.
This implements its **per-token** K8V8 codec, `k8v8_g32_planar_v1`: INT8 K and
V with one BF16 scale and one INT8 zero point per token, KV head and group of 32
channels. The **per-block** variant is work in progress.

## Relationship to the paper

This is an initial native per-token K8V8, group-32 configuration. Group 32 and
eight bits were chosen as a first implementation with fixed metadata and WMMA
decode; they are not established as Qwen3.8-27B's Pareto optimum. The paper's
reported accuracy and memory frontier do not transfer automatically to this
precision path or model export.

| Paper feature | Scope in this implementation |
| --- | --- |
| RTN/QDQ, Appendix C, equations (1)–(4) | Asymmetric per-token groups; BF16 scale intermediates and stored INT8 zero points, with a zero-inclusive range. |
| KV precisions, Section 4.2 | K8V8 only; other precisions are deferred. |
| Group/granularity ablations, Appendix D, Table 3 | Group 32 only; other sizes and per-block grouping are deferred. |
| K-smoothing, Section 4.2 and Appendix E | Sequence-mean smoothing is deferred. |
| Prefill chunking, Section 4.1 | No codec-specific chunking policy; caller append is supported. |
| Task accuracy/memory frontier, Section 5.1 | Model-specific Pareto-optimality is unevaluated; bounded qualification is separate from synthetic timing. |

Section 4 describes QDQ during prefill and decode. Here, each call attends to
new K/V directly in FP16 and to previously retained K/V after dequantization,
then stores the new rows compressed for future calls. Thus the first prefill
uses direct FP16 attention, and splitting a prompt into appends changes which
rows are quantized during attention. This distinction needs its own quality
validation, including append.

References: [KV Pareto, arXiv:2512.01953v1](https://arxiv.org/pdf/2512.01953),
Sections 4–6 and Appendices C–F.

## Enabling

KV-Pareto is compiled by default (`HIP_EP_ENABLE_KV_PARETO=ON`), but inference
uses existing GQA unless the process opts in before it starts:

```powershell
$env:HIPDNN_EP_USE_KV_PARETO = "1"
```

On Linux, use `export HIPDNN_EP_USE_KV_PARETO=1`. Only the value `1` enables
it, and it is read once per process. `HIP_EP_ENABLE_KV_PARETO=OFF` excludes it
from the build; after changing the option, rebuild the runtime and kernels
together and regenerate model compilation caches. This follows the opt-in
pattern of Ring attention ([PR #1366](https://github.com/ROCm/hip-ep/pull/1366)).

With the flag set, a session selects the codec with provider options:

```json
{"kvCacheQuantizationBits": "8", "kv_cache_codec": "k8v8_g32_planar_v1"}
```

The graph keeps the stock `com.microsoft::GroupQueryAttention` node. The caches
are `[1, 4, C, 140]` FP16 carriers, so the compiler lowers the node to
`wrap_group_query_attention_v5`, shared with TurboQuant from hip-ep PR #1402. It
carries the physical cache widths, compiler-proven FP16 types, optional host
length and key bias. KV-Pareto rejects key bias and non-FP16 operands before
accessing cache memory. Dense, Ring and codec dispatch preserve the
compiler-proven sequence length when available, retaining the readback otherwise.
Calls without `kv_cache_codec` are unchanged. A codec request is rejected with an
`OrtStatus`, never redirected, when the flag is unset, KV-Pareto is not built or
the device is unsupported. The application allocates the 140-wide caches.

GenAI 0.19 with ORT 1.31 is qualified for this codec using
**static physical cache metadata plus HIP-EP custom configuration**:

- Declare dimension 3 of each past/present cache as **140**, retaining symbolic
  sequence length and the model's true `decoder.head_size=256`. GenAI's existing
  per-layer shape discovery allocates the shared cache from this metadata.
- Put `kvCacheQuantizationBits=8` and `kv_cache_codec=k8v8_g32_planar_v1` in the
  HIP-EP config's top-level `provider_options`. Point the GenAI AMDGPU provider
  at that file with `profile=hip` and `config_file=<absolute path>`. HIP-EP merges
  the defaults and receives the codec options; GenAI sees the physical cache
  metadata without applying its bits-only compression formula again.
- Start the process with `HIPDNN_EP_USE_KV_PARETO=1`. Create a separate model
  configuration/cache for dense attention, with width 256 and no codec defaults.

This route reuses GenAI cache shape discovery without a codec-specific width
patch. The current qualification uses CI-built GenAI 0.19 from the temporary
fork, including PR 2875; exact dependency revisions accompany the receipts. The GQA operator,
attention geometry, weights and codec bytes are unchanged; only cache shape
metadata and configuration differ between modes. Directly putting eight-bit
options in GenAI's provider options still allocates width 130. TurboQuant in
hip-ep PR #1402 uses the bits-only four-bit formula, which already produces width 66.

Generated H16/H24 integration checks pass actual width 140, exact encoded
bytes, repeated append, pending-token flush and invalid-codec rejection.
A Qwen3.8-27B smoke run also passes. These checks establish allocation and
execution, not general answer quality.

## Cache format

Each cache tensor is one planar block of `4 * C * 280` bytes:

| Region | Shape | Bytes per token and KV head |
| --- | --- | ---: |
| INT8 codes | `[4][C][256]` | 256 |
| BF16 scales | `[4][C][8]` | 16 |
| INT8 zero points | `[4][C][8]` | 8 |

```text
lo = min(min(x), 0); hi = max(max(x), 0)
scale = bf16(max(bf16(hi - lo), bf16(1e-6)) / 255)
zero  = clamp(-128 - rint(bf16(lo / scale)), -128, 127)
code  = clamp(rint(bf16(x / scale)) + zero, -128, 127)
x'    = (code - zero) * scale
```

The observed range includes zero because the stored zero point is INT8. This
keeps positive/negative constants and one-sided ranges inside the representable
interval. BF16 rounding and INT8 rounding/clipping still introduce bounded
quantization error. The zero-inclusive range and retained BF16/INT8 metadata
are implementation choices, not a literal copy of Appendix C's equations.

This corrects a bug in the unmerged experimental `k8v8_g32_planar_v1` encoder;
the codec identity, width, byte layout and dequantization rule are unchanged.
Previously encoded buffers remain readable, but values lost by the old encoder
cannot be recovered. Recreate inference caches after upgrading; do not reuse
old cache contents as evidence for the corrected encoder.

That is 45% less KV memory than FP16 (280 instead of 512 bytes per token and KV
head). Rows are not self-contained, so beam reordering and row trimming are
unsupported.

## Implementation

`gqa.cpp` validates the contract, reserves the runtime workspace and resolves
the prefill launch config with the dense path's policy. Everything else is in
`lib/Runtime/Kernels/hip/kv_pareto/kv_pareto_k8v8.hip`, behind
`hip_kv_pareto_k8v8_gqa`:

```mermaid
flowchart TD
    A[ONNX GroupQueryAttention] --> B{kv_cache_codec set?}
    B -->|No| D[Existing GQA, unchanged]
    B -->|Yes| C{Flag set, built and GPU supported?}
    C -->|No| R[Reject with OrtStatus]
    C -->|Yes| Q{One new token after history?}
    Q -->|Yes| G[decode_scan: packed history + current token]
    G --> M[merge partitions to FP16 output]
    Q -->|No| S[stage_prefill: dequantize history, encode new rows]
    S --> P[v8x flash prefill]
```

- **Decode** (one new token): `decode_scan` streams the packed history once per
  KV group in 32-token tiles, dequantizes each tile into LDS and computes scores
  and P.V on WMMA with FP32 accumulation. It also attends to the current token
  from its FP16 K/V and writes that token's packed row. `merge` combines the
  partitions, sized to one full wave of resident blocks.
- **Prefill and append:** `stage_prefill` dequantizes the history into an FP16
  workspace, copies the new K/V and encodes them into the cache in one pass;
  hip-ep's v8x flash prefill then attends over that stage. Old packed rows are
  never rewritten.

Both attend to the dequantized history plus the new tokens at FP16, then store
the new tokens packed.

## Supported contract

- Strix Halo (`gfx1151`) and the R9700 and RX 9070 XT (`gfx1201`). Both dedicated
  targets and their generic release libraries check the active device. Other
  kernel targets export stubs.
- Batch 1, 4 KV heads, head dimension 256, 16 or 24 query heads, FP16, separate
  Q/K/V, causal attention, external RoPE; no bias, sinks, window, softcap or QK
  output.
- Shared past/present buffers of width 140. Capacity is at most 262,272 tokens,
  with at most 262,144 new tokens per call (the same bounds as Ring).
- Workspace: prefill needs `2 * (past + new) * 4 * 256 * 2` bytes (1 GiB at
  256K); decode needs `H * partitions * 258 * 4` bytes.

## Validation

CI runs one kernel unit test, `unit_test/gqa/kv_pareto/Xfp16_Wi8_Yfp16`, in the
existing kernel-test job on Strix Halo. It calls the packaged kernels without
the runtime flag, checks the encoder bit-exactly, checks prefill, append and
decode for H16 and H24 against FP64, and checks the whole cache byte-exact after
every call. Coverage tiers 2/3 extend to the bounds, including a single-call
256K prefill. Other GPUs skip it.

On demand, `test/numeric/tests/test_gqa_kv_pareto.py` runs the GQA node through
ORT: without the flag it checks the rejection and the unchanged dense path; with
`HIPDNN_EP_USE_KV_PARETO=1` it runs multi-turn schedules against an FP64 oracle.
LIT `hip-to-llvm/test_gqa_packed_cache_width.mlir` checks the shared `_v5`
lowering and host-length forwarding. Main's cache-width ABI tests cover
non-FP16 operands and key-bias forwarding.

After upgrading from the earlier KV-Pareto `_v2` builds, regenerate compiled
model/session artifacts. The packed row format and codec options are unchanged.

See the [current performance report](kv-pareto-current-performance.md) for
GenAI 0.19 single-turn and eight-turn measurements, raw receipts and their limits.

Runnable model preparation, H16/H24 GenAI lifecycle regression, paired quality
checks and performance drivers are in the
[reproduction guide](../../tools/kv_pareto/README.md). The quality probes use
authored repeated passages and deterministic retrieval tasks; they do not
establish general model quality or a Pareto optimum. Provisional numerical
criteria are recorded with their origin and failures remain visible.
