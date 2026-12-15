<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Supported operations

This reference summarizes ONNX operations handled by the built-in ONNX-to-HIP pipeline. Support may be provided by a vendor library, a custom HIP kernel, decomposition into other operations, or standard MLIR tensor transformations.

The conversion registrations in `lib/Conversion/OnnxToHip/OnnxToHip.cpp` and the corresponding LIT/numeric tests are the source of truth. Individual operations may have data-type, rank, attribute, or dynamic-shape restrictions that are documented in their conversion and test files.

### Bounded paged attention qualification

`com.microsoft::PagedAttention` currently accepts packed FP16 QKV, head size 64,
grouped query heads, full causal attention, and fused non-interleaved RoPE with
FP16 cosine/sine tables. Its int32 cumulative lengths, past lengths and block
table are device-resident. Its FP16-cache sequence length is limited to 4,096
tokens; page size must be a power of two from 16 through 4,096. A second route accepts separate
packed FP16 or FP32 Q/K/V with head size 256 and pre-applied RoPE; cosine/sine inputs
must then be absent. Its FP16-cache sequence length is limited to 32,768 tokens.
Both routes accept an optional `int32[3]` attention
metadata hint, while validating the authoritative device sequence/page metadata.
The separate-input route also accepts signed INT8 caches with positive finite
FP32 per-channel scales. Optional residual8 stores a signed INT8 correction plane
after the high plane, doubling the last cache dimension; readers reconstruct
`scale * (high + (residual + 128) / 256)`. FP32 activations are not narrowed before
attention. The INT8-cache context ceiling is 262,144 tokens. Local windows, sinks,
QK normalization inputs, softcap, and rotated KV are rejected rather
than silently approximated.

Output rows must match query rows; a dynamic query row count requires a dynamic
output row count. Optional `int32[2]` or `int32[3]` `attention_metadata` is accepted as a
performance hint. This path derives execution bounds from tensor shapes and
device sequence lengths instead of consuming that hint.
Nonzero rotary offsets, value head sizes other than 0 (default) or the query head size, and
negative or non-finite attention scales are rejected during conversion.

For the bounded kernels, the caller must bind each present cache to the corresponding past allocation.
Binding the same buffer as both key and value cache is rejected before mutation.
Before mutation, a validation kernel checks sequence/page bounds, metadata
extents, duplicate pages, and cross-request writes that would overlap a peer's
live state. Shared read-only prefix pages are allowed. Malformed metadata returns
an execution error without modifying caches; the same session can then run valid
inputs.

Separate FP16 Q/K/V with distinct present caches uses the generic path instead,
copying past caches to the outputs before attention. This preserves independent
cache outputs without changing the optimized alias path. The bounded
before-mutation validation guarantee above applies to the alias path.

`HIPDNN_EP_EXPERIMENTAL_PAGED_WMMA=1` enables a matrix-core prefill path for
gfx1151 with one request, FP16 separate Q/K/V, at least 16 query tokens, and
32-byte-aligned query and cache buffers. Other cases retain the scalar path.
The experimental path changes floating-point summation order and uses a scaled
FP16 residual to retain small softmax probabilities in the value product;
numerical and model-quality validation remain necessary for each workload.
With that path enabled, `HIPDNN_EP_PAGED_WMMA_LAYOUT=16x2` experimentally
shares each key/value tile across two query heads in the same KV-head group.
The default is `16x1`; a group with an odd number of query heads uses that
default even when `16x2` is requested. Other layout values are rejected before
the cache is modified. This setting does not affect scalar fallback.

`HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE_WMMA=1` separately enables the same
matrix-core computation for 1-8 query tokens with the same FP16, gfx1151,
single-request and alignment requirements. It partitions the KV context into
32 workgroups per query tile/head group and merges FP32 online-softmax partials.
The existing `16x1`/`16x2` layout setting also applies to this path. Scratch is
`tokens * heads * 32 * 258 * sizeof(float)` bytes, using the existing bounded
per-session attention allocation. Both flags default off.

`com.amd:GatedDeltaNetStateReplay` replays 1-7 retained FP32 compact recurrent
updates for head/key width 128. Its flat source, capsule and destination inputs
use an int64 metadata vector of length 11; the output has the destination shape.
GPU validation checks geometry and all offsets before mutation. Destination
elements outside the replayed state are preserved, including for separate
source/destination allocations. The replayed source range may alias its exact
output range, and destination may alias the entire output. Shifted
source/output or destination/output overlaps and any capsule/output overlap
are rejected before writing.

Single-request INT8-cache validation uses a 128-byte shared bitmap when the
cache contains at most 1,024 physical pages. It checks the same sequence bounds,
page bounds and duplicate-page contract before any cache write. Larger caches
and multiple requests retain the general validator, including cross-request
write protection.

The output-allocator execution boundary drains its inference stream before returning,
including when the compiled function fails or throws, and clears its borrowed
allocation callback before leaving scope. It does not fence unrelated streams.
A failed drain prints a diagnostic and
aborts directly: fatal logging alone is insufficient because a host logger can
throw and turn it into a recoverable error. Linux numeric contract tests use a
test-only interposer to verify this fail-stop behavior without launching a
destructive GPU fault.
Swish launch failures are retained in that session status, including their
device-failure classification; generated graph calls discard individual
operator return values.

`SkipSimplifiedLayerNormalization` accumulates and normalizes its residual sum
in FP32, rounding only when storing FP16 outputs. Requesting the optional residual
output does not change the normalized output; scalar and packed paths are tested
with and without bias against the ORT CPU implementation.

### Bounded FP32 quantized-cache attention

The separate-QKV, per-channel INT8-cache route retains FP32 unpacking, score
GEMMs, online softmax and value GEMMs. Its optional eight residual bits make
each cache value sixteen physical bits; unpacking never rounds through FP16.
Aligned cache data, scales and output use four-channel vector loads/stores;
unaligned buffers retain the scalar path with identical arithmetic.

Query tiles use the actual packed token count, capped at one for single-token
decode and 512 otherwise. Up to 32 packed query tokens use 16,384-key tiles;
larger prefills use 3,072-key tiles. Tiles shrink as needed to preserve the
existing 256 MiB scratch ceiling, and unsupported geometry fails before cache
mutation. FP32 softmax uses wave reductions plus a bounded cross-wave reduction;
small-row, long-key tiles use more threads without changing precision.
Ragged verification, page boundaries, cache aliases and invalid-metadata
atomicity remain covered by the existing numeric tests.

After successful device validation, a single request derives its cumulative
vector as `[0, tokens]` instead of reading it back. Past-length/error readback
and stream completion are unchanged. A single query already has the grouped
head layout and can be borrowed when its address is aligned to 256 bytes;
other queries retain explicit packing. Scratch reservations and arithmetic
precision are unchanged.

### Experimental gfx942 grouped decode

`HIPDNN_EP_EXPERIMENTAL_PAGED_DECODE=1` opts into fused FP32 MFMA decode
for one request containing one query, 24 query heads, four KV heads and head
size 256 on gfx942. The flag is disabled by default; only the exact value `1`
enables it. Both ordinary INT8 and residual8 caches retain per-element FP32
dequantization. Unsupported geometry, architecture or alignment falls back
to the existing path; failures after submission remain execution failures.
Cache validation, append, error readback, completion and workspace reservation
are unchanged.

The kernel changes FP32 summation order. Matching greedy output on one
workload is not numerical or task-quality qualification, especially when
later boundaries round to FP16 or BF16. The measured FP16 16K and six of seven
BF16 context cases changed output; keep this path experimental and default-off
pending separate precision, serving and task-quality qualification.

### Experimental Qwen hybrid target operators

The target-only hybrid path additionally implements these narrow contracts:

These are packed/variable-length extensions, not replacements for the
upstream dense operators with the same ONNX names. They lower to
`hip.varlen_gated_delta_net`, `hip.hybrid_gated_rms_norm`, and
`hip.packed_mrotary_embedding`; dense forms retain their existing conversion
and runtime entrypoints. In particular, the upstream dense GatedRMSNorm
continues to support sigmoid gating.

| Operation (`com.microsoft`) | Contract |
|---|---|
| VarlenCausalConvWithState | The Qwen path uses matching FP16 or FP32 `[tokens, channels]`, kernel-4 depthwise weights, bias, SiLU, unit dilation, int32 cumulative lengths, and same-type `[batch, channels, 3]` carry. Other non-capture forms use the upstream conversion when supported. |
| GatedDeltaNet | Matching FP16 or FP32 separate Q/K/V `[tokens, heads, 128]`, or packed QKV `[tokens, (2 * key_heads + value_heads) * 128]` with key and value omitted; head size 128, value-head count divisible by key-head count, Qwen decay and sigmoid beta, FP32 V-major `[batch, value_heads, 128, 128]` recurrent state. Q/K L2 normalization uses the ORT operator's `1e-12` epsilon. |
| GatedRMSNorm | Matching FP16 or FP32 input/gate with a statically known common width, 128-element groups, FP32 variance/SiLU gating arithmetic, and a positive finite epsilon. Sigmoid gating is unsupported. |
| MRotaryEmbedding | Packed FP32 `[1, tokens, heads * 256]`, int64 `[3, 1, tokens]` positions, partial rotary width 64, unit scale, layout 1, sections `[11, 11, 10]`, and FP32 caches of statically known width 32. Remaining head dimensions pass through unchanged. |

Convolution and recurrence validate packed lengths before any output/state
write; MRoPE validates every position before writing. Dynamic output extents are
checked against the inputs. Convolution and recurrent present state may alias
past state, although the transactional Engine uses separate staged output banks.
These kernels retain only per-channel convolution carry and per-wave recurrent
rows, not a quadratic token workspace. Unsupported BF16 or transition-capture
forms are rejected rather than reinterpreted as FP16.

Compiled numerical/failure-path operator tests and real fixed-state
rollback/cancellation checks do not qualify end-to-end model accuracy. Full
hybrid model accuracy remains unqualified until independent long-prompt
matching-weight logit checks pass.

## Runtime-backed operations

| Operation | Backend or lowering |
|---|---|
| Conv | Custom HIP kernel. Rank-3 (NCL) is rewritten to a unit-height 2D conv; rank-4 (NCHW) and rank-5 (NCDHW) lower directly. With `HIPDNN_EP_ROCMLIR=1`, a 2D conv of a per-tensor dequantized 8-bit input and dequantized i8 weights with a zero weight zero point runs as a rocMLIR i8 conv scaled by `x_scale * w_scale`, with the bias, activation, and quantize after it in the same kernel |
| NhwcConv (`com.microsoft`) | Rank-4 NHWC activations and `[M, kH, kW, C/group]` weights are transposed into `hip.conv` and the result is transposed back. Static weights are permuted while lowering |
| ConvTranspose | One that only copies (one group per channel, `stride == kernel`, no padding, a readable filter of ones) is a nearest Resize. Otherwise, rank 4 with readable f16 / bf16 / f32 weights: stride-1 convolutions, one per stride residue (grouped ones for a grouped or depthwise ConvTranspose), see `hip-decompose-conv-transpose`. Otherwise custom HIP kernel |
| MatMul | hipBLASLt |
| Einsum | Static shapes. A binary contraction is Transpose + MatMul (hipBLASLt); a missing M or N is a unit axis (matrix-vector, dot product). An equation with no contracted index, such as `bc,d->bcd`, is a reshape plus `hip.mul` when the element type is f16 or f32 and the rank is at most 4. One operand, three or more (contracted left to right), implicit outputs, ellipsis (a unit axis broadcasts), repeated letters (a diagonal: a strided slice) and letters that only one operand has (`hip.reduce_sum`, f16 or f32) are brought to that form first |
| Gemm | hipBLASLt |
| Transpose | Custom HIP kernel |
| Mul | Custom HIP kernel |
| Add | Custom HIP kernel |
| ImageScaler | Decomposed to `hip.mul`, or `hip.add` then `hip.mul` when the per-channel bias is non-zero. NCHW only; bias broadcasts as `1xCx1x1`. |
| Sum | Decomposed to Add. Variadic elementwise sum with NumPy broadcast; same rank and dtype limits as Add |
| Softmax | Custom HIP kernel. Last axis only; a missing `axis` is accepted for rank 2. f16/f32; the kernel also takes bf16, but the MorphiZen importer maps ONNX BFLOAT16 to f32 today |
| LogSoftmax | Decomposed to ReduceMax / Sub / Exp / ReduceSum / Log / Sub (`x - max - log(sum(exp(x - max)))`), which stays in range where `Log(Softmax(x))` would underflow; an f16 row longer than 32768 (or of unknown length) is summed in f32. Last axis only; a missing `axis` is accepted for rank 2 |
| Sigmoid | Custom HIP kernel |
| Tanh | Custom HIP kernel |
| Softplus | Custom HIP kernel (f32/f16) |
| Gelu | Custom HIP kernel; `com.microsoft` Gelu is the erf form of `onnx.Gelu` |
| Swish | Custom HIP kernel; `com.microsoft` QuickGelu is this formula with alpha default 1.702 |
| ScaledSiLU (`com.microsoft`) | Constant `alpha`: one Swish kernel (alpha 1, `input_scale` = `alpha`), any rank. `scale` tensor input: Mul + Swish, rank <= 4. f16/f32 |
| GatedAdd (`com.microsoft`) | Decomposed to Mul + Add. f16/f32, rank 1-4 |
| Elementwise BatchNormalization (`hip.sub`, `hip.mul`, `hip.mul`, `hip.add`) | Fused by `hip-fusion-transform` into `hip.batch_norm`; the scale and the bias are optional |
| SwiGLU (`hip.sigmoid` followed by two `hip.mul`) | Fused by `hip-fusion-transform` into one custom HIP kernel when the tensors are identical f16/f32/bf16/f64, each dynamic axis traces to the same runtime extent, and the intermediates have no other value uses |
| GEGLU (two last-axis halves + exact GELU + Mul) | Fused by `hip-fusion-transform` into one custom HIP kernel. f16/f32; static last axis |
| Frame-masked vision attention (head-major `Transpose` of f16 Q/K/V `[S, H, D]`, `MatMul`, scale, `Where(Equal(ids, ids^T))` mask, `Softmax`, `MatMul`, `Transpose` back) | Fused by `hip-fusion-transform` into `hip.multi_head_attention` with an id mask, which runs the flash prefill kernel and never writes the `[H, S, S]` scores. Needs one id vector for both axes, a mask fill of exactly negative infinity, H and D static, and no other value uses of the scores, probabilities and context. Scores and probabilities are fp32 in the kernel where the decomposed chain rounds them to fp16 |
| BiasGelu (`com.microsoft`) | Custom HIP kernel |
| FastGelu (`com.microsoft`) | Custom HIP kernel |
| Reciprocal | Custom HIP kernel |
| Sqrt | Custom HIP kernel |
| Exp | Custom HIP kernel |
| Log | Custom HIP kernel |
| Pow | Decomposed to Mul / Sqrt / Reciprocal for supported constant scalar exponents. Other constant scalar exponents use a custom HIP kernel. An exponent that is a DequantizeLinear of scalar constants counts as the constant it dequantizes to |
| Sub | Custom HIP kernel |
| Cast | Custom HIP kernel |
| CastLike | Simplified to Cast |
| Ceil | Custom HIP kernel |
| Round | Custom HIP kernel |
| Floor | Custom HIP kernel |
| Neg | Custom HIP kernel |
| Equal | Custom HIP kernel |
| Not | Custom HIP kernel |
| IsNaN | Custom HIP kernel |
| And | Custom HIP kernel |
| Or | Custom HIP kernel |
| Abs | Custom HIP kernel |
| Cos | Custom HIP kernel |
| Erf | Custom HIP kernel |
| Sin | Custom HIP kernel |
| Atan | Custom HIP kernel |
| Div | Custom HIP kernel. f16, bf16, f32, i32, and i64; rank 0–4 with NumPy broadcast. Same-shape f16 and bf16 divide in f32 and round once; broadcast f16/bf16/f32 Div lowers to `Reciprocal` + `Mul`, which rounds twice (and in f16 the reciprocal can overflow where a direct divide would not). Only integer broadcast Div reaches the kernel, which expands the operands via `hip_expand` in `wrap_div`; integers truncate toward zero |
| Mod | Custom HIP kernel |
| Sign | Custom HIP kernel |
| Where | Custom HIP kernel |
| Less | Custom HIP kernel |
| Greater | Decomposed to `Less(B, A)` |
| GreaterOrEqual | Decomposed to `Not(Less(A, B))` |
| LessOrEqual | Decomposed to `Not(Less(B, A))` |
| Min | Custom HIP kernel |
| Max | Custom HIP kernel |
| ReduceSum | Custom HIP kernel. Two of these in a row whose axes together are one run of consecutive axes (and with equal `keepdims`) are merged into one reduction |
| ReduceMax | Custom HIP kernel (f16/f32, i8/ui8/i16/ui16, i32/i64). Two of these in a row whose axes together are one run of consecutive axes (and with equal `keepdims`) are merged into one reduction. Between a DequantizeLinear and a QuantizeLinear of one per-tensor scale and zero point with 8- or 16-bit storage, the reduction runs on the quantized tensor and the two go away (`hip-fusion-transform`) |
| ReduceMin | Custom HIP kernel (f16/f32, i8/ui8/i16/ui16, i32/i64). Two of these in a row whose axes together are one run of consecutive axes (and with equal `keepdims`) are merged into one reduction. Between a DequantizeLinear and a QuantizeLinear of one per-tensor scale and zero point with 8- or 16-bit storage, the reduction runs on the quantized tensor and the two go away (`hip-fusion-transform`) |
| ReduceProd | Custom HIP kernel |
| ReduceMean | Custom HIP kernel. Two of these in a row whose axes together are one run of consecutive axes (and with equal `keepdims`) are merged into one reduction |
| ReduceSumSquare | Decomposed to Mul + ReduceSum, its ONNX function body. Same axes, `keepdims` and `noop_with_empty_axes` handling as ReduceSum |
| ReduceL1 | Decomposed to Abs + ReduceSum, its ONNX function body. Same axes, `keepdims` and `noop_with_empty_axes` handling as ReduceSum |
| ReduceLogSum | Decomposed to ReduceSum + Log, its ONNX function body. Same axes, `keepdims` and `noop_with_empty_axes` handling as ReduceSum |
| ReduceLogSumExp | Decomposed to ReduceMax / Sub / Exp / ReduceSum / Log / Add (`log(sum(exp(x - max))) + max`), which stays in range without the f64 of the ONNX function body; f16 slices longer than 32768 elements (or of unknown length) are summed in f32. With `keepdims = 0` the axes must be constant |
| CumSum | Custom HIP kernel |
| Pad | Custom HIP kernel (f16/f32, i8/ui8/i16/ui16, i32/i64). The opset<11 form, with `pads` and the fill `value` as attributes, is rewritten to the operand form first. Between a DequantizeLinear and a QuantizeLinear of one per-tensor scale and zero point with 8- or 16-bit storage, the pad runs on the quantized tensor with the code of a constant fill value and the two go away (`hip-fusion-transform`) |
| Tile | Static shapes with constant repeats become a broadcast: a unit dim is inserted before each repeated extent above one, `hip.expand` broadcasts the repeats, and a `tensor.collapse_shape` merges each repeat with its extent. The rocMLIR fusion folds these views into a neighbouring kernel; otherwise the expand kernel runs. A zero repeat, a dynamic shape, or a broadcast rank above 8 uses the custom HIP Tile kernel |
| Expand | Custom HIP kernel |
| GatherND | Custom HIP kernel |
| ScatterND | Custom HIP kernel (reductions: none / add / mul / min / max) |
| ScatterElements | Custom HIP kernel (reductions: none / add / mul / min / max) |
| Range | Custom HIP kernel |
| Size | Custom HIP kernel; folds to a constant for static shapes |
| NonZero | Custom HIP kernel |
| Gather | Custom HIP kernel |
| GatherElements | Custom HIP kernel |
| TopK | Custom HIP kernel, with host fallback for unsupported device shapes/types. A failed device-workspace request is an execution error, not a fallback trigger, so synchronization/free failures cannot be hidden. |
| RandomNormalLike | Custom HIP kernel. Output f16, bf16, f32, and f64; rank 0–8. The input contributes only its shape, including dynamic dimensions. `seed` makes the fill reproducible inside hip-ep; the generator is not bit-identical to another runtime. An absent seed comes from the clock. |
| ArgMax | Custom HIP kernel. f16, bf16, f32, f64, i8, ui8, i16, ui16, i32, and i64; rank 1–8. ui32 and ui64 are not supported. An empty reduction axis fails. NaN outranks every number; the first NaN wins unless select_last_index keeps the last. |
| Compress | Custom HIP kernel; a dynamic selected extent is scanned and read back before allocation |
| OneHot | Custom HIP kernel |
| LayerNormalization | Custom HIP kernel. A last-axis LayerNorm written as primitives (`ReduceMean` / `Sub` / square / `ReduceMean` / `Add(eps)` / `Sqrt` or `Pow` / `Div`, `Reciprocal` or `Mul`, optional per-channel scale and bias) is folded into one `hip.layer_norm` by `hip-fold-layer-norm`, which runs in the shared ONNX->HIP head, so both the default and the rocMLIR flows get it. The same chain over one axis in front of the last (LayerNorm2d over the channels of NCHW) is folded into `hip.transpose` + `hip.layer_norm` + `hip.transpose`. A preceding same-shape residual `Add` over the last axis is folded into the same kernel |
| InstanceNormalization | Custom HIP kernel. Rows of 16K elements or more use the GroupNorm split reduction with one channel per group |
| BatchNormalization | Custom HIP kernel; inference only (`training_mode` stays on ONNX) |
| GroupNorm (`com.microsoft`) | Custom HIP kernel; optional SiLU, NCHW or NHWC; f16, bf16, f32 and f64. Groups of 16K elements or more (`HIPDNN_EP_GROUPNORM_SPLIT_SIZE` overrides the threshold) use a split reduction over the runtime workspace, sized from the device's unit count and threads per unit; the result is deterministic. A channels-first apply past HIP's 32-bit launch limit runs on a capped grid with 64-bit indices (`HIPDNN_EP_GROUPNORM_APPLY_MAX_BLOCKS` lowers the cap for testing) |
| GroupNormalization | Same kernel as GroupNorm, NCHW, for the opset-21 per-channel scale and bias. The channel dimension must be static. The opset-18 per-group form is not supported |
| SkipLayerNormalization (`com.microsoft`) | Custom HIP kernel, add and norm fused, including the optional input bias. A skip of whole trailing rows (`[S, H]` or `[1, S, H]` against `[B, S, H]`) is fused too; any other broadcasting skip is decomposed to Add + LayerNormalization |
| EmbedLayerNormalization (`com.microsoft`) | Decomposed to Gather + Add + LayerNormalization. f16/f32 tables, i32 indices. A missing position-id input uses `0 .. sequence-1` when the sequence length is static. `mask_index` is the count of ones along the sequence; with no mask it is zeros |
| RMSNormalization | Custom HIP kernel |
| SimplifiedLayerNormalization | Custom HIP kernel |
| SkipSimplifiedLayerNormalization (`com.microsoft`) | Custom HIP kernel, add and norm fused. Feeding a grouped MatMulNBits (see below), one f16 row with a width that is a multiple of 32 also writes the int8 copy the group reads |
| BranchwiseRMSNorm (`com.microsoft`) | Lowered to RMSNormalization over the branch axis. f16/f32; the scale input is required |
| GatedRMSNorm (`com.microsoft`) | Custom HIP kernel; silu, swish or sigmoid gate. f16/f32 |
| EngramGate (`com.microsoft`) | Custom HIP kernel, including the optional `gated_value_normed` output. f16/f32 |
| HyperConnectionPreMix (`com.microsoft`) | Custom HIP kernel; folds a preceding Sigmoid. A 4-bit MatMulNBits producing that sigmoid gate is fused into its WMMA epilogue at prefill (f16, 4 branches, 1024+ rows). f16/f32. Feeding a grouped MatMulNBits, one f16 row also writes the group's int8 copy, as SkipSimplifiedLayerNormalization does |
| HyperConnectionPostMix (`com.microsoft`) | Custom HIP kernel; optional stream mix, fused with a following BranchwiseRMSNorm. f16/f32. With the norm fused and feeding a grouped MatMulNBits, one f16 row also writes the group's int8 copy of the flattened branches |
| LpNormalization | Decomposed to Mul / ReduceSum / Sqrt / Div |
| RotaryEmbedding (`com.microsoft`) | Custom HIP kernel |
| RotaryEmbedding (`ai.onnx`) | Custom HIP kernel |
| MRotaryEmbedding (`com.microsoft`) | Custom HIP kernel. Rank-3 input, `interleaved=0`, `is_packed_batching` 0 or 1, f16/f32 |
| GroupQueryAttention (`com.microsoft`) | Custom HIP kernels and hipBLASLt. In-op RoPE rotates `2 * cos_cache width` dims, which may be below the head size (partial rotary); `rotary_interleaved=1` with in-op RoPE is not supported |
| SparseAttentionIndexer (`com.microsoft`) | Custom HIP kernels, wave32 (RDNA) only. `qsa` policy with packed QK, head size 128, up to 8 heads, `token_budget / compress_ratio` ≤ 512, f16/f32. With `past_sequence_length`, `past_key` / `present_key` are max-capacity caches that may share one buffer. An MRoPE cos/sin table subgraph with constant section masks is folded into the op, which then reads the base tables through the position ids. The exported per-row counts subgraph (`ReduceSum(Where(selected_indices >= 0, 1, 0))`) is folded into an extra op output. Without a mask, an indexer whose selection only feeds DynamicSparseAttention is paired with it: rows that select every position skip scoring, and the rest are listed in block order |
| DynamicSparseAttention (`com.microsoft`) | Custom HIP kernel (WMMA), wave32 (RDNA) only. `selected_only` over the main KV cache, head size 128 or 256, up to 16 query heads per KV head, f16; the op's own rotary, q/k norm and `head_sink` inputs are not supported. A surrounding packed-QKV `Split`, per-head `SimplifiedLayerNormalization` + `MRotaryEmbedding` of q/k and `Mul(output, Sigmoid(gate))` are folded into the kernel. Paired with its indexer, an unsplit call runs the dense rows of a long enough prompt on the GQA flash prefill |
| PagedAttention (`com.microsoft`) | Causal attention with device-resident int32 cumulative lengths, past lengths and block tables. The generic FP16 separate-Q/K/V path supports head sizes up to 512 and distinct cache outputs (a full cache copy per call); it rejects rotary, windows, softcap, quantized/latent caches and optional inputs after the rotary tables. Optimized paths additionally support packed FP16 head-64 QKV with fused non-interleaved RoPE; FP16/FP32 separate head-256 Q/K/V with pre-applied RoPE; per-channel signed INT8 caches with optional residual8; and bounded BF16 drafting with QK norm and windowed RoPE (see contracts above). Optimized paths require caller-bound past/present aliases and validate metadata before cache writes. Their context limits are 4096 (packed FP16), 32768 (separate FP16), or 262144 (INT8), with power-of-two page sizes 16–4096. |
| MultiHeadAttention (`com.microsoft`) | Lowered to GroupQueryAttention or decomposed hipBLASLt/custom-kernel paths |
| Attention (`com.microsoft`) | Fused QKV split into GroupQueryAttention. Equal Q/K/V sizes may be inferred from a `[H, 3H]` weight. Bidirectional and causal, with static or dynamic batch and sequence. A rank-1 length or rank-2 padding mask becomes an additive attention bias. |
| Attention (`ai.onnx`, opset 23/24) | Lowered to GroupQueryAttention for supported rank-3/rank-4, causal/masked, output, and KV-cache forms. With `is_causal = 1`, a mask built as `Where(And(key padding, causal [, window]), 0, fill)` keeps the fused flash kernels: only the key-padding conjunct is kept, as a per-key bias. The kernels clamp that bias at -65504, so a `-inf` fill (including fp32 `-3.4e38` cast to fp16) masks a key the way -65504 does and a fully masked row stays finite. The causal conjunct is dropped only when both of its sides read one position `CumSum` or `Range` with the same constant offset. Fused prefill applies that bias at head dim 128; other head dims run the decomposed path. On a sliding-window layer with a separate past buffer, `present` rows older than the window (rounded down to 64 keys) are not written, since no later step reads them |
| MatMulNBits optimized paths (`com.microsoft`) | Raw blockwise weights; CUDA `weight_prepacked` layouts are rejected. Custom HIP kernels, with hipBLASLt for eligible wave64 INT4 prefill using one reusable FP16 weight scratch per session. Set `HIPDNN_EP_MATMUL_DP4A=0` before initialization to preserve FP16 activations instead of default-on narrow-M activation requantization. `HIPDNN_EP_EXPERIMENTAL_QWEN_PREFILL_GEMM=1` opts into measured gfx1151 WMMA configurations for symmetric INT4 Qwen prefill with M=256, group size 32 and (N,K) of (34816,5120), (5120,17408), or padded (5120,6144); other shapes and decode retain normal selection. The existing forced-WMMA override takes precedence. |
| MatMulNBits (`com.microsoft`) | Custom HIP kernel. With `HIPDNN_EP_ROCMLIR` on, a static f16 or f32 bits=4 op with no `g_idx` is split into `hip.unpack_int4`, a blocked `hip.dequantize_linear`, and `hip.matmul` with `transB = 1`, plus `hip.add` when a bias is present, and that chain is outlined into a rocMLIR kernel. `block_size` is a power of two and at least 16, and K is divisible by it. An omitted zero point is the inline constant 8. An explicit zero point is one f16 value per block; a packed uint8 nibble zero point is not split. An inline dense zero point is cloned into the kernel, and a file- or memory-backed zero point is a kernel argument. Dynamic shapes, other bit widths, and every rejected case stay on the custom kernel. `hip-fusion-transform` groups 2-4 bits=4 ops that read the same f16 activation into one `hip.matmul_nbits_group`. They need no `g_idx` and no bias, the same K, block_size and scale type, and either all symmetric weights or all packed uint8 zero points. A projection read only through column slices that tile it becomes one member per slice. SiLU(gate) * up over two members is folded in. A single activation row runs the group as one dp4a launch; other row counts run each projection ([custom_kernel_design.md](design/custom_kernel_design.md) section 10) An output read only through last-axis Slices that tile it is computed as one GEMM per slice over that slice's weight rows (`row_offset`), when the static matmul row count M is greater than one, `2 * N > (pieces - 1) * K`, and each piece's weights stay 16-byte aligned; such pieces are not split for rocMLIR |
| MatMulBnb4 (`com.microsoft`) | HIP dequant of FP4 (`quant_type` 0) or NF4 (`quant_type` 1) into `[N, K]`, then `hip.matmul` with `transB = 1`. The first packed value is the high nibble. Static shapes pull that dequant into the rocMLIR matmul kernel. A dynamic activation leaves the dequant on HIP and the GEMM on hipBLASLt. Block size 16, 32, 64, 128, or 256. `transB` must be 1 and `training_mode` must be 0 |
| QMoE (`com.microsoft`) | Custom HIP kernel. FP16 activations with 2-bit or 4-bit expert weights in the schema `[E, N, K/pack]` layout. Block size must be a power of two and at least 32. SwiGLU intermediates beyond the fp16 range do not overflow, as in the CPU reference: decode keeps them in fp32, and prefill stores such a row divided by a power of two, which is exact except for elements pushed into fp16 subnormals. The fc2 bias of a scaled row is added after the rescale. Sigmoid + correction-bias routing built outside the op (`TopK` over `Sigmoid(logits) + bias`, renormalized and scaled weights, two `ScatterElements` into the dense router inputs) is folded into the op and routed on the device from the fp32 logits |
| GatherBlockQuantized (`com.microsoft`) | Custom HIP kernel |
| QuantizeLinear | Custom HIP kernel. With rocMLIR, a per-tensor or per-axis saturating quantize after a convolution becomes the conv kernel's epilogue, so the kernel writes the integer type |
| DynamicQuantizeLinear | Decomposed to single-axis ReduceMin/ReduceMax, scale and zero-point math, and `hip.quantize_linear` with axis 0. A zero input range selects scale 1 |
| DequantizeLinear | Custom HIP kernel. With rocMLIR, a per-tensor or per-axis dequantize of a conv activation becomes the conv kernel's prologue, so the kernel reads the integer type. With rocMLIR autotuning on, an int4 or uint4 dequantize of constant weights runs inside the consuming kernel, which reads the packed 4-bit weights: a 1x1 conv filter (per tensor or per output channel), or a MatMul or Gemm B `[K, N]` (per tensor, per column, or blocked along K) |
| ConvInteger | A fully static ConvInteger in the entry block of `main_graph` is `hip.quant_conv`, described below. Every other ConvInteger is decomposed to Cast, Sub, and `hip.conv`, then Cast back to i32 when `65025 * (C/group) * product(kernel_shape)` fits in the f32 mantissa. A longer reduction accumulates in i32 and is not rewritten to `hip.gemm`. Rank-3 NCL and rank-4 NCHW with a static or dynamic batch; channels, spatial dimensions, and weights must be static. Rank-3 is expanded to the shared 2D path. Scalar or per-output-channel weight zero point. The `hip.quant_conv` form (int8 x int8 to i32, uint8 rebased by 128; only the rocMLIR flow, `ENABLE_ROCMLIRTRITON`, compiles it) plus one correction `hip.quant_conv` per zero point that is not the rebase offset. An omitted uint8 zero point is numeric 0 and is materialized so the rebase still gets that correction. The two corrections built from `x_zero_point` alone are computed for one image and broadcast over the batch. With a constant `x_zero_point` and a constant weight or `w_zero_point`, they are instead computed at compile time, per output position so padding is honoured, and added as one constant. A constant uint8 weight, and a constant `w_zero_point`, are rebased once rather than on every inference. A non-constant operand, or one over 2^26 elements, keeps the runtime ops for its term. A dynamic batch, a zero extent (an empty batch, for example), and any ConvInteger outside that block, stays on `hip.conv` |
| MatMulInteger | A fully static MatMulInteger in the entry block of `main_graph` is `hip.quant_matmul`, described below. Every other MatMulInteger is decomposed to Cast, Sub, and `hip.matmul`, then Cast back to i32 when `65025 * K` fits in the f32 mantissa. A longer K accumulates in i32. Rank 2–4. A static rank-2 B may be shared across dynamic batch and sequence dimensions, including a dynamic M. B's K and N stay static. An uninferred K on A still lowers and accumulates in i32. A per-row zero point requires a static M. A size-1 batch on A is expanded to the result batch. A rank-2 B stays one shared matrix, and an i32 `hip.matmul` passes batch stride 0 for it. Scalar or per-row / per-column zero point. The `hip.quant_matmul` form needs a rank-2 B, a scalar `a_zero_point`, and a scalar or per-column `b_zero_point` (int8 x int8 to i32, uint8 B rebased by 128, A passed as uint8 or int8; a leading batch of A folds into M; only the rocMLIR flow, `ENABLE_ROCMLIRTRITON`, compiles it). Each zero point that is not its rebase offset adds an elementwise term: `za * colsum(B)` from a `hip.quant_matmul` against a ones row, `zb * rowsum(A)` from one against a ones column, and `za * zb * K`. An omitted uint8 zero point is numeric 0 and is materialized so it still gets its term. A constant B has its uint8 rebase and its column sums computed once, and known zero points fold `za * zb * K` into one constant bias; a non-constant B or zero point keeps the runtime ops for its term. A dynamic shape, a zero extent (an empty M, for example), a rank-2 B violation, a per-row `a_zero_point`, and any MatMulInteger outside that block stay on `hip.matmul` |
| QLinearConv | Custom HIP kernel. 8-bit grouped NCHW, optional int32 bias. `NOTSET` uses the pads attribute. `VALID`, `SAME_UPPER`, and `SAME_LOWER` are resolved to explicit pads. Separate from the W4A16 `hip.qconv` fusion. With `HIPDNN_EP_ROCMLIR=1`, constant parameters move it to a rocMLIR i8 conv with a fused requantize; ui8 weights or a non-zero weight zero point add a second i8 conv over the zero point |
| QLinearAdd (`com.microsoft`) | Decomposed to DequantizeLinear + Add + QuantizeLinear; per-tensor scales fuse to `hip.qadd` |
| QLinearMul (`com.microsoft`) | Decomposed to DequantizeLinear + Mul + QuantizeLinear; per-tensor scales fuse to `hip.qmul` |
| QLinearConcat (`com.microsoft`) | Decomposed to DequantizeLinear + Concat + QuantizeLinear |
| QLinearGlobalAveragePool (`com.microsoft`) | Decomposed to DequantizeLinear + GlobalAveragePool + QuantizeLinear. `channels_last` is transposed around the pool |
| QLinearAveragePool (`com.microsoft`) | Decomposed to DequantizeLinear + AveragePool + QuantizeLinear. `channels_last` is transposed around the pool. Rank 3–5, int8 or uint8. Omitted strides are 1. `y_zero_point` may be omitted |
| QLinearLeakyRelu (`com.microsoft`) | Decomposed to DequantizeLinear + LeakyRelu + QuantizeLinear. int8 or uint8. `alpha` defaults to 0.01. `Y_zero_point` may be omitted |
| QLinearMatMul | Custom HIP kernel. Rank-2 8-bit. A and Y scales and zero points are per-tensor. B's scale and zero point are per-tensor or one value per column. Separate from the `hip.qmatmul` QDQ fusion. With `HIPDNN_EP_ROCMLIR=1`, constant parameters move it to a rocMLIR i8 matmul with a fused requantize; ui8 B or a non-zero B zero point add a second i8 matmul over the zero point |
| LinearAttention (`com.microsoft`) | Custom HIP kernel |
| GatedDeltaNet (`com.microsoft`) | Custom HIP kernel. Packed QKV, `gate_activation=qwen`, `beta_activation=sigmoid`, `qk_l2_norm=1`, f16/f32; optional `cu_seqlens` (ragged `[T, ...]` packing); no state capture |
| CausalConvWithState (`com.microsoft`) | Custom HIP kernel |
| VarlenCausalConvWithState (`com.microsoft`) | Custom HIP kernel. Packed token-major input, `activation` none/silu/swish, any `dilation`, f16/f32; `state_update_capacity=0` only (no `capture_count` or `state_update`) |
| NGramHashMapping (`com.microsoft`) | Custom HIP kernel. int32/int64 |
| VarlenCausalConvWithState (`com.microsoft`) | Matching FP16/FP32 kernel-4 SiLU convolution with three-element carry; see hybrid target contracts above. |
| GatedDeltaNet (`com.microsoft`) | Matching FP16/FP32 Qwen gated-delta with FP32 V-major recurrent state; no transition capture. |
| GatedRMSNorm (`com.microsoft`) | Matching FP16/FP32 grouped width-128 SiLU-gated RMS normalization. |
| MRotaryEmbedding (`com.microsoft`) | Packed FP32 head-256 partial rotary embedding, layout 1 and sections `[11,11,10]`. |
| Relu | Decomposed to Max |
| LeakyRelu | Custom HIP kernel |
| PRelu | Custom HIP kernel. Slope broadcasts onto X; f16/bf16/f32/f64 |
| LRN | Custom HIP kernel. Channel window, rank >= 2, f16/bf16/f32/f64 |
| Trilu | Custom HIP kernel. Keeps the upper or lower triangle of the last two dimensions; `k` must be a constant scalar |
| Clip | Decomposed to Max + Min |
| HardSigmoid | Decomposed to Mul + Add + Clip (`alpha` defaults to 0.2, `beta` to 0.5). f16 and f32 only; bf16 and f64 are left to another EP, since the emitted elementwise ops have no runtime path for them |
| MaxPool | Custom HIP kernel (f16/bf16/f32/f64, and i8/ui8). Between a DequantizeLinear and a QuantizeLinear of one per-tensor scale and zero point with 8-bit storage, the pool runs on the quantized tensor and the two go away (`hip-fusion-transform`), unless a window holds pad cells only |
| AveragePool | Custom HIP kernel. A pool whose one window covers the whole input (static spatial extents, kernel at least the input extent, no padding or dilation, f16/f32) becomes `hip.reduce_mean` over the spatial dims; a kernel larger than the input (`ceil_mode`) divides by the number of input elements |
| LpPool | Custom HIP kernel |
| Resize | Custom HIP kernel. nearest and linear on f16/bf16/f32/f64 and on int8/uint8. Integer linear interpolates the stored codes and truncates toward zero. A dynamic extent comes from a constant `scales` vector, or from a `sizes` vector read back to a host index when `scales` is absent. Window scales known only at run time are read back to the host once each; they size the output and are passed to the kernel, which samples with them. The copied N/C prefix scales must be constant 1. A Resize whose static output shape is its input shape is a copy for every mode and scale, as in ONNX Runtime, and no kernel runs for it |
| Upsample | Lowered through Resize (`asymmetric`, nearest `floor`). Schema 9 passes `scales` as an input; opset 7–8 stores them as an f32 attribute |
| GridSample | Custom HIP kernel |
| RoiAlign | Custom HIP kernel. avg and max modes, `half_pixel` and `output_half_pixel` (opset 10 has no attribute and uses `output_half_pixel`), f16/bf16/f32/f64. An out-of-range batch index yields zeros rather than an error. The number of regions and every input extent may be dynamic |
| GlobalAveragePool | Custom HIP kernel. With static spatial extents and f16/f32 it becomes `hip.reduce_mean` over the spatial dims |
| GlobalMaxPool | Custom HIP kernel |
| GlobalLpPool | Custom HIP kernel |

## Control flow

| Operation | Implementation |
|---|---|
| If | Outlined then/else functions with runtime branch dispatch. The condition is a single-element `i1`, `i8`, or `ui8` tensor, including a unit shape such as `tensor<1xui8>` |
| Loop | Outlined loop body with runtime loop dispatch |
| Scan | Outlined body with runtime scan dispatch. Supports ranked scan inputs, state variables, outer-scope captures, dynamic or zero sequence lengths, and stacked outputs. Input/output axes must be 0 and directions must be forward |

## Compiler-optimized operations

These operations are handled through standard MLIR transformations and generally do not require operation-specific runtime backend support.

| Operation | Implementation | Notes |
|---|---|---|
| Reshape | `tensor.expand_shape` / `tensor.collapse_shape` | Metadata-only where representable; dynamic dimensions are supported |
| Unsqueeze | `tensor.expand_shape` | Inserts size-one axes |
| Squeeze | `tensor.collapse_shape` | Removes size-one axes |
| Split | `tensor.extract_slice` | Produces tensor slices that bufferize to views |
| Slice | `tensor.extract_slice`, `hip.reverse`, or `hip.slice` | Constant forms decompose to tensor slices; a constant negative step on a static axis adds `hip.reverse` (one strided-copy launch, no parameter readback). Runtime indices, or a negative step on a dynamic axis, use the runtime path; constant parameters that still resolve against a static input pass to the kernel from host memory without a readback. The opset<10 form, with starts/ends/axes as attributes, is rewritten to the operand form first |
| Concat | `hip.concat` or `tensor.empty` + `tensor.insert_slice` | A static concat with more than one row before the axis and at least 4096 output elements is one `hip.concat` launch. Other concats bufferize to destination subviews and copies; `hip-forward-concat-slots` then has the producer of a packed slot (one row before the axis) write the slot in place, including a `hip.concat` or `hip.reverse` result |
| Shape | `tensor.dim` + `tensor.from_elements` | Static shapes fold to constants; dynamic dimensions remain runtime SSA |
| Constant | `arith.constant` or external constants file | Large values are externalized |
| ConstantOfShape | `arith.constant` when foldable | Produces a splat constant for constant shape inputs |
| Identity | SSA value forwarding | No runtime operation |
| Flatten | `tensor.collapse_shape` and, where needed, `tensor.expand_shape` | Metadata-only where representable |
| DepthToSpace | `tensor.expand_shape`, `hip.transpose`, `tensor.collapse_shape` | Rank-4 NCHW. `blocksize >= 1`, `C` divisible by `blocksize^2`, and output `[N, C / blocksize^2, H * blocksize, W * blocksize]`. Modes `DCR` (default) and `CRD`. `blocksize == 1` is the input |
| SpaceToDepth | `tensor.expand_shape`, `hip.transpose`, `tensor.collapse_shape` | Rank-4 NCHW. `blocksize >= 1`, `H` and `W` divisible by `blocksize`, and output `[N, C * blocksize^2, H / blocksize, W / blocksize]`. Inverse of DepthToSpace `DCR`. `blocksize == 1` is the input |

## Fusion and preprocessing

The frontend also recognizes or simplifies selected patterns before operation conversion, including approximate/FastGelu chains, Erf-based Gelu chains, the exported GroupNorm decomposition (Reshape to `[0, G, -1]`, InstanceNormalization with a constant scale and bias, Reshape back, per-channel Mul/Add and an optional SiLU, fused into one GroupNorm; a scale and bias other than 1 and 0 are folded into the per-channel scale and bias, together with a constant Mul/Add; the scale and bias must be inline constants, so an initializer above the ORT bridge copy threshold keeps the unfused form), supported Pow forms, LpNormalization decompositions, CastLike simplification, and model-exporter cleanup patterns.
