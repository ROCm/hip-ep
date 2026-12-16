<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Supported operations

This reference summarizes ONNX operations handled by the built-in ONNX-to-HIP pipeline. Support may be provided by a vendor library, a custom HIP kernel, decomposition into other operations, or standard MLIR tensor transformations.

The conversion registrations in `lib/Conversion/OnnxToHip/OnnxToHip.cpp` and the corresponding LIT/numeric tests are the source of truth. Individual operations may have data-type, rank, attribute, or dynamic-shape restrictions that are documented in their conversion and test files.

## Runtime-backed operations

| Operation | Backend or lowering |
|---|---|
| Conv | Custom HIP kernel. Rank-3 (NCL) is rewritten to a unit-height 2D conv; rank-4 (NCHW) and rank-5 (NCDHW) lower directly. With `HIPDNN_EP_ROCMLIR=1` on gfx1151 (on by default) or gfx12 (with `HIPDNN_EP_WINOGRAD=1`), a gated fp16 3x3 stride-1 pad-1 conv runs as a fused Winograd F(2x2, 3x3) kernel compiled ahead of time ([winograd-conv.md](design/winograd-conv.md)). With `HIPDNN_EP_ROCMLIR=1`, a 2D conv of a per-tensor dequantized 8-bit input and dequantized i8 weights with a zero weight zero point runs as a rocMLIR i8 conv scaled by `x_scale * w_scale`, with the bias, activation, and quantize after it in the same kernel |
| NhwcConv (`com.microsoft`) | Rank-4 NHWC activations and `[M, kH, kW, C/group]` weights are transposed into `hip.conv` and the result is transposed back. Static weights are permuted while lowering |
| ConvTranspose | One that only copies (one group per channel, `stride == kernel`, no padding, a readable filter of ones) is a nearest Resize. Otherwise, rank 4 with readable f16 / bf16 / f32 weights: stride-1 convolutions, one per stride residue (grouped ones for a grouped or depthwise ConvTranspose), see `hip-decompose-conv-transpose`. Otherwise custom HIP kernel |
| MatMul | hipBLASLt. One f16 activation row against a row-major `[K, N]` B with K ≤ 8192, N ≤ 16384 and N a multiple of 8 runs a custom GEMV instead; up to 4 rows against a B with N ≤ 512 run it once per row. Sibling f16 MatMuls of one activation with constant weights are merged into one wider MatMul first (`hip-merge-sibling-matmuls`), so a single row launches one GEMV for all of them |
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
| Xor | Decomposed to `Not(Equal(A, B))` on boolean operands |
| BitwiseAnd | custom HIP kernel |
| BitwiseOr | custom HIP kernel |
| BitwiseXor | custom HIP kernel |
| BitwiseNot | custom HIP kernel  |
| Abs | Custom HIP kernel |
| Cos | Custom HIP kernel |
| Erf | Custom HIP kernel |
| Sin | Custom HIP kernel |
| Atan | Custom HIP kernel |
| Div | Custom HIP kernel. f16, bf16, f32, i32, and i64; rank 0–4 with NumPy broadcast. f16 and bf16 divide in f32 and round once. Broadcast bf16/f32 Div lowers to `Reciprocal` + `Mul`, which rounds twice; broadcast f16 Div does so only for a scalar constant divisor with a normal f16 reciprocal, because the f16 reciprocal of a divisor below 2^-16 overflows to inf (0 / eps would become NaN). Other broadcast float Div runs in the native broadcasting elementwise kernel. Inside a rocMLIR-fused kernel, float Div becomes `tosa.reciprocal` + `tosa.mul`, widened to f32 for f16 operands. Integer broadcast Div expands the operands via `hip_expand` in `wrap_div`; integers truncate toward zero |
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
| TopK | Custom HIP kernel |
| RandomNormalLike | Custom HIP kernel. Output f16, bf16, f32, and f64; rank 0–8. The input contributes only its shape, including dynamic dimensions. `seed` makes the fill reproducible inside hip-ep; the generator is not bit-identical to another runtime. An absent seed comes from the clock. |
| ArgMax | Custom HIP kernel. f16, bf16, f32, f64, i8, ui8, i16, ui16, i32, and i64; rank 1–8. ui32 and ui64 are not supported. An empty reduction axis fails. NaN outranks every number; the first NaN wins unless select_last_index keeps the last. |
| Compress | Custom HIP kernel; a dynamic selected extent is scanned and read back before allocation |
| OneHot | Custom HIP kernel |
| LayerNormalization | Custom HIP kernel. A last-axis LayerNorm written as primitives (`ReduceMean` / `Sub` / square / `ReduceMean` / `Add(eps)` / `Sqrt` or `Pow` / `Div`, `Reciprocal` or `Mul`, optional per-channel scale and bias) is folded into one `hip.layer_norm` by `hip-fold-layer-norm`, which runs in the shared ONNX->HIP head, so both the default and the rocMLIR flows get it. The same chain over one axis in front of the last (LayerNorm2d over the channels of NCHW) is folded into `hip.transpose` + `hip.layer_norm` + `hip.transpose`. A preceding same-shape residual `Add` over the last axis is folded into the same kernel |
| InstanceNormalization | Custom HIP kernel. Rows of 16K elements or more use the GroupNorm split reduction with one channel per group |
| BatchNormalization | Custom HIP kernel; inference only (`training_mode` stays on ONNX) |
| GroupNorm (`com.microsoft`) | Custom HIP kernel; optional SiLU, NCHW or NHWC; f16, bf16, f32 and f64. NCHW groups that fit in one block's registers (up to 4096 16-byte vectors) take a single kernel that reads the input once; this covers groups of 16K elements or more when there are enough of them to fill the device. Other groups of 16K elements or more (`HIPDNN_EP_GROUPNORM_SPLIT_SIZE` overrides the threshold) use a split reduction over the runtime workspace, sized from the device's unit count and threads per unit. The apply grid is one vector per thread: channels-first always, channels-last only when a thread would otherwise walk more than a few dozen pixels. The result is deterministic. A channels-first apply past HIP's 32-bit launch limit runs on a capped grid with 64-bit indices (`HIPDNN_EP_GROUPNORM_APPLY_MAX_BLOCKS` lowers the cap for testing) |
| Norm epilogue (fused) | `Relu`, `LeakyRelu`, `Add(norm, r)` and `Relu(Add(norm, r))` over a single-use InstanceNormalization, GroupNormalization or GroupNorm fold into the GroupNorm kernel's output pass. The residual must have the norm's exact type; with a dynamic type it folds only when every dynamic axis is proven to have the norm's extent (`hip-fold-norm-epilogue`). InstanceNormalization needs a static, non-zero channel count. fp16 and bf16 results equal the separate ops: the norm is rounded before the residual is added, and the sum before a LeakyRelu. A fused ReLU gives +0 for a NaN or -0 value, as the separate `Relu` does. With rocMLIR on, a `Relu` that a rocMLIR kernel takes stays in that kernel, where it returns a NaN, and only a `Relu` left as a HIP op folds. A `LeakyRelu` folds before the rocMLIR fusion and keeps the fp32 slope of the standalone kernel; a `LeakyRelu` inside a rocMLIR kernel rounds the slope to the element type, so in fp16 and bf16 the two can differ in the last place. An fp64 LeakyRelu folds only when its slope is an fp32 value |
| GroupNormalization | Same kernel as GroupNorm, NCHW, for the opset-21 per-channel scale and bias. The channel dimension must be static. The opset-18 per-group form is not supported |
| SkipLayerNormalization (`com.microsoft`) | Custom HIP kernel, add and norm fused, including the optional input bias. A skip of whole trailing rows (`[S, H]` or `[1, S, H]` against `[B, S, H]`) is fused too; any other broadcasting skip is decomposed to Add + LayerNormalization |
| EmbedLayerNormalization (`com.microsoft`) | Decomposed to Gather + Add + LayerNormalization. f16/f32 tables, i32 indices. A missing position-id input uses `0 .. sequence-1` when the sequence length is static. `mask_index` is the count of ones along the sequence; with no mask it is zeros |
| RMSNormalization | Custom HIP kernel |
| SimplifiedLayerNormalization | Custom HIP kernel. A primitive RMS or L2 norm chain (Mul, ReduceMean or ReduceSum, Add, Sqrt or Reciprocal) over the last axis folds into it, a same-shape residual Add in front folds into SkipSimplifiedLayerNormalization's kernel, and a following Mul by a plain SiLU folds into GatedRMSNorm's kernel; the f16↔f32 Casts around an fp32 norm fold into the kernel |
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
| PackedSparseAttentionIndexer (`com.microsoft`) | Custom HIP kernels, wave32 (RDNA) only. `qsa` policy with a separate or packed key, head size 128, up to 8 heads, `compress_ratio` ≤ 32, `token_budget / compress_ratio` ≤ 512, f16/f32. The prepared block-key state (`past_key_state`), the raw pending keys (`past_kv_buffer`) and the `[complete blocks, pending count]` lengths stay on the device; `present_*` may alias `past_*`. At least one request (B >= 1) is required. Requests with inconsistent metadata leave their state unchanged and select nothing. `csa` policy, IndexShare, the gate buffer, `state_update_capacity` and the optional state-status output are not supported |
| DynamicSparseAttention (`com.microsoft`) | Custom HIP kernel (WMMA), wave32 (RDNA) only. `selected_only` over the main KV cache, head size 128 or 256, up to 16 query heads per KV head, f16; the op's own rotary, q/k norm and `head_sink` inputs are not supported. A surrounding packed-QKV `Split`, per-head `SimplifiedLayerNormalization` + `MRotaryEmbedding` of q/k and `Mul(output, Sigmoid(gate))` are folded into the kernel. Paired with its indexer, an unsplit call runs the dense rows of a long enough prompt on the GQA flash prefill |
| SparsePagedAttention (`com.microsoft`) | Custom HIP kernel (WMMA, shared with DynamicSparseAttention), wave32 (RDNA) only. `attention_mode=selected_only`, `selected_kv_source=main`, separate key and value, f16 query/key/value and paged caches `[blocks, block_size, kv_heads, head_size]`, head size 128 or 256, up to 16 query heads per KV head. The new keys/values are written through `block_table` first; each row then attends to its `selected_counts` entries of `selected_indices` (entries above the row's own position, negative entries and unmapped blocks are skipped; a row without a valid entry outputs zeros). A request whose `past_seqlens` plus tokens exceeds the block table is skipped. At least one request (B >= 1) is required. `key_cache_out` / `value_cache_out` are required and should alias the input caches, otherwise each call copies the caches; one cache must stay below 4 GiB. `attention_metadata` is accepted and ignored. The conversion refuses the auxiliary cache, `slot_mapping`, rotary, QK-norm, `head_sink`, quantized caches, `softcap`, `local_window_size` and the other attention modes |
| MultiHeadAttention (`com.microsoft`) | Lowered to GroupQueryAttention (including a rank-4 `attention_bias` mask, with or without an unshared past) or decomposed hipBLASLt/custom-kernel paths. On the rocMLIR path, a form with static shapes, one output and no key/value cache runs as one rocMLIR attention kernel: f16, bf16 or f32; separate, packed QKV or packed KV operands, or K/V split into heads; projection bias, `attention_bias`, `key_padding_mask` of rank 1 (lengths), 2 or 3, and `unidirectional` with as many queries as keys (see [rocmlir-fusion.md](design/rocmlir-fusion.md#attention-in-a-kernel)). Every other form runs on the HIP runtime kernel |
| Attention (`com.microsoft`) | Fused QKV split into GroupQueryAttention. Equal Q/K/V sizes may be inferred from a `[H, 3H]` weight. Bidirectional and causal, with static or dynamic batch and sequence. A rank-1 length or rank-2 padding mask becomes an additive attention bias. |
| Attention (`ai.onnx`, opset 23/24) | Lowered to GroupQueryAttention for supported rank-3/rank-4, causal/masked, output, and KV-cache forms. With `is_causal = 1`, a mask built as `Where(And(key padding, causal [, window]), 0, fill)` keeps the fused flash kernels: only the key-padding conjunct is kept, as a per-key bias. The kernels clamp that bias at -65504, so a `-inf` fill (including fp32 `-3.4e38` cast to fp16) masks a key the way -65504 does and a fully masked row stays finite. The causal conjunct is dropped only when both of its sides read one position `CumSum` or `Range` with the same constant offset. Fused prefill applies that bias at head dim 128; other head dims run the decomposed path. On a sliding-window layer with a separate past buffer, `present` rows older than the window (rounded down to 64 keys) are not written, since no later step reads them |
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
| QLinearSigmoid (`com.microsoft`) | Decomposed to DequantizeLinear + Sigmoid + QuantizeLinear. int8 or uint8. `Y_zero_point` may be omitted |
| QLinearMatMul | Custom HIP kernel. Rank-2 8-bit. A and Y scales and zero points are per-tensor. B's scale and zero point are per-tensor or one value per column. Separate from the `hip.qmatmul` QDQ fusion. With `HIPDNN_EP_ROCMLIR=1`, constant parameters move it to a rocMLIR i8 matmul with a fused requantize; ui8 B or a non-zero B zero point add a second i8 matmul over the zero point |
| LinearAttention (`com.microsoft`) | Custom HIP kernel. f32, f16 or bf16 per-token tensors with a matching or f32 state; the f16↔f32 Casts of an fp16 model with an fp32 recurrence fold into the op, and a gated delta rule's `A * softplus(a + dt_bias)` decay and `sigmoid(beta)` prologue folds into the kernel |
| GatedDeltaNet (`com.microsoft`) | Custom HIP kernel. Packed QKV, `gate_activation=qwen`, `beta_activation=sigmoid`, `qk_l2_norm=1`, f16/f32; optional `cu_seqlens` (ragged `[T, ...]` packing); no state capture |
| CausalConvWithState (`com.microsoft`) | Custom HIP kernel |
| VarlenCausalConvWithState (`com.microsoft`) | Custom HIP kernel. Packed token-major input, `activation` none/silu/swish, any `dilation`, f16/f32; `state_update_capacity=0` only (no `capture_count` or `state_update`) |
| PagedAttention (`com.microsoft`) | Custom HIP kernel. Causal (`is_causal=1`), separate key and value caches, f16, `scale`, head size up to 512. The conversion refuses `softcap`, quantized caches, the `LATENT` cache layout and the optional inputs after `sin_cache` (`slot_mapping`, `head_sink`, q/k norm, quantization scales). The `key_cache_out` / `value_cache_out` outputs are required; an output that is not the same buffer as its input cache costs a full cache copy per call |
| NGramHashMapping (`com.microsoft`) | Custom HIP kernel. int32/int64 |
| Relu | Decomposed to Max |
| LeakyRelu | Custom HIP kernel |
| PRelu | Custom HIP kernel. Slope broadcasts onto X; f16/bf16/f32/f64 |
| LRN | Custom HIP kernel. Channel window, rank >= 2, f16/bf16/f32/f64 |
| Trilu | Custom HIP kernel. Keeps the upper or lower triangle of the last two dimensions; `k` must be a constant scalar |
| Clip | Decomposed to Max + Min |
| HardSigmoid | Decomposed to Mul + Add + Clip (`alpha` defaults to 0.2, `beta` to 0.5). f16 and f32 only; bf16 and f64 are left to another EP, since the emitted elementwise ops have no runtime path for them |
| HardSwish | Decomposed to `x * HardSigmoid(x, alpha=1/6, beta=0.5)`, so Mul plus the HardSigmoid decomposition. f16 and f32 only, same gate as HardSigmoid |
| LSTM | Unrolled over the sequence into Gemm + Sigmoid + Tanh + Mul + Add, so the sequence length must be static; the batch may be dynamic. Per direction, one Gemm projects the input for every step with both biases folded in, and each step runs one recurrent Gemm. `forward`, `reverse` and `bidirectional`; optional `B`, `initial_h` and `initial_c`; any subset of `Y`, `Y_h` and `Y_c`. An omitted or constant-zero initial state keeps the ONNX result, NaN included: the first step skips the recurrent Gemm only when `R` is a constant with finite elements, and otherwise needs a static batch. Constant `W`, `R` and `B` are sliced per direction at compile time. f16 and f32 only. An f16 LSTM is evaluated in f16 arithmetic, as every f16 op is: every Gemm result and gate rounds to f16, and the projection of a step is rounded before its recurrent term is added. The ONNX Runtime CPU LSTM evaluates an f16 node in f32 and rounds only its outputs, so results differ by a few f16 rounding steps, without drift over the sequence. A projection or `Wb + Rb` beyond the f16 range (65504) is inf even where a later term would cancel it, as in the ONNX reference evaluator. `sequence_lens`, peepholes (`P`), `clip`, `input_forget`, non-default `activations` and `layout = 1` are left to another EP. With `HIPDNN_EP_ROCMLIR` and static shapes, the Gemms and the cell-state arithmetic of each step are rocMLIR kernels |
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
