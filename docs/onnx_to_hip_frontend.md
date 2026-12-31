<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# ONNX-to-HIP Frontend

Converts ONNX dialect IR (produced by onnx-mlir) into HIP dialect IR at the MLIR
level using destination-passing style (DPS) with tensor types. Bufferization to memref
is handled by a separate `--one-shot-bufferize` pass.

```
model.onnx  -->  onnx-mlir  -->  onnx_dialect.mlir  -->  hip-mlir-opt --convert-onnx-to-hip
                                                           --one-shot-bufferize
                                                           --convert-hip-to-llvm ...
```

## Build Requirements

For general build instructions, see [quick_start.md](quick_start.md).

This feature is **optional** and disabled by default. To enable it, add
`-DONNX_MLIR_SRC=/path/to/onnx-mlir` (and optionally `-DONNX_MLIR_BUILD`)
to your CMake configure command. Without this flag, hip-mlir-opt and
hip-compiler build normally; the `--convert-onnx-to-hip` pass is simply
not registered.

**Known limitation:** onnx-mlir pins to an LLVM 22-dev commit (`0c2701fe7fa0`,
Nov 2025) and is not compatible with LLVM 23. If you are using LLVM 23, leave
`ONNX_MLIR_SRC` unset.

---

## Pass Pipeline

The `--convert-onnx-to-hip` pass performs the following transformations:

1. **Weight extraction** -- `onnx.Constant` ops are promoted to new function arguments
2. **Op mapping** -- ONNX ops are rewritten to HIP dialect ops (tensor DPS):
   - `ONNXMatMulOp` → `hip.hipblaslt.matmul`
   - `ONNXTransposeOp` → `hip.transpose`
   - `ONNXMulOp` → `hip.miopen.mul`
   - `ONNXSoftmaxOp` → `hip.miopen.softmax`
3. **Cleanup** -- `onnx.EntryPoint` is erased

The `hip-add-context-arg` pass must run before this pass to inject `!hip.context`
as function argument 0.

After this pass, the IR is in HIP dialect with tensor types. The standard
`--one-shot-bufferize` pass then converts tensors to memrefs, followed by the
existing `--convert-hip-to-llvm` pipeline.

---

## Op Mapping

### Compute

| ONNX | HIP | Backend |
|---|---|---|
| `MatMul`, `Gemm` | `hip.hipblaslt.matmul` | hipBLASLt |
| `NhwcConv` (`com.microsoft`) | transpose + `hip.conv` | rank-4 NHWC; static weights `[M, kH, kW, C/group]` are permuted at compile time |
| `Einsum` | transpose / reshape / strided slice + `hip.reduce_sum` + `hip.matmul` or `hip.mul` | static and run-time extents (a repeated letter needs a static one; only an axis declared as 1 broadcasts, and `hip.check_extent` fails the run when the run-time extents of a letter differ); any operand count, implicit outputs, ellipsis, repeated letters; hipBLASLt |

### Normalization

| ONNX / ORT Contrib | HIP | Backend |
|---|---|---|
| `LayerNormalization` | `hip.layer_norm` | custom HIP kernel |
| `InstanceNormalization` | `hip.instance_norm` | `instance_norm_kernel.hip`; long rows use `group_norm_kernel.hip` |
| `BatchNormalization` | `hip.batch_norm` | custom HIP kernel; inference only |
| `GroupNorm` (`com.microsoft`) | `hip.group_norm` | `group_norm_kernel.hip` |
| `GroupNormalization` | `hip.group_norm` | `group_norm_kernel.hip`; NCHW; per-channel scale and bias (opset 21), or constant per-group ones (opset 18); a following per-channel Mul / Add and SiLU fuse into it |
| `Relu` / `LeakyRelu` / `Add` over a single-use `InstanceNormalization` or GroupNorm (fused) | `hip.group_norm` with `activation`, `alpha`, `residual` | `group_norm_kernel.hip`; InstanceNormalization needs a static C |
| `RMSNormalization` | `hip.rms_norm` | `rms_norm_kernel.hip` |
| `SimplifiedLayerNormalization` | `hip.rms_norm` | `rms_norm_kernel.hip` |
| `GridSample` | `hip.grid_sample` | custom HIP kernel |
| `SkipLayerNormalization` | `hip.skip_layer_norm` | `layer_norm_kernel.hip`, including the optional input bias; a skip of whole trailing rows (`[S, H]` or `[1, S, H]` against `[B, S, H]`) is fused too, any other broadcasting skip falls back to `hip.add` + `hip.layer_norm` |
| residual `Add` + `LayerNormalization` (fused) | `hip.skip_layer_norm` | `layer_norm_kernel.hip` |
| primitive LayerNorm chain (fused) | `hip.layer_norm` | `layer_norm_kernel.hip` |
| `SkipSimplifiedLayerNormalization` | `hip.skip_rms_norm` | `skip_rms_norm_kernel.hip` |
| `BranchwiseRMSNorm` (`com.microsoft`) | `hip.rms_norm` | `rms_norm_kernel.hip`; per-branch gain via grouped scale |
| `GatedRMSNorm` (`com.microsoft`) | `hip.gated_rms_norm` | `rms_norm_kernel.hip` |
| `EngramGate` (`com.microsoft`) | `hip.engram_gate` | `rms_norm_kernel.hip` |
| `HyperConnectionPreMix` (`com.microsoft`) | `hip.hyper_connection_pre_mix` | `hyper_connection_kernel.hip` |
| `HyperConnectionPostMix` (`com.microsoft`) | `hip.hyper_connection_post_mix` | `hyper_connection_kernel.hip` |
| `HyperConnectionPostMix` + `BranchwiseRMSNorm` | `hip.hyper_connection_post_mix_norm` | `hyper_connection_kernel.hip` |
| `MatMulNBits` + `Sigmoid` + `HyperConnectionPreMix` | `hip.matmul_nbits_hc_pre_mix` (formed by `hip-fusion-transform`) | `matmul_nbits_kernel.hip` (`dequant_u4_to_fp16`, then `MatMulNBitsWMMA_HcPreMix`), two-op fallback below 1024 rows |
| LpNorm+Mul pattern (fused) | `hip.rms_norm` | `rms_norm_kernel.hip` |

The norm epilogue fusion folds the consumer of an InstanceNormalization or
GroupNorm into the norm's output pass:
`y = act(scale * (x - mean) * inv_std + bias + residual)`, with `act` one of
none, SiLU, ReLU or LeakyReLU. It matches `Relu(norm)`, `LeakyRelu(norm)`,
`Add(norm, r)` in either operand order, and `Relu(Add(norm, r))`. The norm, and
the Add when folded, must have no other user, the norm must not already apply
an activation, and `r` must have exactly the norm's type (no broadcasting).
That is the type of the norm's result. Where it is refined past the type of
the norm's input (a static extent on the result, a dynamic one on the input),
`hip.group_norm` takes `r` and the input with their own types, which must be
shape-compatible.
The conversion folds the LeakyRelu and the Add: its pattern outranks the plain
LeakyRelu and Add conversions, so the consumer never becomes a separate
elementwise kernel. A Relu converts to `hip.max(norm, +0)`, which
`hip-fold-norm-epilogue` folds (see below for where). A fused
InstanceNormalization becomes `hip.group_norm` with `groups = C`, which needs
a static C of at least 1.

The GroupNorm kernel multiplies `x - mean` by `scale * inv_std`. An unfused
InstanceNormalization runs on that kernel too when its rows are large enough
for the split reduction; the one-block kernel it keeps for smaller rows
multiplies by `inv_std` and then by `scale`. The two orders differ only when
`scale * inv_std` is outside the range of the compute type (fp32 for fp16,
bf16 and fp32 elements), where the first gives an infinity or a NaN.

The conversion folds a residual only when that type is static. Equal dynamic
types do not prove equal shapes (`[4, C, H, W]` and `[1, C, H, W]` are both
`tensor<?xCx?x?>`, and the Add broadcasts), and the kernel reads `r` with the
output's offsets. `hip-fold-norm-epilogue` runs right after the conversion
and folds `hip.add(norm, r)` of a dynamic type when every dynamic axis of `r`
traces to the norm's extent, then a following Relu or LeakyRelu. The trace
follows destination sizes through constant offsets, so a residual block whose
branch pads by 1 and convolves with a 3-wide stride-1 window is proven.

In fp16 and bf16 the kernel rounds the norm to the element type before it
adds the residual, and the sum before a LeakyRelu slope, so the result is
that of the separate ops. The statistics still accumulate in fp32.

The fused activation gives the result of the separate op's HIP kernel on every
input. The fused ReLU is `hip.max(y, +0)` as the HIP elementwise kernel
computes it, which is what `Relu` converts to: a NaN or -0 `y` gives +0.
`hip.max(+0, y)` returns such a `y`, so `hip-fold-norm-epilogue` leaves that
operand order alone.

On the rocMLIR path the fusion can outline a `hip.max` into a kernel, where it
is a maximum that returns a NaN operand. The Relu must then stay in that
kernel, or a NaN norm would become +0. `hip-fold-norm-epilogue` therefore runs
twice: in the shared head with `relu=false` (the residual add and the
LeakyRelu), and first in the tail with `relu`, which on the rocMLIR path is
after the fusion, so only a `hip.max` that is still a HIP op folds. On the
library path the tail follows the head directly. `hip.group_norm` holds the LeakyReLU slope as
an f32, where `hip.leaky_relu` multiplies f64 elements by an f64 slope, so a
LeakyRelu over f64 elements folds only when its slope is an f32 value; the
0.01 of a missing `alpha` attribute is not.

A LeakyRelu folds before the rocMLIR fusion. The fused LeakyReLU multiplies
by the f32 slope and rounds the product once, which is what the
`hip.leaky_relu` kernel and the ONNX Runtime CPU kernel compute. A
`hip.leaky_relu` that the rocMLIR fusion outlines multiplies by the slope
rounded to the element type instead, so in fp16 and bf16 its result can
differ in the last place, and it is -0 for every negative value when the
slope is below the type's range. On the rocMLIR path a LeakyRelu over a norm
therefore has the library path's result, not that of a LeakyRelu inside a
rocMLIR kernel. Folding it only after the fusion, as for the Relu, would keep
that kernel's rounding, but the kernel of a following convolution would then
apply the LeakyRelu as a prologue, which costs more than the norm's output
pass.

`SkipSimplifiedLayerNormalization` fuses Add + RMSNorm into one kernel:
`residual = x + skip [+ bias]; output = RMSNorm(residual) * weight`.

Both RMS-norm kernels are block-per-row with FP32 accumulation, and take a
packed `__half2` path for fp16 rows of even width.

A LayerNorm over the last axis written as primitives
(`ReduceMean`, `Sub`, `Pow(., 2)` or `Mul(d, d)`, `ReduceMean`, `Add(eps)`,
then `Div` by `Sqrt` / `Pow(., 0.5)` or `Mul` by `Reciprocal(Sqrt)` /
`Pow(., -0.5)` / `Div(1, Sqrt)`, with an optional per-channel scale and bias)
in f16 or f32 lowers to those HIP ops, and `hip-fold-layer-norm` folds the
chain into one `hip.layer_norm`, redirecting shape queries on the intermediates
to the input; a rank above 4 is matched through its collapse/expand pack. A
chain over one axis in front of the last one, such as LayerNorm2d over the
channels of an NCHW tensor with its scale and bias as `[C, 1, 1]`, is folded
into `hip.transpose`, `hip.layer_norm` over the last axis and the inverse
`hip.transpose`; on the rocMLIR path a neighbouring conv kernel takes the
transpose as a view. The
pass works on HIP ops and runs in the shared ONNX->HIP head right after
`hip-fold-batchnorm`, so any frontend that emits these ops gets it, and on the
rocMLIR path it runs before the fusion outlines the chain into kernels. The
norm accumulates in fp32. With no per-channel scale
the norm takes a constant scale of ones. A last-axis `hip.layer_norm` whose input
is a same-shape `hip.add` becomes `hip.skip_layer_norm`, which also writes
the sum when later ops read it.

`layer_norm_kernel.hip` normalizes each row with a group of threads (one wave
up to 256 16-byte chunks, e.g. 2048 fp16 or 1024 fp32 elements) that keeps the
row in registers, several rows per block. Ragged or unaligned rows, and rows
wider than the register budget, use a block-per-row fallback. Both use
shifted two-pass FP32 statistics.

### Attention

| ONNX / ORT Contrib | HIP |
|---|---|
| `GroupQueryAttention` | `hip.gqa` |

### Quantization

| ONNX | HIP | Backend |
|---|---|---|
| `QuantizeLinear` | `hip.quantize_linear` | `qdq_kernel.hip` |
| `DequantizeLinear` | `hip.dequantize_linear` | `qdq_kernel.hip` |
| `QLinearConv` | `hip.qlinear_conv` | `qlinear_conv_kernel.hip` |
| `QLinearAdd` (`com.microsoft`) | `hip.qadd` | decomposed, then QDQ fusion |
| `QLinearMul` (`com.microsoft`) | `hip.qmul` | decomposed, then QDQ fusion |
| `QLinearConcat` (`com.microsoft`) | DQ + Concat + Q | no fused kernel |
| `QLinearGlobalAveragePool` (`com.microsoft`) | DQ + `hip.global_pool` + Q | `channels_last` transposed around the pool |
| `QLinearAveragePool` (`com.microsoft`) | DQ + `hip.pool` + Q | `channels_last` transposed around the pool; without it the three fuse to `hip.pool` with quantized I/O |
| `QLinearLeakyRelu` (`com.microsoft`) | DQ + `hip.leaky_relu` + Q | int8 or uint8, then the f32 LeakyRelu kernel |
| `QLinearSigmoid` (`com.microsoft`) | DQ + `hip.sigmoid` + Q | int8 or uint8, then the f32 Sigmoid kernel |
| `QLinearMatMul` | `hip.qlinear_matmul` | `qlinear_matmul_kernel.hip` |

`QLinearMatMul` is the native ONNX op: rank-2 8-bit `a` of shape `[M, K]` times
`b` of shape `[K, N]`, with per-tensor f32 scales and zero points. `hip.qmatmul`
is a different op, the DequantizeLinear + MatMul + QuantizeLinear fusion, and
does not accept `QLinearMatMul`. Rank other than 2, f16 or bf16 scales, and
per-row or per-column quantization, stay `onnx.QLinearMatMul`. With
`HIPDNN_EP_ROCMLIR=1`, `hip-fuse-rocmlir-anchor` moves a `hip.qlinear_matmul`
with constant parameters to a rocMLIR kernel, in the same form as
`QLinearConv` below.

`QLinearConv` is the native ONNX op: 8-bit activations and weights, grouped 2D
windows, and an optional int32 bias. Input and output quantization is
per-tensor. Weight quantization is per-tensor or per output channel. `NOTSET`
keeps the `pads` attribute. `VALID` uses no padding. `SAME_UPPER` and
`SAME_LOWER` split the pad budget, with the extra pad at the end or the
beginning, and the kernel receives those explicit pads. `hip.qconv` is a
different op, the W4A16 1x1 QDQ fusion, and does not accept `QLinearConv`.
With `HIPDNN_EP_ROCMLIR=1`, `hip-fuse-rocmlir-anchor` moves a `hip.qlinear_conv`
with constant parameters to a rocMLIR kernel; ui8 weights or a non-zero weight
zero point add a second integer conv (see `docs/design/rocmlir-fusion.md`). Initializers above the ORT bridge clone
threshold are not inline constants, so large weights need
`XLNX_ABI_2_0_CLONE_EXTERNAL_DATA_THRESHOLD` raised for this route.

QuantizeLinear and DequantizeLinear storage is int8/uint8/int16/uint16 plus
int4/uint4. DequantizeLinear additionally accepts int32, which is where a QDQ
exporter puts a conv or gemm bias quantized at `input_scale * weight_scale`;
QuantizeLinear does not, because ONNX gives it no int32 output.
Granularity comes from the shape of `scale` rather than a flag: a
single element is per-tensor, a 1-D tensor is per-axis along `axis`, and
`block_size > 0` is blocked.

int4/uint4 imports as an 8-bit element type at the logical element count, two
values per byte, so the width travels as a `packed_int4` marker rather than in
the type. Constant lowering is the only producer of that marker and can only
reach `DequantizeLinear`, where the halved backing size makes the packing
observable; a `QuantizeLinear` writing 4-bit output looks identical in the IR to
one writing 8-bit. The quantize direction is implemented through the dialect,
lowering, and kernel, but nothing reaches it today, so its packed kernel has no
runtime coverage.

### Activation

| ONNX | HIP | Backend |
|---|---|---|
| `Relu` | `hip.max` against a 0-D zero | `wrap_elementwise` |
| `PRelu` | `hip.prelu` | `prelu_kernel.hip`. Slope broadcasts onto X, f16/bf16/f32/f64 |
| `LRN` | `hip.lrn` | `lrn_kernel.hip`. Rank >= 2, channel axis 1, f16/bf16/f32/f64 |

### Softmax

| ONNX | HIP | Backend |
|---|---|---|
| `Softmax` | `hip.miopen.softmax` | `hip_softmax_typed` for the last axis; `hip_softmax_strided_typed` for any other axis (normalized `axis` carried on the op). A missing `axis` is the last axis. Before opset 13, `axis` starts a flattened suffix and defaults to 1, so the importer marks such a node `legacy_axis_flatten` and only its last axis is lowered; other axes stay as `onnx.Softmax`. f16/f32; the kernels also take bf16, but the MorphiZen importer maps ONNX BFLOAT16 to f32 today |

### Element-wise Tensor Ops

| ONNX | HIP | Backend |
|---|---|---|
| `Add` | `hip.add` | `wrap_elementwise` |
| `ImageScaler` | `hip.mul`, or `hip.add` then `hip.mul` | `wrap_elementwise` |
| `Sum` | `hip.add` chain | Decomposed to `onnx.Add` after Gelu fusion. Variadic, NumPy broadcast |
| `Mul` | `hip.mul` | `wrap_elementwise` |
| `Sub` | `hip.sub` | `wrap_elementwise_sub` |

### Reduction

| ONNX | HIP | Backend |
|---|---|---|
| `ReduceMean` | `hip.reduce_mean` | custom HIP kernel |

### Concat

| ONNX | HIP | Backend |
|---|---|---|
| `Concat` | `hip.concat` or `tensor.empty` + `tensor.insert_slice` | static concats with more than one row before the axis and at least 4096 output elements are one `hip.concat` launch; others bufferize to destination subviews and copies |

### Zero-cost Metadata Ops (no kernel needed)

| ONNX | HIP | Notes |
|---|---|---|
| `Reshape` | `tensor.expand_shape` / `tensor.collapse_shape` | Zero-cost standard MLIR shape reinterpretation, no custom HIP op needed |
| `Unsqueeze` | `hip.unsqueeze` | Shape/stride reinterpretation only |
| `Squeeze` | `hip.squeeze` | Shape/stride reinterpretation only |

### Custom HIP Kernels (no vendor-library equivalent)

| ONNX | HIP | Notes |
|---|---|---|
| `Transpose` | `hip.transpose` | ND data permutation |
| `Gather` | `hip.gather` | Embedding lookup / index select |
| `Cast` | `hip.cast` | Type conversion |
| `Div` | `hip.div` | Element-wise division |
| `Pow` | `hip.pow` | Element-wise power |
| `Sqrt` | `hip.sqrt` | Element-wise square root |
| `IsNaN` | `hip.isnan` | Float input, 1-byte boolean output |
| `Upsample` | `hip.resize` | Schema 9 `scales` input and opset 7–8 `scales` attribute; asymmetric coordinates, nearest uses floor |
| `HardSigmoid` | `hip.mul` + `hip.add` + `hip.max` + `hip.min` | Clip(alpha*x + beta, 0, 1); decomposed pre-lowering; f16/f32 only |
| `HardSwish` | `hip.mul` (with the `HardSigmoid` decomposition) | x * HardSigmoid(x, 1/6, 0.5); decomposed pre-lowering; f16/f32 only |
| `LSTM` | `hip.gemm` + `hip.sigmoid` + `hip.tanh` + `hip.mul` + `hip.add` | Unrolled pre-lowering over a static sequence length; one input-projection Gemm per direction, one recurrent Gemm per step, skipped in the first step only for a zero initial state and a finite constant `R`; default activations; f16/f32 only |

Unmapped ops default to `hip.<OpType>`.

---

## Validation (Llama-3.2-1B)

Tested on `Llama-3.2-1B-Instruct` quantized ONNX model:

| HIP Op | Count |
|---|---|
| `hip.hipblaslt.matmul` | 80 |
| `hip.rms_norm` | 33 |
| `hip.add` | 32 |
| `hip.mul` | 16 |
| `hip.gqa` | 16 |
| `hip.silu` | 16 |
| `hip.quantize_linear` | 193 |
| `hip.dequantize_linear` | 274 |

Remaining `onnx.*` / `com.microsoft.*` ops: **0**.
