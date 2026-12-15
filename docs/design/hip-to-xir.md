# Experimental HIP-to-XIR conversion

This opt-in proof of concept converts extracted static tensor HIP functions
to an externally provided XIR dialect. It follows the per-operation rewrite
structure of `OnnxToHip`, not the buffer-level `HipToLLVM` lowering.

The default build and normal ONNX Runtime execution-provider pipeline are
unchanged. When built with `HIPDNN_EP_ENABLE_XIR=ON`, `hip-onnx-runner --emit-xir`
exports an ONNX model through the native importer and tensor HIP pipeline.
The separate `hip-to-xir-opt` tool remains available for existing HIP IR.
Neither entry point compiles an NPU executable or implements heterogeneous
execution. Setting `HIPDNN_EP_PIPELINE` does not select XIR export.

## Build

First prepare the normal HIP-EP build dependencies. The optional target also
requires a separately built XIR dialect; this repository does not redistribute
that dialect, its compiler, or model artifacts. Supply its source and generated
header trees and the `XIRMLIR` library:

```bash
cmake -S . -B build <normal HIP-EP configuration options> \
  -DHIPDNN_EP_ENABLE_XIR=ON \
  -DHIPDNN_EP_XIR_SOURCE_DIR=/path/to/xir-source \
  -DHIPDNN_EP_XIR_BINARY_DIR=/path/to/xir-build \
  -DBUILD_HIP_UNIT_TESTS=ON
cmake --build build
ctest --test-dir build -R '^Hip(ToXIRContract|XirExport.*)Tests$' --output-on-failure
```

The source tree must expose `src/Dialect/xir/ir/xir_ops.hpp`; the build tree
must expose the corresponding generated headers and library under that same
relative directory. `HIPDNN_EP_XIR_LIBRARY` may override the library location.
The external library and HIP-EP **must use the same LLVM/MLIR revision, C++ ABI,
and compatible RTTI/assertion settings**. CMake checks file availability, not
binary compatibility. An arbitrary existing compiler installation is not a
supported dependency. This initial build integration is Linux-only.

No compatibility rewrites of upstream HIP or LLVM sources are performed by
these targets. Align the two toolchains before enabling the option. A clean
full HIP-EP build with the aligned external dependency remains a prerequisite
for promoting this draft beyond an experimental integration.

## Input contract and ordering

Run after frontend conversion and extraction of a supported tensor subgraph,
**before bufferization, constant externalization, memory planning, and runtime
interface generation**. The caller is responsible for producing this boundary;
the tool does not import ONNX or perform frontend graph cleanup.

- The module contains only defined single-block `func.func` operations.
- Each function starts with a `!hip.context` argument. It is removed only when
  no remaining operation uses it.
- Converted operands and results are positive-size static, unencoded tensors.
- Converted HIP compute operations use the function's context and one matching
  `tensor.empty` destination, with no regions and one result.
- Converted constants are inline dense tensor attributes, not external
  buffers/pointers.
- Unsupported operations and unsupported variants of known
  operations remain unchanged, without conversion error diagnostics. This
  includes unsupported attributes, types, shapes, and partial insert-slice
  initialization. Supported consumers can still convert across a HIP/XIR
  boundary; an unsupported producer does not block the rest of the graph.

The pass operates on a cloned module and verifies the converted module before
replacing the original body. Output may contain both XIR and original HIP
operations, with function return types unchanged. Parse errors, invalid IR,
rewrite-driver failures, and verification failures still fail the pass; partial
conversion does not disable verification. Keeping a HIP operation does not
assign it to a device or implement CPU/GPU execution.

The static floating-point coverage also includes Sigmoid, Tanh, LeakyRelu, Sin, Cos, Sqrt, Gelu,
Reciprocal, last-axis MIOpen Softmax, InstanceNormalization, inference BatchNormalization, rank-two or
batched MatMul, and Gemm with broadcast bias and alpha/beta scaling. LeakyRelu
uses XIR's f32 alpha attribute, matching the ONNX frontend. BatchNormalization
moves the channel axis to the last dimension and restores the original layout.
Rank-one MatMul and unsupported attributes remain HIP operations.
Gelu preserves the explicit `none` or `tanh` approximation mode. Reshaping a
`tensor.empty` destination produces a matching empty tensor rather than an XIR
compute node; reshaping initialized data does not bypass destination validation.

Inference `hip.layer_norm` converts to `xir.layernorm` for static f32 tensors,
last-axis normalization, `stash_type=1`, a matching one-dimensional scale and
optional bias, and finite nonnegative epsilon. Negative axes are normalized;
epsilon, operands and output ResultNames are preserved. Other axes, data types,
broadcast parameter forms, accumulation types, protected operations and
training outputs remain HIP. Conversion does not force NPU placement.

The L2-normalization form of `hip.rms_norm` converts to `xir.l2_normalize`
only for f32 data, `stash_type=1`, the last axis, zero epsilon, and a
one-dimensional constant scale of exactly `1/sqrt(N)`. `N` must be a power of
four so this scale is exactly representable; arbitrary gains, other epsilon
values, other accumulation types and multi-axis RMS normalization remain HIP.
The converter preserves epsilon as zero rather than substituting the Direct
frontend's `1e-12`. A single-use, constant per-tensor DQ/L2/Q chain is emitted
as `xir.qlinear_l2_normalize` with reciprocal scales, as required by that XIR
operation's quantize-direction scale convention. Epsilon and zero points are
retained. Per-axis or unrepresentable reciprocal parameters on such a chain
keep the RMSNorm in HIP. This
algebraic conversion does not promise bit-identical GPU/NPU floating-point
execution or change the behavior of the normal ONNX-to-HIP pipeline.

ReduceSum, ReduceMax and floating-point ReduceMean convert when their nonempty axes are
constant. Negative axes are normalized, the inferred output shape and any
cached `reduced_axes` are checked, and `keepdims` is preserved. Dynamic or empty
axes, duplicate or invalid axes, and unsupported attributes remain HIP
operations. This semantic conversion does not force NPU placement.

Tensor Cast preserves shape and uses the actual HIP result storage type,
including its signedness, matching HIP lowering. The ONNX `to` attribute must
agree with its floating type or integer width. Constant-shape Expand validates
the full broadcast result. Dynamic shape operands and incompatible shapes are
not converted.

First-index f32 ArgMax preserves the axis, i64 indices and `keepdims` through
a named shape view. Scalar positive-normal 8/16-bit DQ inputs can use quantized
ArgMax only when the complete storage range has finite dequantized values.
The retained dimension and any inverse reshape keep truthful original tensor
names so partition boundaries do not reference unnamed intermediate results.

A single-use, static f32 stable LogSoftmax decomposition (max, subtraction,
exponential, sum, log, subtraction) is reconstructed as `xir.log_softmax`.
Both reductions must retain the same single axis, and every intermediate must
have only its expected consumers. Protected attributes, shared intermediates
and other data types prevent this fusion.

Scalar-QDQ Where converts to `xir.qlinear_where` with a byte-valued condition,
broadcast-compatible shapes and 8/16-bit storage. It preserves each dynamic
operand's quantization parameters. Finite floating constants are quantized
with f32 division, ties-to-even rounding and saturation; every output storage
code must pass an exhaustive Q/DQ round-trip check. The indices or condition
are never requantized as data. Shared floating Where results remain HIP.

Scalar-QDQ uint16 TopK supports static rank-one through rank-four inputs,
constant K, largest-first sorted results and axes of at most 65,536 elements.
The selected axis is moved last; ranks below three are promoted temporarily.
`xir.qlinear_topk` packs values and raw uint16 indices along dimension zero.
Separate slices restore the original shapes, f32 values and i64 indices.
Input/output quantization parameters on the packed operation are identical:
indices must never be dequantized using the values' scale or zero point.
Each actual result keeps its own original name. Internal packed buffers have
no fabricated original-ONNX name. Missing multi-result names are not guessed.
Unsupported types, flags, shapes, destinations and attributes retain HIP TopK.
Lossless uint16-to-i64-to-i32/f32 cast chains can use an integer unit-scale
requantize or unit-scale dequantize, preserving other consumers and final names.

Scalar `DQ -> Expand -> Q` can use quantized broadcast Add with a zero tensor
after exhaustively proving the f32 DQ/Q round trip for every 8/16-bit storage
code. The zero tensor only expands the required singleton axes. Quantized
TopK values can similarly bypass a proven identity DQ/Q pair. This is not a
general removal of named QDQ boundaries; unrelated DQ/Q chains stay intact.

Rank-four group-one ConvTranspose carries dilation, padding and output padding
to XIR, transposing NCHW activations and IOHW weights. For constant integer-QDQ
weights it spatially pre-flips a private copy, matching the existing AIE XIR
frontend convention; other consumers of the original weights are unchanged.
This export path targets the AIE frontend, not the CPU frontend variant which
performs that flip during lowering.

Static floating-point Pad supports constant, edge and reflect modes, including
constant selected axes and scalar constant or integer-QDQ fill values. Pads are
interleaved into XIR order. Cropping, wrap mode and dynamic parameters remain
HIP operations. Converting an operation does not assert NPU kernel support.

A single-use scalar `DQ -> zero-filled Pad -> Q` can be emitted directly as
`xir.qlinear_pad` for matching signed/unsigned 8-bit storage, identical constant
f32 scales and zero points, and nonnegative static padding. The converter checks
all 256 input values to prove the f32 DQ/Q round trip preserves each integer;
the padded integer is the output zero point. Shared DQ users remain intact,
while shared floating Pad results, protected operations, per-axis/runtime
parameters, other modes and nonzero fill values retain the floating chain.
For rank-four padding on the last dimension with no batch/channel padding,
the integer Pad is represented between NCHW-to-NHWC and inverse transposes,
permuting padding pairs and retaining transpose lineage in ResultNames. This
keeps spatial padding off the channel dimension used by downstream mapping
without altering values, output layout, X3 passes or placement policy.

Static Gather supports signless i32/i64 indices, normalized axes and checked
constant index bounds. A constant scalar index becomes a rank-preserving Slice
followed by Reshape; the Slice's ResultNames record that shape view of the
original Gather output. GatherElements currently supports i32 indices only.
The i64 variant remains HIP until lossless index lowering with valid partition
tensor names is available; runtime indices are never silently narrowed.
An i64 index tensor produced by exact uint16 extension is an exception: the
GatherElements conversion can directly use those original uint16 values,
retaining wide indices for other consumers. Arbitrary i64 indices still remain HIP.

Scalar `DQ -> Slice -> Reshape -> Q` may become integer Slice/Reshape when all
8-bit or 16-bit input values provably survive the f32 quantization round trip.
Slices require static nonnegative bounds, positive strides and matching inferred
shapes. Shared floating results and protected operations retain their semantics.

Additional scalar-QDQ canonicalizations preserve all input/output scales and
zero points rather than removing intermediate rounding:

- Last-axis f32 LayerNorm with constant quantized weights and int32 DQ bias can
  become `xir.qlinear_layernorm` before downstream bias constant folding.
- Rank-four dynamic Add/Mul with a channel-last transpose producer can be
  represented as channel-last `xir.qlinear_eltwise`, with inverse output
  transpose and truthful ResultNames lineage. A shape-preserving DQ/Div/Q chain
  may supply the layout anchor; its arithmetic and quantization remain intact.
  Scalar DQ/Q chains may also carry the layout anchor without removing their
  requantization. One operand may be a constant `[1,C,1,1]` channel vector;
  both Add and Mul retain their individual qparams and output rounding. This
  keeps channelwise Mul/Add and subsequent residual Add in the same layout.
  Constant `[C,1,1]` operands are promoted with a leading unit dimension and
  explicit Reshape lineage. Sub uses this path only with a constant channel
  operand; operand order is preserved. Dynamic Sub remains on the existing
  path because early fusion can displace downstream normalization reductions.
  Unanchored operations and other constant shapes use the existing pipeline.
- Non-transposed rank-three MatMul with constant rank-two weights, or rank-three
  and rank-four MatMul with runtime weights having identical batch dimensions, can become
  `xir.qlinear_matmul`; mixed 8/16-bit storage retains each operand's own qparams.
  Runtime-weight batch broadcasting, shared floating products, bias operands,
  non-scalar qparams and protected operations remain on the existing path.
  Rank-four attention chains with non-unit scalar-QDQ multipliers stay on the
  existing path, including through mask Add and Softmax. Early quantized MatMul
  fusion can otherwise displace already-covered scale nodes. Exactly unit
  scalar multipliers are checked using their f32 dequantization arithmetic.
- Multiply by the reciprocal of a constant dequantized power of two can be
  represented as division when both denominator and reciprocal are normal f32
  values. For other divisors, a single-use rank-four scalar-QDQ result, or a
  rank-three result with a rank-zero constant divisor, can become quantized DIV
  only after exhaustively checking every 8/16-bit input level and
  every constant divisor. The proof compares the actual f32 reciprocal/multiply
  and divide paths after output rounding and saturation, with the original
  input/output scales and zero points. Constant denominators are limited to
  16 elements; zero/non-normal divisors, overflow, per-axis quantization and
  any output mismatch reject the rewrite. The final quantized tensor retains
  its ResultNames; the potentially different floating product is not aliased
  to a division. Rank-three scalar division preserves the input/output shape
  and layout without adding a spatial transpose or reshape. Shared floating
  product consumers prevent this rewrite.

Shared floating outputs, per-axis/runtime qparams, invalid scales and protected
operations do not enter these quantized fusions. These are HIP-side semantic
and layout conversions, not forced NPU placement. Broad early Add/Mul fusion
and GridSample experiments that lost original-node coverage are not included.

Static `tensor.expand_shape`, `tensor.collapse_shape`, and
`tensor.extract_slice` produced by the native HIP head are converted too.
The exact static expand/transpose/collapse patterns for SpaceToDepth and
DepthToSpace (DCR and CRD) are recovered as XIR spatial rearrangements with
the same channel-last layout boundary as the ONNX frontend. Other reshape
and transpose combinations are not treated as spatial rearrangements.

After conversion, HIP-to-XIR normalizes vector flattening before handing the
module to X3. A transpose of a tensor with at most one non-unit dimension may be bypassed
by a following reshape, including through constant scalar operand-form Q/DQ.
This covers post-pooling vector flattening without changing matrix/attention
layout structures recognized by X3. The Q/DQ
operations are retained in their original order, with transformed tensor-name
lineage. Shared branches retain their original shapes and operations. True
data-reordering permutations, matrix layouts, per-axis Q/DQ, encoded tensors and protected
reshapes are not rewritten.

Scalar-QDQ rank-three Add with a constant rank-two operand matching the final
two dimensions becomes a native-layout `xir.qlinear_eltwise`. This preserves
independent input/output scales and zero points without introducing spatial
transposes. Both operand orders are supported; shared floating outputs,
non-saturating quantization and protected attributes retain the original path.
Spatial rank-four Add also accepts a full-shape constant when its other input
has the existing channel-last layout anchor. The integer constant is transposed
with the activation, while the external NCHW output and quantization are retained.

GatherElements can consume an i64 `xir.qlinear_argmax` result through unit-scale
index requantization when the argmax output scale/zero point are exactly 1/0
and its selected dimension is at most 2^24. The bound keeps every possible
index exactly representable even through f32 requantization. The original
i64 result remains available to other users; arbitrary i64 indices, encoded
tensors, protected attributes and non-unit output quantization are not narrowed.

Where feeding only Reshape-to-Quantize branches can share one scalar quantizer
before the reshapes when every branch uses identical quantization parameters.
The existing quantized-Where pattern then handles the selection without
duplicating it. Each output keeps its original shape and name. Floating users,
shared reshape outputs, differing quantization parameters, protected attributes
and non-dominating parameters prevent this grouped rewrite.

Positive constant reciprocal multiplication can use a one-tap quantized
convolution without reassociating it into division. The exact f32 reciprocal
becomes a per-output-channel weight scale, with only zero/one integer weights:
an identity channel map preserves independent channels, while a single input
channel can fan out across a rank-three broadcast vector. This retains the
original DQ, reciprocal rounding, multiply and output-Q arithmetic rather than
assuming multiplication by a reciprocal equals division. Supported inputs are
rank-three sequences or rank-four spatial tensors with at most 256 channels,
scalar 8/16-bit quantization and positive finite normal reciprocals. Shared
floating outputs, dynamic/nonpositive denominators, protected attributes and
unsupported broadcasts keep the original path. Output layouts and original
quantized tensor names are restored explicitly. This is a frontend semantic
rewrite; board precision, cost and equality of compiled XARs require separate
validation.

Scalar DQ/HIP GridSample/Q chains emit `xir.qlinear_grid_sample` with explicit
NCHW/NHWC layout boundaries. Nearest/bilinear sampling, all three padding modes,
align-corners and independent input/grid/output parameters are retained.
Only matching static rank-four shapes and finite positive scalar 8/16-bit
quantization are supported; shared floating results and protected attributes
keep the original HIP operation. A following scalar-QDQ Mul uses its original
stored layout instead of another spatial transpose, retaining broadcasting
and the Q/DQ boundary before subsequent reductions.

Positive-stride static Slice between scalar DQ and Q can remain in integer
storage when an exhaustive f32 round-trip check proves all 8/16-bit input
codes are preserved. Bounds, strides, attributes, shape and output names are
checked; shared floating slices keep their original branch. Channel-axis
Concat of dynamic rank-four DQ inputs can requantize each input before joining
them. With an existing channel-last source it uses NHWC and restores NCHW;
otherwise it retains the original stored layout to avoid introducing new
transposes into downstream reductions.
Explicit scalar `REQUANTIZE` preserves the original DQ/Q arithmetic without
depending on downstream float-QDQ transpose propagation. Output quantization
remains unchanged, and branch operations are inserted where parameters dominate.

Small static integer Expand can use repeated-input Concat without arithmetic
or narrowing, including i32 index tensors. The rewrite preserves rank, limits
each expanded dimension to six copies and the total expansion to 64 copies,
and leaves wider integers, floating point, rank promotion and protected
attributes unchanged. Dynamic scalar-QDQ Sub retains its original stored
layout, unlike spatial constant subtraction. This avoids introducing a new
transpose into subsequent floating reductions; their axes, layout and
intermediate Q/DQ rounding are not changed.

Scalar DQ/ReduceMean/Q with a channel-axis, keep-dimensions reduction can use
`xir.qlinear_reduction_mean` when its integer input already restores NCHW.
The rewrite retains that input and the original reduction axis; it does not
transpose the reduction into NHWC. Quantization must have finite positive
scalar scales and matching 8/16-bit storage, and shared floating results
remain on the original path.

HIP Less between scalar-dequantized 8/16-bit tensors can use quantized GREATER
with reversed operands and their respective quantization parameters. Its ui8
result uses unit scale and zero zero-point. HIP And becomes unit-quantized Mul
only when both inputs are proven 0/1 results of such comparisons, optionally
through plain element-count-preserving Reshape/Transpose operations.
Arbitrary ui8 tensors and external mask inputs are not assumed to be boolean;
protected attributes and unsupported variants retain their HIP operations.

An integer Cast to f32 followed by scalar Quantize can use `REQUANTIZE`
with unit input scale and zero input zero-point. The integer input is retained
without narrowing; the output keeps its original scale, zero-point and name.
This covers signed/unsigned 8/16-bit and signed 32-bit inputs, not unsigned
32-bit or 64-bit values. Shared floating Cast results retain their original
branch, and protected operations or non-saturating quantization are unchanged.

Signed/unsigned 32/64-bit integer transposes become named Reshapes when only
singleton axes move and the order of all non-singleton axes is unchanged.
The input storage and values are unchanged. Protected attributes, encoded or
dynamic shapes, reordered non-singleton axes and 8/16-bit layout anchors keep
the original transpose.

Identical 8/16-bit inverse-transpose branches sharing a named transpose can
reuse a protected identity Reshape carrying their common ResultNames.
This keeps one shared named boundary when X3 folds the inverse transposes,
rather than exposing separately reconstructed copies of the original tensor.
Only static, unencoded inverse permutations with identical branch attributes
and no other inner-transpose users are eligible; values and storage do not change.

The same HIP-side phase recognizes complete integer DQ/Transpose/Conv/Transpose/Q
chains and emits `xir.qlinear_conv2d`, `xir.qlinear_transposed_conv2d`, or
`xir.qlinear_depthwise_conv2d`. The depthwise path preserves IHWO weights and
requires matching rank-four multiplier-one shapes; shared floating outputs,
protected attributes and unsupported quantization remain unchanged.
This supports an ordinary or transposed convolution without bias or with a
constant int32 bias dequantized by scalar or output-channel parameters,
constant 8-bit weights, scalar 8/16-bit activation quantization and
scalar or output-channel weight quantization. Weight bytes are reordered from
OIHW or IOHW to OHWI; all scales and signed/unsigned zero points are retained as XIR
quantization attributes. Input/output integer transposes preserve the original
external layouts and transformed result-name lineage. Shared input and weight
branches remain intact. Shared floating outputs, per-axis activations, other
weight axes, non-saturating quantization, raw floating or nonconstant biases,
and other convolution kinds
are left for the existing pipeline. Transposed-convolution weights have already
been spatially reversed by the HIP operation conversion; fusion does not reverse
them again, and preserves stride, padding, dilation and output padding.
Transposed convolutions whose input producer graph has no block argument are
left unfused, preserving downstream constant-only branch folding. This is
complete quantized-convolution
fusion, not removal of rounding boundaries from arbitrary Q/DQ chains.
Quantized biases retain their original integer values and independent
`b_scale`/`b_zero_point` attributes, including nonzero signed zero points.
Shared floating bias consumers are preserved.
The Conv1D promotion path is also recognized when all three layout reshapes
insert/remove exactly one unit spatial dimension: NCW/OIW to NCHW/OIHW before
the input/weight transposes, and NCHW back to NCW before output quantization.
This path requires scalar weight quantization and retains reshape/transpose
name lineage, independent bias parameters and shared floating input branches.
Partial promotion chains, protected reshapes and shared floating outputs are
not fused.
Biased convolutions feeding CRD DepthToSpace through dequantization/layout
operations remain in floating XIR until the existing downstream convolution
and channel-reordering passes run. Early quantized fusion changes that pass
ordering and can invalidate uses when the downstream CRD rewrite replaces its
producer. This structural guard is independent of model names or placement;
the convolution and its quantization boundaries are not removed.

Scalar DQ/Transpose/SpaceToDepth/Transpose/Q chains use a one-hot quantized
convolution with stride equal to the block size, matching the direct frontend's
representation. The OHWI kernel selects each spatial offset and input channel
in SpaceToDepth order; its weight scale is one and zero point is zero. Input
and output quantization parameters remain independent. This bounded rewrite
supports block sizes 2–4, at most 64 input channels and 8/16-bit storage with
finite normal scalar scales. Shared floating inputs remain intact; shared
floating outputs, per-axis quantization and unsupported variants stay unchanged.

Scalar `DQ → Reshape → Q` also becomes an integer reshape when both quantizers
have constant f32 scales and identical 8/16-bit zero points/storage types. Static,
unencoded intermediate reshape chains are traversed without modifying shared
floating consumers. Before rewriting, the pass exhaustively checks all 256 or
65,536 input levels using the actual input and output scales and f32
round-to-nearest-even multiply/divide/quantize semantics. Different scales are
accepted only when every quantized value is unchanged; proximity alone is not
sufficient. Non-normal scales, overflowing or nonidentity round trips,
different zero points, per-axis quantization, wider storage, protected
reshapes and shared final floating reshape outputs are not folded.
Shared dequantized inputs and intermediate reshape users remain intact, and
the integer reshape keeps the quantized output's result names and the original
tensor ordering.

Scalar `DQ → Transpose → Q` uses the same exhaustive f32 round-trip criterion
before becoming an integer transpose. It requires static, unencoded tensors,
a valid permutation, identical 8/16-bit storage and zero points, normal positive
scales, and a single quantized consumer of the floating transpose. Protected
operations and per-axis quantization stay unchanged. The integer transpose
keeps the final quantized tensor's ResultNames; distinct original transpose
outputs are not renamed as aliases of their inputs. Shared DQ consumers remain
intact. This exposes the integer layout anchor before elementwise fusion.

`Relu(DQ(x))` is removed when scalar operand-form dequantization of unsigned
8-bit input is proven nonnegative: zero point zero, positive normal f32 scale,
and finite output across the full input range. The replacement dequantization
retains the ReLU output names without changing shared dequantized consumers.
Signed inputs, nonzero zero points, per-axis or runtime scales, unsupported
types and protected operations are left unchanged.

An i64 reduction widened from i32 can jointly lower its `Cast(f32) → Q`
and sibling `Greater(sum, 0)` consumers. For reductions of 1–256 elements,
the conversion uses a quantized A32 result together with a coarse interval
correction, rather than assuming that the external i32 values form a binary
mask. Larger reductions retain the original widening and i64 ReduceSum and
use an i64-input REQUANTIZE for the suffix. Existing X3 mappings decide placement.

This rewrite requires static unencoded shapes, scalar normal f32 output
scale strictly between zero and two, zero point zero, unsigned 8/16-bit output,
and saturating quantization. It exhaustively compares f32 division against
multiplication by the rounded reciprocal for every nonnegative integer through
the saturation transition, including ties-to-even rounding. A scale that
changes even one quantized code is rejected. Reciprocal coefficients must also
remain finite with a conservative bound covering all signed-i64 inputs.

For the short-reduction path, let `S` be the exact sum of `N <= 256` signed
i32 elements. Requantize each element to signed i16 with scale `2^17`, sum
those codes, and requantize the sum with scale `256` to obtain `T`. Each first
conversion has error less than one code, including f32 rounding. The coarse
sum is bounded by `N * 16384 <= 2^22`, so it is exactly representable in f32
and cannot overflow its integer accumulator. Consequently
`abs(T - S / 2^25) <= N / 256 + 0.5 <= 1.5`.

If `T > 2`, `S >= 1.5 * 2^25`, well above the guarded output saturation
transition, so select the maximum unsigned output code. If `T < -2`, select
zero. Otherwise `abs(S) <= 3.5 * 2^25 < 2^31`; the A32 modular accumulation
has the exact signed final sum, even if intermediate additions wrap. Only
small exactly representable integers affect nonsaturated output codes;
large positive and negative sums saturate. Two quantized Where operations
apply this correction before testing positivity. The coarse path must not
be removed merely because sample inputs are binary. This construction does
not expose or claim to preserve an arbitrary i64 sum result; any additional
consumer of that result prevents the rewrite.

For the retained wide path, nonnegative inputs below the saturation
transition are small exact integers, while larger inputs saturate. Negative
inputs clamp to zero. The A64 high/low-word reconstruction preserves these
sign and saturation bounds; the scale guard checks the remaining finite
integer interval explicitly. Scale below two guarantees that a positive
integer maps to a nonzero code. Shared floating Cast outputs, other consumers
of the reduction, nonzero comparison thresholds, protected attributes, or a
comparison preceding the quantized output prevent this joint rewrite.
ResultNames of the quantized output and comparison remain distinct. A retained
CPU i64 reduction can still split NPU partitions. The corrected short path
adds computations compared with a frontend that removes the widening without
a range proof: matching offload and partitions does not imply identical XARs,
latency, or hardware-validated precision.

Scalar `Concat(DQ(...), DQ(...)) → Q` with both constant-only and dynamic
branches distributes the output quantization to each input before integer
concatenation. This preserves the original per-element quantization parameters,
rounding and saturation rather than treating different quantizers as identical.
The bounded rule requires scalar constant output parameters, 8-bit output,
static unencoded floating input shapes and a single concat user. Shared DQ
consumers are preserved; shared floating concat outputs, protected operations,
per-axis/runtime parameters and all-dynamic/all-constant branches are unchanged.
The integer concat retains the original quantized output's ResultNames.

Identical terminal scalar dequantizations can share one computation while
retaining all output aliases and function return positions. This requires
identical operands, result types and semantic attributes in the same block,
with only function-return users. Protected operations, layout-name lineage,
different quantization parameters and nonterminal consumers remain unchanged.
No device assignment is inserted; downstream X3 determines placement using
the shared graph, as it does after equivalent frontend commoning.

After the main canonicalizations, a scalar dequantization followed by a
transpose can reuse an existing transpose of the same integer input. The
permutation must match, both views must be in the same block, and shapes must
be static and unencoded. The rule accepts 8/16-bit storage, f32 output, and
constant scalar quantization parameters with a positive normal f32 scale.
It keeps the same dequantization arithmetic, preserves other DQ users and
the output view's names, and does not create a new integer transpose.
Per-axis or runtime parameters, protected operations and wider storage are
unchanged. This is layout reuse only: no Q/DQ rounding boundary is removed,
and no CPU/NPU placement or `MultiUseConflict` marker is introduced.

General constant-weight DQ/Transpose folding is not enabled: moving weights
alone can change the downstream fusion pattern. Both normalizations live only
in HIP-to-XIR and do not change Direct ONNX-to-X3 compilation or device placement
rules. Small semantic tests do not establish whole-model precision or identical
compiled kernels; those require separate validation.

The XIR export entry normalizes BatchNormalization's `training_mode`
integer attribute representation before invoking the native HIP head. Its
value and width are unchanged and training mode remains unsupported. Other
ONNX attributes retain their original signedness because native patterns also
use `IntegerAttr::getSInt()`. This export-only compatibility step does not
change the normal ONNX-to-HIP pipeline.

For ReduceSum, the export entry represents constant axes using the native
lowering's existing `axes` attribute form instead of its second operand. Axis
values, reduction flags, result types and names are preserved, including
shared axes constants. This avoids the IndexerCounts fold's incompatible
signed-integer accessor without changing ordinary ONNX-to-HIP code. Empty
axes retain their `noop_with_empty_axes` semantics and remain HIP operations
when not supported by HIP-to-XIR. For dynamic axes, an explicit default
`keepdims=1` is omitted and the reduction remains HIP; nondefault `keepdims`
produces a controlled unsupported-export diagnostic.

Before preparing axes, the export entry reuses the existing LogSoftmax
decomposition from the frontend migration (PR #1797), so its generated
ReduceSum receives the same preparation. This requires that frontend
migration; the original HIP-to-XIR PR alone does not provide the decomposition.
The preparation runs only for XIR export, not ordinary GPU compilation.
Structural export and partition tests do not establish whole-model numerical
accuracy or on-board performance.

Original result names are preserved where available; generated names are unique.

## Supported subset

| HIP input | XIR output / restriction |
|---|---|
| Dense `hip.constant` or tensor `arith.constant` | `xir.const` |
| `hip.conv` | Rank-4 floating group-one or multiplier-one depthwise convolution, with optional bias |
| `hip.add`, `hip.mul`, `hip.max`, `hip.min`, `hip.sub` | Validated broadcast elementwise operations; floating scalar-zero max becomes ReLU; finite ordered scalar f32 max/min bounds become Clamp |
| `hip.pool`, `hip.global_pool` | Rank-4 floating average/max pooling; local pooling requires floor mode, unit dilation and no indices output; LP variants remain HIP |
| `hip.resize` | Rank-4 floating nearest/linear spatial resize with unchanged N/C; explicit scales, runtime scales and launch overrides remain HIP |
| `hip.transpose` | Validated permutation |
| `hip.concat` | Validated axis and dimensions |
| Full static `tensor.insert_slice` chains | Concat only for contiguous, non-overlapping, completely initialized slices |
| `hip.quantize_linear`, `hip.dequantize_linear` | Constant positive finite scales and explicit constant zero points; scalar/per-axis parameters |

Convolution adapters explicitly convert NCHW input and OIHW weights to XIR's
NHWC and OHWI/IHWO layouts and restore NCHW output. Ordinary and depthwise
convolution use their respective XIR attribute spellings. Q/DQ rejects blocked
quantization and nondefault precision/saturation settings. Quantization accepts
8/16-bit integer storage, with 32-bit storage additionally accepted for DQ.

Dynamic shapes, memrefs, control flow, general grouped convolutions, and
operations outside this table are not implemented. This is not whole-model
operator coverage.

## Usage

### ONNX input through HIP-EP

With the XIR-enabled runner and matching EP library installed together:

```bash
hip-onnx-runner -m model.onnx --emit-xir model.xir.mlir
```

The destination must not already exist and its parent directory must exist.
No separate ORT optimization script, MLIR dump variables, intermediate HIP
file, or `--no-run` flag is needed. ORT uses the runner's normal session graph
optimization settings (`--graph-opt-level` can override them).

Export uses a dedicated init/MLIR-pass configuration, requests inline
initializers through the existing importer option, and automatically selects
the EP's CPU-device mode before loading it. No GPU device is required by this
path, but the EP shared library and its load-time dependencies must still be
available. CPU fallback is allowed only to finish creating the ORT session:
the export pass does not fuse any nodes into a GPU runtime custom op and the
runner never executes inference.

The compiler runs `buildOnnxToHipPipelineHead`, tensor shape inference, and
`createConvertHipToXIRPass`, then verifies the XIR module. It does not enter the
GPU pipeline tail, externalize constants, build hipDNN graphs, generate LLVM
artifacts, or JIT-load a model. The ONNX-to-HIP conversion rules and normal
pipeline remain unchanged. Inline export may use more host memory than the
normal zero-copy initializer path. In XIR-export sessions only, the ORT bridge
copies INT4/UINT4 initializers into a scoped, thread-local collection with their
original names, shapes and storage types. The export plugin explicitly passes
these owned snapshots to the compiler. The compiler validates unique names,
shapes, signedness, packed byte counts and DQ operand roles, then expands each
nibble to an equal-valued signed/unsigned 8-bit element. Odd lengths and scalar
initializers use the declared type, not byte-size inference. Other consumers
and unsupported external constants are rejected. Serialized MLIR addresses are
never dereferenced; the standalone exporter has no session snapshots by default.
The bridge hook is compiled only with `HIPDNN_EP_ENABLE_XIR=ON` and is active
only for `target=xir-export`; ordinary import and ONNX-to-HIP rules are unchanged.

Export preserves importer `node.outputs` names through the HIP pipeline using
export-local source locations. A name is restored only for a unique,
type-matching result exposed outside its source operation's decomposition.
Duplicate names, ambiguous origins and multi-result origins are not guessed.
During conversion, the origin also records the original operation kind and
result type. A single-use reciprocal/multiply pair originating from one f32
ONNX Div can be restored to `xir.div`. Existing exact quantized rewrites run
before this restoration so constant-denominator cases keep their validated
lowering. Explicit ONNX Reciprocal/Mul operations,
ambiguous origins, changed result types and protected attributes do not qualify.
This preserves original division semantics rather than accepting the double
rounding of the ordinary broadcast-div decomposition. These private metadata
records are removed after conversion; result names and node locations remain.
XIR result names use per-result nested arrays. Named exports retain node
locations in the serialized MLIR and set `xmc.result_names_available`, enabling
X3's name-aware partition handling. This does not itself supply an original
ONNX boundary contract or prove complete coverage; downstream validation must
still reject missing or synthetic boundary names.

Only a single whole-model export is accepted. Unsupported HIP-to-XIR operations
are retained in the exported module. Missing EP callbacks, repeated graph
compilations, and empty outputs still fail; the runner
does not silently export one partition or accept an old output file. Output is
staged beside the destination and published only after session creation and
verification succeed. `--provider-options`, `--no-ep`, and `-L` cannot be combined
with `--emit-xir`. Both runner and EP must be built with the XIR option enabled;
an OFF runner reports the required build option rather than starting a session.
The dedicated `morphizen-level1-pass-xir-export` plugin is registered only in an
ON build; an older or OFF EP cannot silently select the GPU compiler instead.

### Existing HIP IR

```bash
build/bin/hip-to-xir-opt input.hip.mlir --convert-hip-to-xir -o output.xir.mlir
```

For consumers that do not register the HIP dialect, add
`--mlir-print-op-generic` to serialize retained HIP operations in generic MLIR
form. Native `hip-onnx-runner --emit-xir` export uses generic form automatically.
The consumer must allow unregistered dialects to parse such mixed IR.

Use the actual target path emitted by your HIP-EP build if its runtime output
directory differs. Library callers can link `HipToXIR`, include
`hip/Conversion/HipToXIR/Passes.h`, and add
`mlir::hip::createConvertHipToXIRPass()` to their pass manager.

For example, a tensor-level addition:

```mlir
module {
  func.func @add(%ctx: !hip.context, %left: tensor<2x3xf32>,
                 %right: tensor<3xf32>) -> tensor<2x3xf32> {
    %init = tensor.empty() : tensor<2x3xf32>
    %result = hip.add(%ctx) ins(%left, %right : tensor<2x3xf32>, tensor<3xf32>)
      outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
    return %result : tensor<2x3xf32>
  }
}
```

becomes a function with two tensor arguments, an `xir.add`, and the same
tensor return type; neither the HIP context nor the empty destination remains.

## Validation and remaining work

The synthetic conversion contract suite covers accepted conversions and rejection cases,
including broadcast, convolution attributes/layouts, Q/DQ parameters,
insert-slice initialization, unsupported operations, and constant storage.
It also checks mixed HIP/XIR dataflow, preservation of live HIP context and
unsupported variants without error diagnostics, and invalid-IR rejection.
Every successful output is parsed and verified in a fresh tool invocation.
These are structural tests, not numerical correctness or performance tests.

`HipXirExportRequestTests` covers staging, cleanup, missing/failed/repeated
callbacks, and existing destinations without ORT or a GPU.
`HipXirExportPipelineTests` runs generic ONNX MLIR through the native compiler
export entry point and independently verifies the resulting XIR. It does not
replace an ONNX-file/ORT/EP end-to-end test with matching runtime dependencies.
`HipXirExportCliTests` checks argument rejection before EP loading.
`HipXirExportOnnxTests` exercises the real runner, ORT and EP with embedded and
external initializers and checks unsupported-model failure. It requires the
Python `onnx` package and is explicitly skipped when that package is absent.

Before runtime integration: validate against an independent ONNX/CPU reference,
resolve numerical mismatches, add model-independent execution tests, and
establish an external-XIR dependency/toolchain policy. Partitioning, buffer
ownership, device synchronization, and HIP-EP runtime dispatch are separate
follow-ups. No accuracy-pass or performance-equivalence claim is made here.
