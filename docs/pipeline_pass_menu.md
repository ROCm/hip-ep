<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Pipeline Pass Menu

A version-pinned reference of the pass and pipeline **names** that resolve in
the compiler's pass registry, the **order** the built-in pipeline runs them in,
and the **anchor op** each one expects. Use it when composing a custom pipeline
through the `HIPDNN_EP_PIPELINE` override or when deciding which
[plugin pipeline slot](design/plugin-interface.md) to target.

> **Stability / version pin.** The names below are the stable textual
> identifiers (`getArgument()` / pipeline registration names) as of the commit
> that ships this document. They are part of the compiler's public surface: a
> rename is a breaking change. Pin your override / plugin against a tagged
> release and re-check this table when you upgrade. The single source of truth
> for *which* names are registered is
> `include/hip/InitAllPasses.h::registerAllPasses()`; the order is
> `lib/Dialect/Hip/Transforms/Pipelines.cpp`, and for the rocMLIR passes
> `lib/RocMlir/Transforms/Pipelines.cpp`.

---

## The override in one paragraph

Set `HIPDNN_EP_PIPELINE` to replace the built-in ONNX→HIP→LLVM pass order. The
value is parsed by MLIR's textual pass-pipeline parser, so it must name passes
that are registered in the compiler's registry (the tables below). Two forms
are accepted:

```bash
# Bare inner list (composed at module scope):
export HIPDNN_EP_PIPELINE="simplify-onnx, hip-add-context-arg, ..."

# Explicit module wrapper (identical effect; the leading `builtin.module(...)`
# is stripped before parsing):
export HIPDNN_EP_PIPELINE="builtin.module(simplify-onnx, func.func(canonicalize), ...)"
```

When `HIPDNN_EP_PIPELINE` is **unset**, the built-in pipeline runs unchanged.
When it is set, **you** own the load-bearing ordering invariants and the
required terminal stages. After the pipeline runs, the driver hard-fails if the
module lacks an `inference_compute` entry point:

```
HIPDNN_EP_PIPELINE: the custom pipeline did not produce an 'inference_compute'
entry point (did it omit generate-interface?)
```

A pass anchored on `func.func` must be nested under `func.func(...)` in the
textual form (e.g. `func.func(hip-pool-allocs)`); a pass anchored on
`builtin.module` is named at the top level. The **Anchor** column below tells
you which.

See [`docs/design/plugin-interface.md`](design/plugin-interface.md) §"Pipeline
composition" for the design and rationale.

---

## Recommended composition model

Reconstructing the whole pipeline by hand is brittle and, today, impossible by
text alone (a few load-bearing passes are not individually name-registerable —
see [below](#passes-that-are-not-individually-nameable)). Prefer, in order:

1. **Compose the registered _pipeline_ names.** `onnx-to-hip-pipeline` and
   `hip-to-llvm-pipeline` (or the combined `hipdnn-pipeline`) bake in the full,
   correct stage order **including** the passes you cannot name individually
   (`generate-interface`, the `expand-strided-metadata` / `lower-affine`
   utility passes, etc.). This is the only override form guaranteed to clear
   the `inference_compute` guardrail:

   ```bash
   export HIPDNN_EP_PIPELINE="onnx-to-hip-pipeline, hip-to-llvm-pipeline"
   ```

2. **Insert vendor passes at a [plugin slot](#plugin-pipeline-slots)** instead
   of via the env override. The slots sit at semantically meaningful points and
   keep the surrounding default order intact — the robust path for a shipping
   plugin.

3. **Use the textual override for boundary reordering / single-pass insertion**
   — e.g. running an extra canonicalize, or prepending a vendor pass before the
   pipeline names. Reserve full hand-composition for experiments.

---

## Composable pipeline names

| Name | Options | What it builds |
|---|---|---|
| `onnx-to-hip-pipeline` | `externalize-output-dir`, `externalize-min-num-elements`, `skip-constant-data` | ONNX dialect → fully bufferized, pooled HIP memref IR with resolved extern constants. |
| `hip-input-pipeline` | as `onnx-to-hip-pipeline` | HIP tensor IR with its context argument → bufferized, pooled HIP memref IR (see [HIP-dialect input](#hip-dialect-input)). |
| `ggml-to-hip-pipeline` | as `onnx-to-hip-pipeline` | `ggml` dialect → bufferized, pooled HIP memref IR (`hip-add-context-arg`, `convert-ggml-to-hip`, then the tail `onnx-to-hip-pipeline` runs after `convert-onnx-to-hip`). Built with `HIPDNN_EP_BUILD_GGML`; the compiler selects it for a module with `ggml.schema` ([ggml-backend.md](design/ggml-backend.md)). |
| `hip-to-llvm-pipeline` | `constants-file` | HIP memref IR → LLVM dialect + the C-ABI interface (`inference_init/compute/cleanup`, metadata). |
| `hipdnn-pipeline` | `constants-file`, `constants-dir`, `externalize-min-num-elements` | The full ONNX→HIP→LLVM→interface flow (chains the two above). |
| `rocmlir-pipeline` | — | Prepare HIP tensor IR for rocMLIR kernel offload: split `hip.conv_transpose` into plain convolutions, outline the rocMLIR-eligible ops into `rock.kernel` funcs, then lower those bodies to TOSA. Not part of the default compile — `hip-rocmlir-compiler` runs it. |

Options use MLIR's pipeline-option syntax:
`onnx-to-hip-pipeline{skip-constant-data=true}`.

`hip-rocmlir-compiler` defaults to quick autotune: it enumerates the rocMLIR
quick space, compiles every applicable candidate, benchmarks them on the
current HIP device, and embeds the fastest binary. A gemm with one output row,
such as a fully connected layer at batch 1, also benchmarks three one-row,
long-K GEMV tiles, which the rocMLIR spaces lack without matrix instructions.
The ONNX Runtime provider
does the same whenever `HIPDNN_EP_ROCMLIR` is on. Both honor
`HIP_ROCMLIR_SKIP_BENCHMARKING`: unset or `0` benchmarks. A present empty
value skips, and so does any other value, keeping rocMLIR's default perfConfig.
Unset `HIPDNN_EP_ROCMLIR_AUTOTUNE`
selects quick. `quick`, `full`, and `exhaustive` are the only accepted
values; anything else warns and stays on quick. Every search config in the
model is compiled in one pool (default: one job per hardware thread;
`HIP_ROCMLIR_COMPILE_JOBS` overrides the width). GPU benchmarking stays serial,
and it starts only after that pool finishes, so candidate timings do not
overlap and a slow config does not stall the next kernel's compiles. Within
one compile, the first kernel for a rocMLIR problem key (`getTuningProblemStr`,
plus the selected space) is searched; later kernels with that key compile only
the winning perfConfig, together in a second pool, and are not benchmarked
again. The compiled binary is not reused, because each outlined kernel has its
own symbol. `--autotune[=quick|full|exhaustive]`
overrides the search space. Each problem is looked up in this order: the shipped
problem-cache LUT, the winner already found in this compile, the external
problem-cache JSON, then the search. A given tuning type skips the shipped LUT
and the JSON: every problem is searched, and its winner replaces that problem's
row in the JSON. A table answers only for an identical problem string; any
other problem is searched.
Nearest-config lookup, which lets a miss borrow the tile of the nearest
measured problem of the same kernel kind, is off by default. It is turned on by
`--enable-nearest-config` for one `hip-rocmlir-compiler` run, or by
`HIPDNN_EP_ROCMLIR_NEAREST_CONFIG=1`, which both binaries read, for a whole
shell. It applies to the shipped LUT and to an external file alike, and changes
nothing when neither is in use. The external problem-cache JSON is on by
default. It is one generated file per GPU arch,
`rocmlir_problem_cache_<arch>.json`, in `HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_DIR`
or, when that is unset, in `hipep/` under the user cache directory. The switch
only turns it on or off and never names the file. `0`, `false`, `off` or `no`
turn it off; unset, a bare `--enable-problem-cache-rw`, `1`, `true`, `on` or
`yes` leave it on; any other value, an empty one included, leaves it on and
warns. `hip-rocmlir-compiler` takes the value as
`--enable-problem-cache-rw=<value>` (a bare flag never consumes the next
argument) or from `HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW`, and the flag overrides
the variable. The file is read after the shipped LUT and the in-session winner,
before the search. It also writes back: after a successful compile the winners
the search picked are merged into it, so a later compile reads them. Only winners of a search are written. A tile taken from the
file, even a nearest neighbour's, is not a measurement and is not stored as
one. Points already in the file are kept in their order, including ones this
build cannot use, and so are fallbacks and the configs they name; new problems
are appended. With no new winners the file is not rewritten. A missing or empty
file is created. A file that is not a LUT, is for another `gpu_arch`, has a
malformed `configs`, `points` or `fallbacks` section, has a value the table
format cannot hold (`rocm_version` beyond 32 bits, `m`, `n` or `k` outside 0 to
2^32-1, more than 65536 configs), is read-only, is not a regular file, sits in
a directory the rewrite cannot write to (or create), or is a `.fb` is
reported before the compile starts and then neither read nor updated, with the
file untouched; the compile goes on. A write that fails after the compile is a
warning, and the output is still written. The file is replaced
atomically and flushed to disk before the rename. It is written owner-only
(mode 0600, or on Windows an access list that names only you), so no one else
can read it halfway. On POSIX a new file stays owner-only and a replaced one
gets its old group back and, only if that worked, its old mode (otherwise it
stays owner-only, as it does when the old file or its directory has a POSIX
ACL, whose mask the mode bits would otherwise misstate), but not its owner,
which becomes the user who ran the compile; on Windows the file stays private
to you, and anyone else who needs it must be granted access afterwards. A
symbolic link, in the file name or in any directory of the path, is followed to
its target, which is created if the link is dangling. A dangling link is
followed only by the rule the kernel uses in a shared directory like `/tmp`:
its owner must be you or the directory's owner. On Windows the directory that
must accept the new file (the nearest one that exists) is checked against its
access list before the compile. The rename replaces the file, so ACLs, extended
attributes and hard links of the old one are not carried over. `schema_version`
is always written out. Compiles in one process take turns, but two processes
writing it at once can lose one set of winners. The provider does the same
through `HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW` (same switch values, same
generated file, same lookup order and messages). A
repeated problem in the same compile reuses the in-session winner, then a miss
searches the selected space. A provider artifact records `+autotune=<space>`
only. The first compile creates the file. The file has one
point per unique problem and one config per distinct perfConfig, and
`problem_cache_to_fb.py` compiles it to a `.fb` to ship it as a LUT. The cache
needs autotune; with it off, or with `HIP_ROCMLIR_SKIP_BENCHMARKING`, nothing
is read or written and a message says so. The
provider's hip and TOSA dumps, `HIPDNN_EP_ROCMLIR_DUMP_IR=hip|tosa`, are
described in [rocmlir-fusion.md](design/rocmlir-fusion.md). Set
`HIP_ROCMLIR_SKIP_BENCHMARKING=1` (any present value other than `0`, including
empty) to skip the GPU search and affix the first enumerated perfConfig.
Neither the shipped LUT nor an external problem cache is consulted in that
mode. When benchmarking is enabled, a provided tuning type skips the shipped
LUT and the external problem-cache JSON, so every problem is searched and its
winner replaces that problem's row in the JSON. The log names the space (`quick`, `full`, or `exhaustive`) and the
number of configs in each pool. At the end it prints three wall times:
perfConfig compile (pool wait, summed across the two pools), serial GPU
benchmark, and HIP-to-LLVM lowering plus bitcode emit. Per-config timing and
the selected perfConfig string are printed only with `--verbose`.

> These pipeline names reproduce the same flow the EP / `hip-compiler`
> front-end runs, so composing them is the way to match the default compile
> exactly. Graph outputs are always allocated in-graph via `hip.alloc_output`
> (the output-allocator ABI); there is no mode toggle.

---

## Individually nameable passes

### HIP transform & conversion passes

| Name | Anchor | One-liner |
|---|---|---|
| `simplify-onnx` | module | Pre-lowering ONNX cleanups (`CastLike`→`Cast`, drop dead type-donor args, f64→f32 demotion inside functions with no f64 boundary; opt out with `demote-f64=false`). |
| `hip-add-context-arg` | module | Inject the `!hip.context` argument into functions. |
| `onnx-loop-outline` | module | Outline `onnx.Loop` bodies into separate `func.func` ops. |
| `onnx-scan-outline` | module | Outline supported forward, axis-0 `onnx.Scan` bodies and materialize their state and stacked outputs. |
| `onnx-if-outline` | module | Outline `onnx.If` branches before ONNX-to-HIP conversion. |
| `hip-infer-loop-body-shapes` | module | Rank-establish unranked tensors inside outlined loop bodies. |
| `convert-onnx-to-hip` | module | Pattern-match ONNX ops by name → HIP dialect; lower both constant sweeps to policy-neutral `hip.constant`; legalize GatherBlockQuantized (INT4 packing, unsigned, quantize_axis). Pre-lowering folds run first on ONNX IR, among them the `onnx.Attention` mask fold (sliding window and key-padding bias, `AttentionWindowFold.cpp`) and the sigmoid + correction-bias QMoE routing fold (`QMoEConversion.cpp`). |
| `ggml-symbolize-shapes` | module | `ggml` dialect: derive each extent as an expression of the declared symbols (or, with `ggml.infer_symbols`, learn which are one size). Built with `HIPDNN_EP_BUILD_GGML`. |
| `convert-ggml-to-hip` | module | `ggml` dialect → HIP dialect (K-quant projections, Q8_1 activations, token-major GQA). Built with `HIPDNN_EP_BUILD_GGML`. |
| `convert-torch-to-hip` | module | `torch` backend-contract IR → tensor-mode HIP IR; any `torch.` op left over is a legalization error. Built with `HIPDNN_EP_BUILD_PYTORCH`. |
| `hip-recognize-nearest-upsample` | func.func | Replace a nearest upsample written as a chain of static reshapes, `hip.expand` broadcasts (ONNX Tile / Expand) and `hip.transpose`s, each the only reader of the one before, by one `hip.resize` (nearest, asymmetric, floor). The chain is followed element by element at compile time and rewritten when result element (n, c, i, j) copies input element (n, c, i / fi, j / fj) for integer factors; tensors above 2^24 elements are left alone. |
| `hip-fold-batchnorm` | func.func | Fold an inference `hip.batch_norm` with constant parameters into the filter and bias of the `hip.conv` producing it, directly or through a `hip.add` of two convs (the shift goes into one bias). Every intermediate result must have the batch norm as its only consumer. Reads inline and file-backed constants only; a batch norm over memory-address-backed weights is left in place. |
| `hip-hoist-pointwise-over-upsample` | func.func | Rebuild a pointwise op on the inputs of the nearest upsamples that feed it and upsample its result once: `OP(Resize(a), Resize(b))` becomes `Resize(OP(a, b))`, and `OP(Resize(a), scalar)` becomes `Resize(OP(a, scalar))`. Every tensor operand must be a single element or the result of the same upsample (same op, attributes and other operands) of an input of one type, read by this op only. The upsample is any `ElementMoveOpInterface` op that moves elements and returns more elements than it reads, today a nearest-mode `hip.resize` to a larger tensor; linear resizes are not taken. With `over-broadcasts` (default true; false in the shared head, true in the run the default flow adds behind it) a `hip.expand` broadcast counts as an upsample (so `OP(Expand(x), scalar)` becomes `Expand(OP(x, scalar))`, and a static Tile is covered as a reshape / broadcast / reshape chain). A chain of element-move ops, each the only reader of the one before, is taken as one: two operands through the same chain leave one chain even when it keeps the element count, so `Add(DepthToSpace(a), DepthToSpace(b))` becomes `DepthToSpace(Add(a, b))`. Static shapes; an integer divide or modulo stays. Runs right after `hip-fold-batchnorm` in the shared head, before the fusion passes of either flow. |
| `hip-fold-pointwise-conv-pair` | func.func | Merge two `hip.conv`s with nothing between them, one of them 1x1 with stride 1 and no padding, into one convolution with the geometry of the other: the 1x1 filter multiplies into the other filter at compile time and its bias is carried through. Ungrouped, undilated 2-D convolutions with readable constant filters; the first result read only by the second; a padded KxK after a 1x1 with a nonzero bias stays; merged only when the merged convolution does no more multiply-adds. Runs right after `hip-fold-batchnorm` in the shared head. |
| `hip-fold-slice-stack-transpose` | func.func | Rewrite a `tensor.insert_slice` stack of unit-expanded chunks of one source (chunks tile one axis in order, single use, not a destination) as `expand_shape` of the source followed by a `hip.transpose`; a `hip.transpose` consumer then composes with it. Other stacks are left unchanged. |
| `hip-fold-layer-norm` | func.func | Fold a LayerNorm written as primitive HIP ops over the last axis (ReduceMean, Sub, a square, ReduceMean, an epsilon Add, a square root or its reciprocal, and an optional per-channel Mul and Add) into one `hip.layer_norm`, which accumulates in fp32, and a same-shape residual `hip.add` in front of a `hip.layer_norm` into `hip.skip_layer_norm`. A chain over one axis in front of the last (LayerNorm2d over the channels of NCHW, scale and bias as `[C, 1, 1]`) becomes `hip.transpose`, `hip.layer_norm`, `hip.transpose`. Without the mean subtraction an f32 ReduceMean chain of width 33 to 8191 whose shape is not fully static becomes `hip.rms_norm {round_steps}`, which keeps the bits of the separate ops, and no residual or gate folds into it; an f16 chain, a fully static one and an L2 norm (ReduceSum) stay separate. A same-shape `hip.add` feeding any other `hip.rms_norm` becomes `hip.skip_rms_norm {round_sum}`, which keeps the bits of the two ops; `rms_norm(x) * swish(z)` with a plain f32 SiLU becomes `hip.gated_rms_norm {silu}`; and the exact f16↔f32 casts around these norms fold into them, except a cast whose fold would leave a norm without `round_steps` all-f16. A residual whose dynamic extents are not proven equal stays separate. f16 and f32 with a static normalized dimension and a scalar constant epsilon; an intermediate with other users stays for them. Runs right after `hip-fold-batchnorm` in the shared head, so any frontend that emits these ops gets it, and on the rocMLIR path it runs before the fusion outlines the chain. |
| `hip-fold-space-to-depth-into-conv` | func.func | Fold a space-to-depth of block r (strided slices and a concatenation, as in a YOLOv5 Focus layer, or reshape / transpose / reshape) in front of an ungrouped, undilated 2-D `hip.conv` into a convolution of the original tensor with kernel r*k, stride r*s and pads r*p and a rearranged constant filter, when every phase of every channel is read and the moves have no other reader. Proven by applying the moves to element numbers at compile time; static shapes, at most 2^24 elements, readable filter. Runs at the end of the shared head. |
| `hip-fold-extract-slices` | func.func | Read a static, unit-stride `tensor.extract_slice` of a `tensor.insert_slice` chain from the value it reads: the inserted value when the slice lies inside what one `insert_slice` wrote, the tensor written into when that `insert_slice` did not touch it. The slice is replaced by that value, or by a slice of it, and the producers this leaves without a reader are erased. The usual source is an ONNX `Slice` or `Split` that reads back an operand of a `Concat`; the upstream folder resolves only a read of the last operand. A slice that reads from more than one inserted value stays. Runs right after `hip-fold-layer-norm` in the shared head, before the fusion passes of either flow. |
| `hip-fold-slice-into-conv` | func.func | A static `tensor.extract_slice` that is the only reader of an ungrouped, undilated 2-D `hip.conv` becomes a convolution of only the sliced outputs: an output-channel slice slices the filter and bias at compile time (readable constants), a batch slice slices the input, and a spatial crop convolves the matching input crop with the step folded into the stride and recomputed pads (taken only when it keeps at most half of the output positions). Runs right after `hip-fold-batchnorm` in the shared head with `fold-steps=false`, where a slice that steps over positions stays a slice (the default flow's library convolutions are not faster at every larger stride); the rocMLIR flow runs it again right after the head with the step folded into the stride. |
| `hip-fold-norm-epilogue` | func.func | Fold `hip.add(norm, r)`, in either operand order, over a single-use `hip.group_norm` or `hip.instance_norm` into one `hip.group_norm` with residual `r`, and a `hip.max(norm, +0)` or a `hip.leaky_relu` over such a norm into its activation. `hip.max(+0, norm)`, which returns a NaN or -0 norm, and an f64 `hip.leaky_relu` whose slope is not an f32 value stay. `r` must have the norm's type and every dynamic axis must trace to the norm's extent, through destination sizes and constant offsets; an add that broadcasts or is not proven stays. `hip.instance_norm` needs a static C of at least 1. `convert-onnx-to-hip` folds a LeakyRelu and the static-type residuals; this pass adds the dynamic ones and every Relu. Runs after `hip-fold-layer-norm` in the shared head with `relu=false`, before the rocMLIR fusion outlines the add, and again first in the tail with `relu` (default true): as a HIP kernel `hip.max(norm, +0)` gives +0 for a NaN norm, which is the norm's ReLU, but a `hip.max` that the rocMLIR fusion outlines returns the NaN, so the Relu folds only after that fusion. A `hip.leaky_relu` folds in both runs and keeps the f32 slope of its HIP kernel; inside a rocMLIR kernel the slope is rounded to the element type, which in fp16 and bf16 can change the last place. |
| `hip-fuse-reduce-of-product` | func.func | A `hip.mul` read only by a `hip.reduce_sum` or `hip.reduce_mean` becomes one `hip.reduce_product`, whose kernel reads the two operands and writes the reduced tensor without the product tensor in between. Static shapes, f16 / f32, constant adjacent axes, and operands that have the product's extents or are broadcast along all of the reduced axes. |
| `hip-externalize-constants` | module | Validate explicit serialization order, append unordered carriers deterministically, plan/serialize, then replace `hip.constant` using the existing inline/full/streaming/hybrid metadata contract. Direct threshold default: 0. |
| `hip-unpack-attention-inputs` | func.func | Rewrite a `hip.multi_head_attention` with K and V packed in the key (`[B, S, N, 2, H]`) or Q, K and V packed in the query (`[B, S, N, 3, H]`) to separate `[B, S, N*H]` operands: one `hip.transpose` that moves the pack axis to the front, then a contiguous `tensor.extract_slice` per part. N and H static, B and S may be dynamic. Must run after the rocMLIR fusion, whose attention kernels read a packed operand themselves. |
| `hip-fold-constant-extracts` | func.func | Resolve constant-index `tensor.extract` of vectors assembled with `tensor.insert_slice` (ONNX shape vectors) to the `from_elements` operand or integer constant element they read. |
| `hip-infer-shapes` | module | Refine `?` dims on HIP DPS result types via `ReifyRankedShapedTypeOpInterface`. |
| `hip-qmoe-next-router` | func.func | For each pair of consecutive softmax `hip.qmoe` ops in one block that can be offloaded together (same expert operand types, no zero points), clone the second one's router (a `hip.matmul_nbits` of its input, optionally collapsed) onto the first one's input and pass the logits as its `next_router_probs`, which the runtime expert cache uses to prefetch the second one's experts. The clone carries `hip.qmoe_guess`: it stays out of MatMulNBits groups and the runtime skips it when the expert cache would not use the guess. Runs with `skip-constant-data`, `qmoe-expert-offload` and `qmoe-expert-prefetch`, before `hip-fusion-transform`. |
| `hip-resolve-if-result-dims` | module | Replace each `hip.if_result_dim` placeholder left by `onnx-if-outline` with host size arithmetic on the `hip.if` captures, selected between the then and else branches. Must precede `hip-externalize-constants`, which moves the shape constants it reads out of the IR. Reads memory-address shape carriers only when the in-process EP compile enables it; the textual pass rejects them. |
| `hip-fusion-transform` | module | HIP-to-HIP rewriting at unrestricted arity (one op → many, many → one, or subgraph → subgraph). The patterns live in `lib/Dialect/Hip/Transforms/fusion_pattern/` — PDLL files compiled into the library, plus native C++ for rewrites whose shape depends on the matched op's rank — and share one `RewritePatternSet`. Includes the GELU fusion: primitive `hip.mul`/`add`/`tanh`/`erf`/`div`/`pow` chains to one `hip.gelu` when the coefficients are statically known scalar or one-element floating-point constants, with supported casts and `hip.reciprocal`/`hip.sqrt` of a constant evaluated; the 0.5 factor may multiply x, x * (1 + activation), or the activation factor. Includes the GEGLU fusion: `hip.mul` of the two complementary last-axis halves of one tensor, one of them through an exact (`approximate = "none"`) `hip.gelu`, becomes one `hip.geglu`. Includes the primitive attention fusion: two `hip.matmul` around a last-axis `hip.miopen.softmax`, over `hip.transpose` views of `[B, S, N, H]` tensors with scalar `hip.mul`/`hip.div` factors on Q, K or the scores, become one `hip.multi_head_attention` on `[B, S, N*H]` views when the shapes are static fp16 with `Sq > 1` and a head dim that is a multiple of 8 up to 160, the range of the BSND flash kernel, the factors multiply to a positive scale, V is unscaled, and nothing else reads the scores or the probabilities; the rocMLIR flow does not get it, because it outlines its kernels before the tail runs this pass. Includes the batch normalization fusion: collapses the `hip.sub`/`mul`/`mul`/`add` chain that a decomposed batch norm leaves, with its `reciprocal`/`sqrt`/`add` (or `div`/`pow`) of the variance, to one `hip.batch_norm` when epsilon is a statically known scalar. The scale and the bias are optional; a missing one becomes a constant of ones or zeros. Also removes two inverse `hip.transpose` ops around a per-element op (`fusion_pattern/transpose_removal/`). Merges a constant-mode `hip.pad` into the constant-mode `hip.pad` that reads it when both have the same fill value and compile-time amounts, none negative (`fusion_pattern/pad_pad_fusion.cpp`). A `hip.quantize_linear` reads the input of a Relu (`hip.max` with a constant zero) in front of it when its zero point is the lowest code of its 8- or 16-bit storage type and its scale is a positive constant, since it clamps negative inputs to that code itself; a dequantize, Relu, quantize with one set of parameters then goes away with the existing Q/DQ round-trip removal (`fusion_pattern/QdqRoundTrip.pdll`). A `hip.mul` or `hip.div` of a `hip.dequantize_linear` result by one positive constant (or a `hip.mul` by the `hip.reciprocal` of one, the form of a Div by a constant) becomes the scale of the dequantize, and a `hip.add` or `hip.sub` of a constant that is a whole number of quantization steps becomes its zero point when that is still a code of the storage type; the dequantize must have no other reader. Includes the MatMulNBits grouping: 2-4 int4 `hip.matmul_nbits` ops that share an fp16 activation become one `hip.matmul_nbits_group`, and SiLU(gate) * up over two of them becomes its silu_mul epilogue. When the activation comes from `hip.skip_rms_norm`, `hip.hyper_connection_pre_mix` (including the fused gate GEMM) or `hip.hyper_connection_post_mix_norm`, that producer also writes the int8 copy the group reads (see [custom_kernel_design.md](design/custom_kernel_design.md) section 10). When grouping declines and the static matmul row count M is greater than one, splits eligible sliced projections into standalone MatMulNBits operations using `row_offset` (`matmul_nbits_group.cpp`). Also folds a frame-masked softmax into `hip.scaled_masked_softmax`, and then the vision encoder's transpose → matmul → `hip.scaled_masked_softmax` → matmul → transpose chain into one `hip.multi_head_attention` carrying the frame ids as its id mask (`vision_attention_fusion.cpp`). Folds the `hip.matmul_nbits` producing the sigmoid feature gate of a flattened `hip.hyper_connection_pre_mix` into one `hip.matmul_nbits_hc_pre_mix` (`hc_pre_mix_gemm_fusion.cpp`). Linear attention: the f16↔f32 casts around an fp32 recurrence fold into `hip.linear_attention`, and a gated delta rule's prologue `A * softplus(a + dt_bias)` / `sigmoid(beta)` folds into its `decay_bias`/`decay_scale`/`beta_sigmoid` operands. |
| `hip-split-duplicate-dps-inits` | func.func | De-alias DPS init operands that CSE merged onto one `tensor.empty`, so an op that reads back its own outputs (e.g. `hip.gqa` present K/V) does not share a buffer (pre-bufferize). |
| `hip-recognize-permutation` | func.func | Replace a group of static `tensor.extract_slice`, `tensor.insert_slice`, reshapes, `hip.transpose` and `hip.concat` ops that read one tensor and end in one op, each op read only by the group, by reshapes around at most one `hip.transpose` when the group only permutes the tensor: the group is followed element by element at compile time and its result must be the tensor reshaped with its axes permuted. A split into equal pieces stacked on a new axis and transposed (an exported layout change) becomes one transpose, and so does a Transpose, Reshape, Transpose whose reshape merges axes in another order (each result axis is split into fixed-stride factors first). Applied when the group copies at least twice, or once and the result is a plain reshape; tensors up to 2^24 elements (a Transpose, Reshape, Transpose whose reshape splits or merges whole axes is composed by the `hip.transpose` canonicalization as well, without that bound and wherever canonicalization runs). Runs at the end of the shared head, after the `AfterConvertOnnxToHip` slot. |
| `hip-resolve-tensor-dims` | func.func | Fold `tensor.dim` of reshape chains into root-dim arithmetic (pre-bufferize). |
| `hip-loop-body-to-out-params` | module | Promote outlined loop bodies to the out-param ABI. |
| `hip-use-output-allocator` | func.func | Rewrite returned `memref.alloc` → `hip.alloc_output` (graph outputs become EP/runtime-owned, not pooled or deallocated). |
| `hip-fix-loop-accumulator-offset` | func.func | Rewrite frozen Concat-accumulator offsets in loop bodies to iter-driven offsets. |
| `hip-forward-concat-slots` | func.func | Retarget the writer and every reader of a private buffer at an identity view of its packed concat slot, and drop that input's `memref.copy`. A chained concat buffer becomes a prefix view of the outer buffer, and a dense block's concats share one buffer. A slot off a 16-byte boundary keeps its copy. Runs after `hip-materialize-host-scalars`. |
| `hip-optimize-memrefs` | func.func | HIP-specific buffer reuse / subview folding. |
| `hip-promote-strided-operands` | func.func | Materialize identity-layout temporaries for non-identity-layout DPS-input memrefs; a floating-point input that may be dense at runtime is copied only when it is not, and read in place otherwise. `hip.reverse` reads strided inputs directly and is skipped. `hip.concat` reads contiguous views in place, and becomes per-input slot copies when its strided inputs would otherwise need as many copies. |
| `hip-winograd-guard-inputs` | func.func | Copy the input of a `hip.winograd_conv` with `input_guard_bytes > 0` into a fresh alloc unless it is already backed by an entry-block `memref.alloc`, so the kernel's guard-byte reads land in a runtime pool. Runs after `hip-promote-strided-operands` and before the pool-allocs preconditions; see [winograd-conv.md](design/winograd-conv.md#guard-bytes). |
| `hip-materialize-host-scalars` | module | Redirect tiny host-fed scalar allocs to runtime-owned host-mapped scratch (away from the GPU pool). Every function shares the one scratch buffer, so its slots are laid out across the module. |
| `hip-resolve-memref-dims` | func.func | Fold post-bufferization `memref.dim` through view/reshape chains before pool planning. |
| `hip-hoist-alloc-size-arith` | func.func | Hoist pure size producers before the earliest allocation their dependencies permit (PoolAllocs precondition). |
| `hip-pool-allocs` | func.func | Pack allocations into one or more grow-on-demand GPU pools; record the pool summary on each function. |
| `hip-resolve-pool-domain-conflicts` | module | Reassign conflicting pool IDs across calls. Enabled by default; `resolve-pool-domain-conflicts=false` disables it for comparisons. |
| `hip-verify-pool-domains` | module | Check pool IDs against live caller domains without rewriting the module. |
| `hip-declare-pool-bounds` | func.func | Emit `hip.declare_pool` at the entry of `@main_graph` for each pool whose size has an upper bound there, so the runtime can leave room for pools acquired later. |
| `hip-collect-pool-metadata` | module | Copy `@main_graph`'s pool summary onto the module for `generate-interface`; remove the per-function copies. |
| `hip-lower-allocs` | func.func | Replace `memref.alloc`/`dealloc` with `hip.alloc`/`hip.free`. |
| `hip-relax-multi-dyn-expand-shape` | func.func | Rewrite multi-dynamic-per-group `memref.expand_shape` → `reinterpret_cast`, and fold constant `output_shape` operands of dynamic dims into a refined result type (with `memref.cast`s), before strided-metadata expansion. |
| `hip-resolve-extern-constants` | module | Resolve extern constants → `memref.view` into the constants-blob argument. |
| `assign-op-state-slots` | module | Assign one op-state slot per stateful op instance (op-state-slots design). No-op without stateful ops. |
| `generate-op-state-init` | module | Emit `@hipdnn_ep_op_states_init_fn` from each stateful op's `generateOpStateInit`. No-op without stateful ops. |
| `convert-hip-to-llvm` | module | Lower HIP ops to runtime C-API calls / LLVM dialect. |

### rocMLIR offload passes

Anchored on `func.func`, so the textual form needs `func.func(...)`. These run
against HIP **tensor** IR (before bufferization) and are reached through
`rocmlir-pipeline`. `hip-decompose-conv-transpose` also runs in the default
ONNX-to-HIP tail; the others do not. The fusion design is in
[docs/design/rocmlir-fusion.md](design/rocmlir-fusion.md).

| Name | Anchor | One-liner |
|---|---|---|
| `hip-decompose-conv-transpose` | func.func | Rewrite `hip.conv_transpose` into stride-1 `hip.conv`s, one per stride residue (MIOpen backward-data v4r1). Residues with equal tap counts, or unequal ones whose zero-padded filters cost at most twice the real taps, stack on the output-channel axis into one convolution with the constant bias tiled into it (a single-use `hip.add` of a per-channel constant after the op folds into that bias too); its result is interleaved by an expand, a transpose (DepthToSpace) and a collapse, then cropped. Other residues are one convolution each, with the bias, reassembled with `tensor.insert_slice`. Reads the filter from an inline or file-backed `hip.constant`. Rank-3 inputs expand to a unit-height rank-4 conv so dynamic batch and width stay legal. A rank-4 grouped transposed convolution becomes grouped residue convolutions with the same `group` (depthwise for a depthwise one), the stacked filter keeping each group's residues together. Leaves unsupported cases (rank-3 grouped, dilated, rank-4 dynamic, non-constant, memory-address-backed or non-f16/bf16/f32 weights, stride > kernel, > 64 residues) for the MIOpen path. Also runs in the ONNX-to-HIP tail, before shape inference. A transposed convolution that only copies (rank 4, one group per channel, `stride == kernel`, no padding, output padding, dilation or bias, every tap of a readable filter 1) becomes a nearest `hip.resize` instead. |
| `hip-rocmlir-merge-sibling-anchors` | func.func | Merge `hip.matmul` / `hip.gemm` / `hip.matmul_nbits` / `hip.conv` ops that apply constant weights to one activation into one op over the weights concatenated along N (a conv's output channels), with a `tensor.extract_slice` per result. By default (`require-kernel-readers`) a sibling joins only when its one reader is an anchor, through fusable views and pointwise ops with one reader each. The rocMLIR fusion runs it first. With `shared-readers` (the channels-last layout) a conv also joins when several anchors read it or a channel concat copies it. A copy of the generic `hip-merge-sibling-matmuls` (`lib/Dialect/Hip/Transforms`), with rules of its own; the shared ONNX-to-HIP tail runs the generic pass. |
| `hip-merge-sibling-matmuls` | func.func | Merge `hip.matmul` / `hip.gemm` / `hip.matmul_nbits` / `hip.conv` ops that apply constant weights to one activation into one op over the weights concatenated along N (a conv's output channels), with a `tensor.extract_slice` per result. By default (`require-kernel-readers`) a sibling joins only when its one reader is an anchor, through fusable views and pointwise ops with one reader each. The rocMLIR fusion runs its own copy, `hip-rocmlir-merge-sibling-anchors`. The shared tail runs this pass, with `require-kernel-readers=false` and `decode-gemv-only`, right after `hip-fusion-transform` (and before constant externalization): single-row or dynamic-M fp16 `hip.matmul` siblings with exclusive constant weights and GEMV-eligible shapes (`!transB`, `K <= 8192`, `N % 8 == 0`, merged `N <= 512`, up to which the runtime also runs 2-4 rows as one GEMV per row) merge into one wide GEMV, while static multi-row models, shared weights, and gemm/matmul_nbits/conv siblings stay separate. |
| `hip-merge-conv-add` | func.func | Only with the channels-last layout: rewrite a `hip.add` of two `hip.conv` results (each read by the add alone, constant filters, equal kernel shape, pads and dilations; equal strides, or 1x1 convs read through a step view) into one conv over the channel concat of their inputs. Structural: every site whose inputs their producers can write into the concat in place, or that are read through a step view, is rewritten. Runs before `hip-merge-sibling-matmuls`; the inverse of `hip-split-conv-over-concat`, which leaves the conv alone (derived mark). See [rocmlir-channels-last.md](design/rocmlir-channels-last.md) |
| `hip-split-conv-over-concat` | func.func | Only with the channels-last layout: rewrite an fp16 `hip.conv` that alone reads the channel concat of two tensors into one conv per tensor, each with its slice of the constant filter, and a `hip.add` (which the fusion takes into the second conv's kernel as a residual); the concat is never stored. Structural: applies to a concat of the model whose pieces' channels fill whole vector loads, so that each conv reads its producer in that producer's layout (an upsampled piece as a view). The result is rounded once more than the single conv's. |
| `hip-winograd-conv` | func.func | Rewrite an eligible fp16 3x3 stride-1 pad-1 group-1 `hip.conv` with a constant filter, and the LeakyRelu or ReLU that alone consumes it, into `hip.winograd_conv` when the shape rule admits it. Runs first in the rocMLIR fusion passes when Winograd is on (by default where the arch's parameter set says so; `HIPDNN_EP_WINOGRAD=0/1`); see [winograd-conv.md](design/winograd-conv.md). |
| `hip-rocmlir-channels-last` | builtin.module | Only with the channels-last layout (`HIPDNN_EP_ROCMLIR_CHANNELS_LAST`; unset: on where the arch's parameter set says so), after the anchor fusion and before duplicate kernels merge: store the tensors between convolution kernels channels-last (transposed store of the producer kernel, transposed view and KYXC filter in the reader, `output_nhwc` / `input_nhwc` on Winograd convs, carriers for `hip.pad`, `hip.resize` and tiling `hip.pool`); see [rocmlir-channels-last.md](design/rocmlir-channels-last.md). |
| `hip-rocmlir-max-pool-as-views` | func.func | Rewrite a channels-last max pool, transpose `[0, 3, 1, 2]` -> `hip.pool` -> transpose `[0, 2, 3, 1]`, whose window tiles the static, non-empty f16 / bf16 / f32 input (strides equal to the kernel, the kernel divides H and W, no padding or dilation, at most 16 window elements) into an expand to `[N, Ho, kh, Wo, kw, C]`, one unit-stride slice per window offset and the pool's reduction over them: from the pool's seed (`-FLT_MAX` stored in the element type), a `hip.less` and a `hip.where` per slice, which skip a NaN as `hip.pool` does. The fusion folds the slices and the reduction into the kernel that reads them. |
| `hip-hoist-pointwise-over-views` | func.func | Move a pointwise op whose other inputs are constant scalars above a chain of single-use element-move views over the single-use result of an anchor (a conv, a matmul, a gemm or an attention anchor), so the anchor fusion takes it into the epilogue. The anchor result may have at most 50% more elements than the op's input. |
| `hip-fuse-rocmlir-attention` | func.func | Wrap the ops of an attention that main_graph holds as separate ops (the product of Q and K, the ops on the scores, the softmax, the product with V) in one `hip.rocmlir_attention`, when `describeRockAttention` reads them as one attention a rocMLIR kernel takes. The ops are kept unchanged in the body of the op. It also sets the `hip.rocmlir_anchor` attribute on each `hip.multi_head_attention` that a rocMLIR kernel takes. These two are the attention anchors of every later fusion pass. It takes every `hip.multi_head_attention` a rocMLIR kernel supports; of the attentions in pieces it chooses those whose kernel pays on the target (`num-cu`, `cache-bytes`; `force` takes all). With `report` it appends one decision record for each. Runs first, and only when `attention` is on. |
| `hip-rocmlir-prepare-quant` | func.func | Split each static 4-bit `hip.matmul_nbits` into unpack, blocked dequantize and `hip.matmul`, then sink each per-tensor `hip.quantize_linear` back through element-move ops to its dequantizes, replace each QLinearConv / QLinearMatMul whose channels all have a requantize multiplier below 2^-33 with a constant of its output zero point, split each QLinearConv / QLinearMatMul with ui8 weights or a non-zero weight zero point into integer ops on `w - offset` and over the shifted zero point, then rebias each ui8 tree that reaches an integer anchor to i8. |
| `hip-fuse-rocmlir-elementwise` | func.func | Group the pointwise ops, transposes, static reshapes and per-tensor quantizes and dequantizes into `hip.rocmlir_elementwise` modules that an anchor can take whole. |
| `hip-rocmlir-pre-fusion` | func.func | Apply the pre-fusion patterns to main_graph's top-level block, without folding. A `hip.gather` of one constant index, or of a 1-D constant of consecutive indices, on static float data becomes a `tensor.extract_slice` of those positions (plus a `tensor.collapse_shape` for a scalar index) when its one reader will likely run in a rocMLIR kernel: an anchor, a module next to an anchor, a module the anchor pass makes into a kernel of its own (its `outlinesAlone` test), or a fusable view with such a reader; inside a module, one op must read it. A gather with an identical sibling is skipped. |
| `hip-fuse-rocmlir-anchor` | func.func | Plan an epilogue and a prologue of modules for each conv, matmul, gemm and attention anchor, and outline each plan into a `rock.kernel` function (stamped with `rock.arch` from the `arch` option when set) behind `hip.rocmlir`. A module that no plan takes and that saves a launch becomes a `rock.nongemm` kernel when `standalone-elementwise` is on (the default; `HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE=1` turns it off in the EP), after its boundary transposes that move the innermost dimension are peeled into HIP transposes and the slice chains of its inputs are copied into it; the other modules are inlined. Decomposes the QLinear ops and dequantized convs that become integer anchors, then merges gemm-elementwise-gemm pairs. A `hip.multi_head_attention` that `convert-hip-to-tosa` converts (`describeRockAttention`) is an anchor too, planned like the others (views on every operand, a pointwise prologue on the query, key and value, an epilogue on the result), when `attention` is on (the default; `HIPDNN_EP_ROCMLIR_NO_ATTENTION=1` turns it off in the EP); any other attention stays a HIP op. A `hip.rocmlir_attention` is such an anchor as well; one that is not outlined is replaced by the ops of its body, so none is left after the pass. |
| `hip-inline-rocmlir-elementwise` | func.func | Put the body of each `hip.rocmlir_elementwise` back in its block. For tests and replays. |
| `hip-inline-rocmlir-attention` | func.func | Put the body of each `hip.rocmlir_attention` back in its block. For tests and replays. |
| `hip-rocmlir-fusion-report` | module | Append one JSON line for each kernel and host function to the `report` file. |
| `convert-hip-to-tosa` | func.func | Lower the outlined kernel bodies from HIP ops to TOSA. An attention (`hip.multi_head_attention`, `hip.rocmlir_attention`) becomes one `tosa.custom` op named `attention` in the domain `hip`, with its settings in `implementation_attrs`, and TOSA ops around it. |
| `tosa-attention-to-rock` | func.func | Replace the `tosa.custom` attention op of `convert-hip-to-tosa` with the `rock.attention` it describes. Runs in the rocMLIR kernel compile, directly in front of rocMLIR's high-level pipeline; registered only in a build with rocMLIR (`ENABLE_ROCMLIRTRITON`). |

Order matters: `hip-decompose-conv-transpose` must run **before** the fusion,
because rocMLIR has no transposed-convolution anchor and would otherwise refuse
to outline the op at all. `hip-hoist-pointwise-over-views` then moves the
activation after the interleave and crop onto the convolution's result.
`hip-rocmlir-prepare-quant` fixes the quantize trees
before the elementwise pass groups them, and the anchor pass plans its kernels
on those modules. `hip-rocmlir-pre-fusion` runs between the two, so its
patterns can tell a pointwise reader inside a module from one that stays a HIP
op. `hip-rocmlir-merge-sibling-anchors` runs ahead of all of them so that
`hip-rocmlir-prepare-quant` splits a merged `hip.matmul_nbits` like any other.
`hip-fuse-rocmlir-attention` runs before every other fusion pass (with
`attention` on), because it reads the ops of an attention as the importer left
them: the hoist would move a scale on Q away from the product, and the
elementwise pass would group the ops on the scores into modules. It also
chooses the attention anchors, and the passes after it read that choice from
the IR: `hip-rocmlir-merge-sibling-anchors`, `hip-hoist-pointwise-over-views` and
`hip-rocmlir-pre-fusion` count an attention anchor as an anchor only after it
has run (`test/lit/Dialect/hip-fuse-rocmlir-attention-projections.mlir`).
The registered pipeline runs

```
func.func(hip-decompose-conv-transpose)
func.func(hip-fuse-rocmlir-attention)
func.func(hip-rocmlir-merge-sibling-anchors)
func.func(hip-rocmlir-max-pool-as-views)
func.func(hip-hoist-pointwise-over-views)
func.func(hip-rocmlir-prepare-quant)
func.func(hip-fuse-rocmlir-elementwise)
func.func(hip-rocmlir-pre-fusion)
func.func(hip-fuse-rocmlir-anchor)
duplicate-function-elimination
func.func(convert-hip-to-tosa)
canonicalize
```

The decomposition emits its residues already folded — the sub-filters are
computed at pass time — so it needs no canonicalize of its own before the fusion
passes, and none runs there.

### Standard MLIR passes and sub-pipelines

| Name | Anchor | One-liner |
|---|---|---|
| `canonicalize` | any | Standard canonicalization. The `hip.cast` patterns also fold an exact float widening, a chain of single-use element-move ops and the narrowing back into the chain on the narrow type (see [docs/design/element-move-interface.md](design/element-move-interface.md)). A whole-input average `hip.pool` becomes `hip.reduce_mean`, and a max pool of a max pool becomes one max pool when the windows compose and the merged window reads no more input (`HipPoolCanonicalize.cpp`). Rotary position embedding written as primitives, `q * cos + rotate_half(q) * sin` with `rotate_half(q) = concat(-q[..., d/2:], q[..., :d/2])`, becomes `hip.rope` when cos and sin are proven to hold the same values in both halves of their last axis; q in `[batch, heads, seq, d]`, `[batch, seq, heads, d]` or `[batch, seq, d]`, static shapes, f16 or f32 (`HipAddCanonicalize.cpp`). A `hip.rope` of the first r channels concatenated with the rest becomes one `hip.rope` rotating r channels, and a fully rotating `hip.rope` scaled by one element takes the scale onto its cos and sin tables (`HipRopeCanonicalize.cpp`). Two `hip.transpose` ops with a `tensor.expand_shape` or `tensor.collapse_shape` between them that splits or merges whole dimensions become one reshape and one transpose, or a reshape alone when the permutations cancel: static shapes of any size, single-use intermediates, at most eight dimensions in the new transpose (`HipTransposeReshapeCanonicalize.cpp`). A reshape that merges axes in another order is left to `hip-recognize-permutation`. |
| `cse` | any | Common-subexpression elimination. |
| `one-shot-bufferize` | module | Tensor → memref bufferization (function boundaries, identity layout); `HIPDNN_EP_BUFFERIZE_COPY_BEFORE_WRITE=1` enables the huge-graph copy-before-write escape hatch. |
| `buffer-deallocation-pipeline` | module | Ownership-based buffer deallocation; available to custom pipelines and characterization tests, but omitted from the built-in pipeline. |
| `convert-bufferization-to-memref` | any | Lower residual `bufferization.*` ops to memref. |
| `convert-scf-to-cf` | any | Lower `scf.for`/`scf.if` to unstructured control flow. |
| `reconcile-unrealized-casts` | any | Drop leftover `unrealized_conversion_cast`s. |
| `resolve-shaped-type-result-dims` | any | Fold `tensor.dim`/`memref.dim` of shaped-type op results through reify patterns. |

---

## Passes that are NOT individually nameable

These run inside the built-in pipeline but cannot be named in a textual
override (so a hand-listed pipeline omitting them will trip the
`inference_compute` guardrail or fail translation). Use the
[pipeline names](#composable-pipeline-names), which include them:

| Pass | Why it is not nameable |
|---|---|
| `generate-interface` | Requires a `CompilationOptionsT` (not a no-arg pass). Emitted by `hip-to-llvm-pipeline`. |
| `expand-strided-metadata` | MLIR utility pass added directly inside `hip-to-llvm-pipeline`. |
| `lower-affine` | Added directly before buffer-reuse normalization in `onnx-to-hip-pipeline`, and after strided-metadata expansion in `hip-to-llvm-pipeline`. |
| `convert-linalg-to-loops` | Added directly inside the ONNX→HIP tail. |

---

## Canonical built-in order (reference)

What the default pipeline runs, with the plugin slots interleaved. Source of
truth: `lib/Dialect/Hip/Transforms/Pipelines.cpp`.

```
ONNX → HIP  (buildOnnxToHipPipeline)
  simplify-onnx
  «slot: AfterSimplifyOnnx»
  hip-add-context-arg
  onnx-loop-outline
  onnx-scan-outline
  onnx-if-outline
  hip-infer-loop-body-shapes
  «slot: AfterOnnxLoopOutline»  (after Loop / Scan / If outlining)
  convert-onnx-to-hip
  func.func(hip-recognize-nearest-upsample)  (shared head as well: one hip.resize
                                      instead of reshapes, broadcasts and
                                      transposes)
  func.func(hip-fold-batchnorm)      (shared with the rocMLIR head, so it runs
                                      before any conv rewrite or kernel outlining)
  func.func(hip-hoist-pointwise-over-upsample{over-broadcasts=false})
                                     (shared head as well: a pointwise op runs
                                      before the nearest upsample; the default
                                      flow runs the pass again behind the head
                                      with broadcasts taken, which a rocMLIR
                                      kernel reads as views)
  func.func(hip-fold-slice-into-conv{fold-steps=false})  (after the batch
                                      norms are folded; the EP's rocMLIR flow
                                      runs it again after the head with the
                                      step folded into the stride)
  func.func(hip-fold-pointwise-conv-pair)  (after the batch norms are folded)
  func.func(hip-fold-slice-stack-transpose)  (a concat-as-insert_slice of chunks
                                              of one source becomes a view plus
                                              a transpose)
  func.func(hip-fold-layer-norm)     (shared head as well, so the rocMLIR fusion
                                      sees one hip.layer_norm, not the chain)
  func.func(hip-fuse-reduce-of-product)  (shared head as well: a product read
                                      only by a sum or a mean is one kernel)
  func.func(hip-fold-extract-slices)  (shared head as well: a Slice or Split of a
                                      Concat operand reads the operand)
  func.func(hip-fold-norm-epilogue{relu=false})
                                     (shared head as well, before the rocMLIR
                                      fusion outlines the residual add)
  «slot: AfterConvertOnnxToHip»  (supported hip.constant producer boundary)
  func.func(hip-recognize-permutation)  (shared head as well: one transpose
                                      instead of slices and a concatenation)
  func.func(hip-fold-space-to-depth-into-conv)  (end of the shared head)
  func.func(hip-fold-norm-epilogue)  (first in the tail, so on the rocMLIR path
                                      after the fusion: folds a Relu that is
                                      still a HIP op)
  func.func(hip-decompose-conv-transpose)  (rank-3 -> rank-4 hip.conv before
                                           the MIOpen lowering; rocmlir-pipeline
                                           runs the same pass in its own head)
  func.func(hip-unpack-attention-inputs)  (after the rocMLIR fusion, whose
                                      attention kernels read packed operands)
  func.func(hip-fold-constant-extracts)
  hip-infer-shapes
  hip-resolve-if-result-dims         (must precede externalization: it reads
                                      the shape constants the branches use)
  func.func(hip-qmoe-next-router)    (QMoE expert offload with prefetch only;
                                      before the fusion transform, which
                                      keeps the cloned router ungrouped)
  hip-fusion-transform               (must precede externalization: its patterns
                                      read hip.constant payloads)
  func.func(hip-merge-sibling-matmuls{require-kernel-readers=false decode-gemv-only})
                                     (single-row / dynamic-M fp16 hip.matmul
                                      siblings with exclusive constant weights;
                                      after fusion so matmul patterns see
                                      unsliced ops, before externalization)
  func.func(hip-fold-batchnorm)      (folds the batch norms recovered above;
                                      must precede externalization)
  hip-externalize-constants
  canonicalize ; cse                 (first canonicalize of the tail; also
                                      rewrites a whole-input average hip.pool
                                      to hip.reduce_mean)
  func.func(hip-split-duplicate-dps-inits)
  func.func(hip-resolve-tensor-dims)
  «slot: BeforeBufferization»
  verify no hip.constant carriers survive
  one-shot-bufferize
  hip-loop-body-to-out-params
  func.func(hip-use-output-allocator)  (slot 4.5)
  func.func(hip-fix-loop-accumulator-offset)
  lower-affine
  cse ; canonicalize
  func.func(convert-linalg-to-loops)
  hip-materialize-host-scalars
  func.func(hip-optimize-memrefs)
  func.func(hip-promote-strided-operands)
  func.func(hip-winograd-guard-inputs)
  func.func(hip-resolve-memref-dims)
  func.func(cse)
  func.func(canonicalize)
  func.func(hip-hoist-alloc-size-arith)
  func.func(hip-pool-allocs)
  hip-resolve-pool-domain-conflicts
  func.func(hip-declare-pool-bounds)
  hip-collect-pool-metadata
  «slot: AfterPoolAllocs»
  convert-bufferization-to-memref
  cse ; canonicalize
  func.func(hip-lower-allocs)
  hip-resolve-extern-constants
  cse ; canonicalize

HIP → LLVM  (buildHipToLLVMPipeline)
  func.func(hip-relax-multi-dyn-expand-shape)
  «slot: BeforeConvertHipToLLVM»
  expand-strided-metadata
  lower-affine
  assign-op-state-slots
  generate-op-state-init
  convert-scf-to-cf
  reconcile-unrealized-casts
  convert-hip-to-llvm
  generate-interface
  «slot: AfterGenerateInterface»
```

### HIP-dialect input

A frontend that delivers HIP-dialect IR (the PyTorch frontend, through
`CompilerDriver::compileHipModuleToBitcode`) is compiled with
`buildHipInputPipeline` and then `buildHipToLLVMPipeline`:

```
HIP → HIP  (buildHipInputPipeline)
  the shared-head folds listed above, from hip-recognize-nearest-upsample
    to hip-fold-space-to-depth-into-conv
  func.func(hip-hoist-pointwise-over-upsample)
  the tail listed above, from hip-fold-norm-epilogue on
```

`HIPDNN_EP_PIPELINE` and `HIPDNN_EP_ROCMLIR` do not apply to this input; the
compiler warns when either is set. The `AfterSimplifyOnnx`,
`AfterOnnxLoopOutline` and `AfterConvertOnnxToHip` plugin slots belong to the
ONNX head and do not run.

---

## Plugin pipeline slots

A plugin's `requestPipelineSlot(slot, "pass-name")` inserts a registered pass at
a fixed point without rewriting the order. Slots (see
`include/hip/Compiler/PluginRegistry.h::PipelineSlot`):

| Slot | Sits after / before | Typical use |
|---|---|---|
| `AfterSimplifyOnnx` | after `simplify-onnx` | Canonical ONNX dialect, no HIP context arg yet. |
| `AfterOnnxLoopOutline` | after loop/if outlining + loop-body shape inference | Operate on outlined ONNX control-flow bodies. |
| `AfterConvertOnnxToHip` | after `convert-onnx-to-hip` | Most common slot — lower `onnx.Custom`, vendor `hip.*` canonicalizations. |
| `BeforeBufferization` | before `one-shot-bufferize` | Lower/canonicalize `hip.*` while still in tensor type-system. |
| `AfterPoolAllocs` | after `hip-pool-allocs` | Analyze/transform pooled allocations (allocator tagging, etc.). |
| `BeforeConvertHipToLLVM` | before `convert-hip-to-llvm` | Last chance on `hip.*`/memref IR before LLVM lowering erases it. |
| `AfterGenerateInterface` | after `generate-interface` | Stamp metadata / add LLVM-dialect ops alongside the C interface. |

See [`docs/plugin_authoring.md`](plugin_authoring.md) for the registration
mechanics.
