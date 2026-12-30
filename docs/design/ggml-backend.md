<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# llama.cpp's ggml graphs: compiled splits

llama.cpp stays the host: model loading, KV cache, batching, sampling and the
server are its own. Its ROCm backend, ggml-hip, built with `GGML_HIP_HIPEP`,
cuts each split the ggml scheduler hands it into runs: what hip-ep compiles
runs as code hip-ep compiled for it, the rest - and a run whose code is not
ready or fails - by ggml-hip's own kernels. A run the library refuses to
compile is ggml-hip's for good, and a split left with no run to compile runs
as ggml-hip alone runs it, HIP graphs and all. The device is still ROCm0.
Everything of hip-ep ggml-hip needs is one library, `libhipep_backend.so`,
behind one C header, `hipep_backend.h`.

```
llama.cpp ── ggml ── ggml-hip (llama.cpp's tree: ggml/src/ggml-cuda/hipep)
                          │  hipep_backend.h: descriptions in, code out
                          ▼
                  libhipep_backend.so (lib/HipepBackend)
                    split frontend + hip-ep's compiler (ggml-to-hip pipeline)
                    + the EP's JIT loader
                          │
                  HIP, hipBLASLt; the kernel libraries beside it
```

## Building

hip-ep, with ggml graphs (off by default):

```bash
python3 build.py --cmake_extra_defines HIPDNN_EP_BUILD_GGML=ON
```

| Option | Default | |
|---|---|---|
| `HIPDNN_EP_BUILD_GGML` | OFF | the `ggml` dialect, `convert-ggml-to-hip` and the `ggml-to-hip-pipeline`, the split frontend and `libhipep_backend` |

The install has `lib/libhipep_backend.so` (it exports `hipep_backend_*`
alone and depends only on HIP), `include/hipep_backend.h`, the CMake package
`lib/cmake/hipep_backend`, and beside it the kernel library the compiled
code links against, `libcustom_kernels_<arch>.so`. On Windows they are
`bin/hipep_backend.dll` with its import library `lib/hipep_backend.lib`, and
`bin/custom_kernels_<arch>.dll`.

hip-ep needs neither llama.cpp nor ggml to build: a split arrives as plain C
(`hipep_backend.h`), and the few facts of ggml's the frontend needs - its
type numbers, which GGUF files store, the bytes a block of each type takes,
and where each operation keeps its parameters (`GgmlOps.td`) - are written
down in hip-ep (`GgmlTensor.h`, `GgmlBlockLayout.h`). Parameters are read as
ggml 1.0 lays them out, which ggml 1.3 keeps; the library refuses a
description of any other ggml minor version. ggml 1.3 adds sources to some
operations. A `MUL_MAT`'s or `MUL_MAT_ID`'s quantization scales (dense F32)
are read by the emitter: the weight's multiplies the product - an expert's
scale picked by each route's expert, as GGML's `GET_ROWS` of it - and the
input's, which cancels, is left out. Their precisions (`ggml_prec_set_acc`,
`ggml_prec_set_src`) choose the product (`MulMatProducts.h`): each product
the lowering can compute states the ggml_prec ranks it converts its
activations and its result to - f32 rows (`F32`), many rows by an f16 weight
scaled into f16 and back (`ScaledF16`: nothing overflows, but values far below
a row's largest lose their precision, f16's range row by row), an encoder's
rows and result in f16 or bf16 (`F16`, `BF16`, an f16 weight narrowed to bf16
for the latter), rows quantized to Q8_1 (`Q8`) - and a node takes the fastest product
of its weight that keeps both precisions. The backend admits a node and the
lowering picks its product by that one table (an f32 product by an f16
weight of rows that may be many widens the weight before the runtime's
product, which would otherwise scale them into f16; a decode step's few
rows read the f16 weight as stored, in f32); a
node no product keeps (activations kept above Q8 by a quantized weight) or
with a precision GGML does not define is left to ggml-hip. No lowering reads a
`FLASH_ATTN_EXT`'s
bias or a `GATED_DELTA_NET`'s replay of pending tokens, and the library
refuses a node that has one.

llama.cpp, from the AMD-Ecosystem fork's `ggml-hipep` branch, finds the
library with `find_package(hipep_backend)` and includes `hipep_backend.h`
alone:

```bash
cmake -B build -DGGML_HIP=ON -DGGML_HIP_HIPEP=ON \
  -Dhipep_backend_DIR=<hip-ep-install>/lib/cmake/hipep_backend
llama-cli -m model.gguf -ngl 99 -fa on
```

Nothing else changes for llama.cpp's tools: the device is ROCm0, and every
option means what it meant. `GGML_HIP_HIPEP=0` in the environment runs every
split by ggml-hip alone.

## What it takes

Depthwise `CONV_2D_DW` accepts one kernel row of f32 or f16 taps, unit
strides and no padding. For recurrent state, a gathered row copied back
onto itself needs no move.

It takes what Llama-style dense decoders (Llama, Mistral, Gemma 3, Phi-4) and
mixtures of experts (Qwen3-30B-A3B, granite MoE, gpt-oss) need with `-fa on`:
weights in any of GGML's block formats but the ternary ones
(`HIP_KQUANT_FORMATS` in `include/hip/kquant_abi.h`: the K-quants Q2_K to Q6_K,
the I-quants IQ1_S to IQ4_XS, and Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, IQ4_NL and
MXFP4) or dense F32/F16 (experts: block formats only), F16 KV caches, and the
operations `lib/HipepBackend/Ops.cpp` lists - `ADD`, `MUL`, `RMS_NORM`,
`MUL_MAT` (by packed, F32, F16 or BF16 weights; a packed weight of a matrix
per head, a latent attention's, decoded each run for a dense batched product;
F16 or BF16 activations widened first; many rows by an F16 weight as
hipBLASLt's F16 product), `ROPE` (normal, NEOX, multi-section and vision,
with YaRN; of a head's dimensions from an offset on), `GLU` (SwiGLU, SWIGLU_OAI, GEGLU and GEGLU_ERF,
of two operands or the halves of one), `GET_ROWS` (F32 or I32, F16 by one vector
of indices, or the rows of one packed table, decoded), `SET_ROWS` (F32 rows into
an F16 cache, or an F32 state; also into each table of a batch),
`FLASH_ATTN_EXT` (masked, with or without
attention sinks, the key and value widths of llama.cpp's tile kernel,
`hip/token_major_gqa_abi.h`: alike from 40 to 512, or a latent attention's keys
whose first columns are its values, with any number of query heads a key head;
unmasked - an image's attention over all its patches, its keys and values f16
copies or not - as the execution provider's token-major flash prefill,
`hip.multi_head_attention`; a query that is no dense tensor, its heads read
out of wider rows such as a fused QKV projection's, is taken as it lies and
copied into dense rows where it is read, by `hip-promote-strided-operands`;
keys and values read in place, a KV cache window, must be dense),
the views (`VIEW`, `RESHAPE`, `PERMUTE`, `TRANSPOSE`), a router's `SOFT_MAX`,
`ARGSORT`, `TOP_K` (more than 32 a row of F32 by a radix selection, others by
sorting each row whole; as many as the row, each row's indices), `SUM_ROWS`,
`SUB`, `DIV`, `SCALE` and `CLAMP`, the experts' `MUL_MAT_ID` and their biases'
`ADD_ID`, `PAD` (zeros; llama.cpp's backend sampling pads the logits by a row)
and `REPEAT` (also of one to the step's rows); and hybrid models' recurrent
layers (Qwen3.5/3.6, Mamba-2): `SSM_CONV`, `GATED_DELTA_NET` (a gate per value
head), `SSM_SCAN` (one decay a head, states of up to 256), `UNARY` (SiLU,
sigmoid, softplus, exp, neg, tanh, abs, sign, ReLU, GELU, floor, ceil), `CONT`,
`CPY`, `FILL` (F32 or F16), `CONCAT` and `ARANGE`, their states updated in
place; and `SQR`, `SQRT`, `LOG` and `POOL_1D` (windows that tile a row:
attention temperature tuning, a squared ReLU); and vision encoders' `NORM`
(with the scale and bias that follow it, `hip.layer_norm`), `IM2COL` (2-D, of
patches that tile the image: a transpose of its blocks), `UPSCALE` (bilinear,
corners aligned or not: `hip.resize`) and `POOL_2D` (`hip.pool`); and
hyper-connections'
`DSV4_HC_PRE` and `DSV4_HC_POST` (the streams mixed into a block's input and its
output back into them, as `hip.hyper_connection_pre_mix` and
`hip.hyper_connection_post_mix`; a mixed value a packed projection reads written
in Q8_1 as well; a post mix and the next mix's normalization as one
`hip.hyper_connection_post_mix_norm`); and sparse attention's
`LIGHTNING_INDEXER` (the indexer's scores: two products around a ReLU, plus the
mask; one stream's as `hip.lightning_indexer`, one kernel) and `TOP_K_MASK` (a
mask that keeps the picked blocks' cells, `hip.top_k_mask`). Several sequences
are taken over one KV cache (`-kvu`); a cache of a stream per sequence is
refused. With them it takes DFlash speculative decoding (`--spec-type
draft-dflash`): the target's verifying step, which writes the layers' inputs the
draft reads into column ranges of one F32 state, and the draft's steps;
multi-token prediction (`draft-mtp`, the target's own next-token layer); and
DFlash2's (`draft-dflash2`), whose draft adds token-wise convolutions (`REPEAT`,
left-padded views) and a selector over the top candidates (rows of packed
selector embeddings, a batched product). Whatever it does not compile, ggml-hip
runs (`HIPEP_BACKEND_OPS` narrows what it compiles, as a model it takes in
part).

## The library

| call | |
|---|---|
| `hipep_backend_abi_version()` | the header's `HIPEP_BACKEND_ABI_VERSION`, or the backend registers no device |
| `hipep_backend_prepare()` | starts compiling the runtime every code links against on a thread of its own, saying so on stderr and when it is done; ggml-hip calls it as it initializes its devices, so that the runtime compiles while the model loads rather than when the first code is found (which waits for it, saying how long) |
| `hipep_backend_open(device, cache_dir)` | a context per HIP device; the cache: `cache_dir`, else `HIPEP_BACKEND_CACHE`, else `~/.cache/hipep`, with one `device-<hash>` directory per processor, compute-unit count and lowered encodings, and in it one `build-<hash>` directory per build of the library (its file, the compiler backends' identity, the board): what a library finds there it compiled. Opening keeps the three builds used last and removes the rest |
| `hipep_backend_supports(ctx, node)` | whether it compiles an operation, its sources and what it views |
| `hipep_backend_find(ctx, split, status)` | code compiled already, here or in the cache, for the split's sizes or with dynamic shapes that fit it; null otherwise, `status` saying why: being compiled (`HIPEP_BACKEND_STATUS_COMPILING`), not compiled (`_NOT_COMPILED`), never from this context (`_REFUSED`), or a description it does not read (`_INVALID`) |
| `hipep_backend_compile(ctx, split, wait, status)` | the split compiled on this thread (`wait`) or in the background; a split the compiler refused is not tried again, here or in a later process; one whose code could not be made or loaded (the disk, the device's memory) not in this process; find and compile say so (`status`) |
| `hipep_backend_prepare()` | optionally start compiling the shared runtime on a background thread; the first code needing it waits for it |
| `hipep_backend_run(code, data, stream)` | execute on the split's buffers; NULL waits for completion and reports this run's errors |
| `hipep_backend_synchronize(code)` | wait for this handle's outstanding run and consume its first unreported asynchronous kernel error |
| `hipep_backend_close(ctx)` | waits for a compile under way |
| `hipep_backend_last_error(ctx)` | why the last call on this thread returned nothing |

A split is described in plain C (`hipep_backend_split_desc`, an array of
`hipep_backend_tensor_desc`): each tensor's operation by ggml's name, its
name, type, extents, strides, sources, view and `op_params`, and what ggml's
tensor does not say of itself - its role (a weight, a cache, an input),
whether the split computes it, whether it is read after the split
(`HIPEP_BACKEND_ABI_VERSION` 7; a description of ABI 6 is one of 7, which changed only what a run may be handed). The library rebuilds the description as ggml tensors of its own
(`lib/HipepBackend/Graph.cpp`, metadata only). A description is the
caller's, valid during the call: a compile in the background works on a copy.
A node nothing in the split reads (or the node an unread view of it views)
counts as read after the split even when the caller does not mark it: ggml
builds a graph of what its results need, so such a node is a result the
caller reads (mtmd reads an encoder's last node without marking it an
output). Writes into memory outside the split stay the caller's to mark.

The split's tensors are numbered sources first - for each node in order, the
tensors it reads not described yet (a view of a tensor outside the split with
what it views, depth first), then the node -, and the library checks it;
`data` is indexed the same.

## A split in the library

With a non-NULL HIP stream, the backend orders the split after previously
queued work and subsequent caller work after the split. Submission can wait
for a previous use of the same compiled state. A nonzero return reports an
immediate failure; the backend drains submitted work before returning an
error. A successful submission is not a kernel status. Call
`hipep_backend_synchronize(code)` after each submission for per-run status,
including the last. Otherwise the first asynchronous error stays on that
handle until checked; it is not charged to a later synchronous run.

Each device directory contains `build-<hash>/` for the compiler build.
Static and dynamic signature directories and refusal markers live under
that build, not directly under the device directory.

The split key ignores ggml input flags so a scheduler copy and its original
input share compiled code. It distinguishes attention over multiple sequence
caches from attention over a single cache.

1. **Find**: code compiled with static shapes for its signature (the
   description without the names: equal splits are one) in this process or
   the cache (`<signature>/`), else code compiled with dynamic shapes for its
   *dynamic signature* - the signature without extents, strides and view
   offsets but for the weights' and the written caches', nor a flash
   attention's bound on the cells a sparse attention keeps, and with whether
   a top-k takes its whole row - in
   `d<dynamic signature>-<n>/`, its `n`th generation, when its shapes
   (`shapes`, below) fit and it hands out every node the split does. A dynamic
   signature keeps a code for each assignment of symbols it was compiled
   with: a split no code fits is compiled with the symbols derived at its
   sizes, where a size of one is no symbol (a decode step's code is for one
   token). A split of a structure whose dynamic-shape code does not fit it
   (a graph of another structure at some size) gets static-shape
   code, and its signature is listed in `d<dynamic signature>.static`: the
   latest of those (`HIPEP_BACKEND_PRELOAD_SIZES`, 8; 0 none) are loaded with
   the structure's dynamic-shape code - when a reserved graph is prepared,
   not in the first run of that size. The context's first run (llama.cpp's
   warm-up step, as the model loads) then runs once each other split handed
   out before it - a reserved graph's: the prompt's - that has not run, so
   what code does the first time it runs a split of the sizes (kernels'
   code objects loaded, hipBLASLt's kernels of a type, its pools grown) is
   done before a request's first step, not in it. That run reads the weights
   where the first run read them, zeros for every other tensor (each index,
   position or other input apart from the caches and states it updates, so
   that no write can make one out of range), and masks that hide every cache
   slot but the first (an attention's over a whole context would take
   seconds), and writes into a buffer of its own: no tensor of the caller's
   changes. A split reading a weight the first run did not (by name, of the
   same type, extents and strides: a context serves every model on its
   device, and their weights' names repeat), or needing more than 1 GiB
   besides its weights, is not warmed up. A split that could be compiled neither with dynamic shapes nor
   with its own refuses its structure: a split of it at another size runs
   on ggml-hip without a compile. The cache keeps only what the compiler
   refused (`<signature>.failed`, `d<dynamic signature>.failed`,
   `d<dynamic signature>.refused`: a line per assignment of symbols), in the
   directory of the library's build that refused it; a
   split whose code could not be made or loaded otherwise - the disk, memory,
   the device - is refused in this process alone. A view
   of storage the split does not compute (a cache's window another backend
   attends over) is not handed out: ggml points it at that storage. A split
   whose last nodes have no
   elements (a chunk of a prompt that returns no logits) runs the code of one
   row: its padded inputs zeros, its padded outputs written aside.
2. **Compile**: the split captured as a whole graph (every leaf a runtime
   input, `lib/Frontend/Ggml/SplitCompiler.cpp`), emitted as a `ggml`
   module, its extents derived as symbols (`ggml-symbolize-shapes`), and
   compiled by hip-ep's compiler in this process: a module of the `ggml`
   dialect (`ggml.schema`) takes the `ggml-to-hip-pipeline`
   (`convert-ggml-to-hip`, to `hip` IR, then the tail ONNX shares), to LLVM
   bitcode
   (`model.bc`, and `constants.bin` when the code has constants to keep
   apart; the weights are inputs). The code carries what running it takes
   of the split, a JSON string it exports as `hipep_split_info`: `bindings`,
   which described tensor each of its inputs and outputs is, in order, and
   which outputs may be written into an input's memory (a cache updated in
   place, which `ProveStateDonation.cpp` proves from the graph); `shapes`,
   each described tensor's extents, strides and view offset as expressions of
   the symbols (the guard above); and `symbols`, those it was compiled with.
   The cache holds no other file of it.
3. **Run**: the bitcode is JIT-loaded as the execution provider loads its
   models, the kernel library found beside `libhipep_backend.so` - but the
   runtime's bitcode compiled once in the process (in parts, on as many
   threads; early, `hipep_backend_prepare`), and each code in a JITDylib of
   its own linking against it (`LlvmIrJit::createSharingRuntime`: a code's
   load is its own bitcode's compile, without an optimizing code generator -
   host code that hands tensors to kernels - not the runtime's again). As a
   split of a graph without state (an encoder's) is found or compiled, a
   background product of each hipBLASLt type its products by dense weights
   run - the products the lowering picks by their precisions
   (`MulMatProducts.h`): f16 or bf16, or f32 for a weight widened - loads
   hipBLASLt's kernels for it (`BlasWarmup.cpp`), which hipBLASLt would
   otherwise load in the encoder's first product of the type; closing the
   library waits for them. The code is run
   through the artifact ABI (`inference_init`, `inference_compute`, the output
   allocator) on the split's tensors where ggml put them - inputs read in
   place, outputs written to their tensors' memory (first to a buffer of the
   library's when ggml put an output over one of the inputs). A cache updated
   in place is handed its memory, and only its new rows are written. Rows
   written by parts - each a column range of the same rows of one state, the
   ranges side by side across it, nothing else reading the parts - are one
   write of the parts joined (`ggml.concat`), as the state's whole. Rows
   written into one column range alone (an indexer's pooled keys beside its
   raw ones in one cache row) are written whole too: the rows' other columns
   read back (`ggml.get_rows` of the state's column ranges) and joined with the
   new ones. A view of a state's columns built before a write and read after it
   reads what the state holds then, rebuilt from it. The state's last write
   hands it on. A state leaves as all of it also where
   that write (`SET_ROWS`, `CPY`) wrote some of it: the code's output is the
   whole state, at the state's memory. The gated delta rule's kept states,
   copied into a recurrent state's slots (llama.cpp's speculative decoding
   keeps one per token it may roll back), are written there by the rule
   itself (`hip.gated_delta_net_ggml_cache`) rather than after its attention
   and then copied; a one-slot cache's (one sequence, no rollback) is read
   and written in place, and one sequence's rule over the packed rows of
   its convolution (q, k and v heads of one row, the gate and beta of their
   projections' columns) is `hip.gated_delta_net_ggml_packed`. A
   convolution of one sequence (`SSM_CONV`) with its state carried in a
   cache is `hip.ssm_conv_ggml_cache`, which reads the state's columns and
   a projection's columns (Mamba-2's xBC, with its bias) in place and writes
   the next state back; the scan reads xBC as the convolution left it. A packed
   weight is a `u8` input of its blocks, which the kernels read where
   llama.cpp loaded them: the native kernels for the `HIP_KQUANT_FORMATS`
   formats, and for the block encodings the compiler lowers through
   `hip.matmul_packed` on this device (`getPackedMatmulEncodings()`), the
   kernels that compiler backend built. An encoding both read goes to the
   compiler backend first. `hipep_backend_supports` admits exactly those
   weight types, and the identity a build's cache directory is named by
   includes the backends' identity and that list.

Which of a split's sizes vary the split alone says (`SplitCompiler.h`). Each
extent of what it reads that is not the model's (a weight's, a cache's) is a
guess of its own; one of one is one (a broadcast; a decode step's code is for
one token), except an index list's - rows, positions, cells, which never
broadcast (the one row of logits a step asks for is a symbol at one).
`ggml-symbolize-shapes` derives the split with the guesses, and each length and
start of its views, as unknowns: the operations' shape rules carry them to
their results, and what the operations require is equations an integer solver
eliminates (`ShapeSolver.h`) - a product's shared dimension, the keys as many
as the mask is wide and its rows a query each, a position per token, a written
row per index, elementwise operands alike, a reshape's elements, and a view
that reached its source's end in the capture reaching it at every size (a row's
last columns, the step's last token) - unless the source is a cache or a
recurrent state, whose size is what it was made to hold (a reserved graph's
window over the whole cache). Derivation and solving alternate until nothing
new is learnt; a view's start or length nothing decides is then fixed at what
the capture saw - a start at its source's beginning first, then lengths, then
the other starts - and the rounds go on. One size is taken from how llama.cpp
builds its graphs rather than derived: a step that keeps its recurrent states
for rollback writes those after each of its last min(tokens, slots) tokens - a
gated delta rule's states, a convolution's windows - and a view's count of them
that the capture saw equal to the step's tokens, fewer than the slots, is the
tokens (as many as the slots, the views reaching their ends make it the slots).
Steps of two tokens to one fewer than the slots are then one dynamic-shape
code, and steps of as many or more - a whole speculative step, a prompt -
another. A product of two unknowns a rule makes (a head's width times the
heads) is an unknown of its own until its factors are numbers. Inputs whose
product is a number (a head's width times the heads) are that number - but a
reshape's run of whole extents, two or more of them varying, merged into one
(an image's columns and rows of patches as its tokens) is their product, which
the request makes: it is not fixed at the capture's number, a reshape that
splits it back gets its factors (the inner first, also where a square image
captured both alike), and a class of guesses it is (the positions' count) is
inferred their product (`ggml.inferred_products`) and carried by the factors'
declared product symbol, so that an encoder's images of any size are one
dynamic-shape code. A rule's division a number does not make exactly (an
image's width in patches, its columns of patch pairs) is a quotient, an
unknown of its own that the divisor times is the dividend. What is made of
the request's sizes alone - a quotient of them, a product of such - is decided
by the request and not fixed at the capture's number; a product of two scaled
unknowns is the numbers times the unknowns' declared product, which the solver
multiplies wherever the two meet, and checks against what it was solved as once
a factor is; an input's extent may be solved as such a product (the
positions' count as nine times the image's patch columns times rows in threes),
and is then of a product class (`ggml.inferred_products`) at that multiple
(`ggml.inferred_product_scales`). A reshape that splits a merged product it
reads (a fitted grid's patches as rows of patch pairs) splits its factors, and
one that splits a request's size (the positions' count) exactly as a merged
product of as many was made - the two factors captured unlike, which a square
image's are not - takes it for that product; a merged product the graph
equates with a declared product symbol times a number takes the declared
factors, each times the part of the number the capture saw; an `UPSCALE`'s
channels and batch the capture kept are its input's. Which of the graph's own
unknowns of one a unit extent is never matters. A reshape that keeps every
varying extent whole and its numbers alike puts in an axis of one (rows read
as one stream, to repeat into several): that axis is the number one. With the module's
symbols, a product of internal unknowns none of them makes (three of an
image's sizes) is fixed at what the capture saw, and an extent or stride
written back must be stated in the symbols. Each
class of guesses left is a symbol, read where it enters and bounded where the
views stay inside their sources (a cache's window no wider than the cache; code
of as many rows as the furthest row read needs, a row of the step's padded
logits). The pass derives the compile from them the same way - once: the
module that check derives is the one compiled -, and the guard
checks every extent before code runs another split. No name, and nothing
outside the split, means anything to it. For Llama that is two symbols - the
step's tokens and the KV cells it attends -, so prefill of any length is one
dynamic-shape code and decode another (llama.cpp's reserved graphs compile both
before the first step). The llama.cpp side is the `ggml-hipep` branch:
ggml-hip's use of the library (`ggml/src/ggml-cuda/hipep`), the scheduler
marking each split's outputs (`GGML_TENSOR_FLAG_SPLIT_OUTPUT`) for the backends
that ask for them, a split's clears of a recurrent state's row (an in-place
`FILL` of a cache, before anything else of the split touches it) run by
ggml-hip ahead of the compiled runs, which leave them out - so that a step that
starts a sequence and one that does not are one code -, and the splits of the
graphs a context reserved last compiled when the reservation is complete
(`ggml_backend_sched_end_reservation`), or else before its first step. A
context reserves, besides a prompt's ubatch and a decode step, a step of fewer
tokens than the states it keeps (a speculative step), and the rows speculative
decoding feeds a draft (the target's layer inputs, its h_nextn rows).
Speculative decoding, once it has set what the contexts output and take in, has
them reserve again (`llama_reserve`): what they reserved before is dropped, and
every graph either runs is compiled then.

## Layout

Built with `HIPDNN_EP_BUILD_GGML`, where hip-ep keeps the like of it:

| | |
|---|---|
| `include/hip/Dialect/Ggml`, `lib/Dialect/Ggml`, `tools/ggml-tblgen` | the `ggml` dialect and its transforms (shape symbolization, the state donation proof) |
| `include/hip/Conversion/GgmlToHip`, `lib/Conversion/GgmlToHip` | `convert-ggml-to-hip`; the `ggml-to-hip-pipeline` is in `lib/Dialect/Transforms/Pipelines.cpp` |
| `include/hip/Frontend/Ggml`, `lib/Frontend/Ggml` | the split frontend: a split's tensors (`GgmlTensor.h`) captured and emitted, compiled in-process |
| `lib/HipepBackend` | `libhipep_backend` |
| `test/lit/{Dialect/Ggml,Conversion/ggml-to-hip,Pipeline/ggml}`, `test/lib/Dialect/Ggml`, `test/unit/hipep_backend` | its tests |

## The hip operations it lowers to

GGML's product by a dense f32, f16 or bf16 weight is `hip.matmul` by the
weight as stored - an f16 or bf16 one widened by the product - marked
`constant_b` when the split marks the weight a weight of the model
(`ggml.model_weight`). Such a product, and any of a half-precision B by f32
rows, takes `wrap_dense_weight_matmul`; every other `hip.matmul` takes
hipBLASLt as before. A decode step's few rows read each matrix as stored
(`hip_ggml_gemv`, a matrix a batch), a prompt's rows by a matrix of at most 8
outputs one kernel that reads the rows in order (`hip_ggml_narrow_matmul`),
many rows by an f16 weight hipBLASLt's f16 product of rows scaled into f16's
range, and the rest hipBLASLt, a half-precision weight widened into the
runtime's scratch first. A constant f32 weight is read by the GEMV as a bf16
copy only when every value of it is a bf16 value (`hip_ggml_narrow_exact`
checks once), so that the copy holds the same values: GGUF's f32 matrices
converted from bf16 checkpoints are, a weight that needs f32 is read as f32.
`HIPDNN_EP_GGML_NARROW_WEIGHT_MB` is the memory all copies may take together
(default 512; 0 turns them off). A copy is made again when the weight is in
another allocation, and an operation whose code runs on several weights in
turn stops making them. A weight rewritten in place is not noticed: turn the
copies off for that.

`convert-ggml-to-hip` emits `hip` IR only. Besides hip-ep's element-wise,
`rms_norm`, `rope`, `gather`, `cast`, `swiglu`, `matmul`, `top_k` and
`scatter_nd` (a cache's new rows), the ggml splits use these, defined with the
rest of the dialect (`include/hip/Dialect/Hip/IR/HipOps.td`, `HipKQuantOps.cpp`)
and lowered to the runtime (`lib/Runtime/real/kquant.cpp`, `moe_route.cpp`,
`token_major_gqa.cpp`, `gated_delta_net_ggml.cpp`, `ssm_scan.cpp`) and its
kernels (`lib/Runtime/Kernels/hip/kquant`, `token_major_gqa`,
`gated_delta_net_kernel.hip`, `ssm_scan`, and QMoE's routing in
`qmoe_kernel.hip`):

| op | |
|---|---|
| `hip.kquant_matmul` | an F32 activation times packed weights read in place |
| `hip.quantize_q8_1` | an activation in Q8_1 blocks, for several projections to share; with the elementwise work that made it done on the way (a scaled SiLU, a squared ReLU, a sigmoid gate; `QuantizePrologueFusion.cpp`) |
| `hip.skip_rms_norm_q8_1` | `hip.skip_rms_norm` whose normalized value projections read, in Q8_1, and in F32 too for its other readers; its addend optionally RMS-normalized first (a sandwich norm's post-norm) |
| `hip.quantize_q8_1_row_scaled` | each row divided by a power of two of its largest magnitude, in Q8_1 blocks, and the divisors (llama.cpp's rescaling before an expert's down projection) |
| `hip.kquant_matmul_q8_1` | a projection of a Q8_1 activation (MMVQ for a row, the few-row kernel for two to eight, llama.cpp's MMQ tiles from nine), of rows from `row_offset` of its weight |
| `hip.kquant_matmul_q8_1_parts` | two to four projections of one Q8_1 activation and format (a layer's Q, K and V; the parts of a fused projection), one launch for up to eight rows (`ProjectionMerging.cpp`) |
| `hip.kquant_swiglu_q8_1` | the gate and up projections of a Q8_1 activation and their SwiGLU or GEGLU |
| `hip.kquant_mul_mat_id_q8_1` | each route by its expert's matrix (MUL_MAT_ID; MMQ over expert-sorted rows for a prompt), with the expert's bias (ADD_ID) |
| `hip.kquant_mul_mat_id_swiglu_q8_1` | the experts' gate and up projections, their biases and their SwiGLU, SWIGLU_OAI or GEGLU; the gate and up rows of one fused gate-up weight too |
| `hip.kquant_mul_mat_id_weighted_sum_q8_1` | the experts' down projections and biases summed by the routes' weights, plus a shared expert's output - or its down projection (Q8_0), made here |
| `hip.row_program` | a chain of row-wise ops - RMS and mean-centred norms, products by weight vectors and scalars, sums of rows, GELU, minima and maxima by scalars (clamps), F32, F16 and Q8_1 stores, F32 or F16 rows read - in one launch, the rows in registers throughout |
| `hip.prefetch` | a projection's leading weights read into the last-level cache on a side stream while latency-bound work runs (read-only buffer from GGML conversion) |
| `hip.token_major_gqa` | grouped-query attention over a token-major F16 KV cache under an additive mask, with attention sinks, its values the cache's or the keys' first columns (the matrix-core kernel for prompts and for a decode step of many query heads a key head, its keys split over blocks; a streaming decode kernel for other decode steps of keys and values of one width - blocks of contiguous cache rows of every KV head, read a stage ahead, stages the mask hides skipped; llama.cpp's tile kernel for the rest) |
| `hip.set_rows` | rows written into a cache or state at row indices, rounded to its type as they are written, and rotated first when a RoPE's only reader is the write (a key cache's update); a state written twice in one step is written in place, and rows gathered from a range of its columns are gathered whole, so no step copies a state |
| `hip.head_norm_rope` | each attention head of a row RMS-normalized, rotated as `hip.rope` rotates it and scaled, in one pass (a query's preparation for attention) |
| `hip.ssm_scan` | a Mamba-2 layer's selective state-space scan (GGML's SSM_SCAN, one decay a head): the outputs, then each sequence's final state (or the states over the cache they were read from), with D x and dt's bias added on the way |
| `hip.rms_norm_q8_1` | an RMS norm of a row's groups (a weight a group, or one for all), its input optionally a SwiGLU's (Mamba-2's gated norm), in Q8_1 |

| `hip.lightning_indexer` | a sparse attention's indexer scores of one stream: each key's weighted ReLU'd dot products with a token's query heads, plus the mask (WMMA for a prompt's f16 keys) |
| `hip.select_top_k` | each row's k largest, in no order (GGML's TOP_K of more picks than one pass of `hip.top_k` takes), by a radix selection |
| `hip.top_k_mask` | the mask of the cells a sparse attention's picks keep - picks or picks of blocks, those of a score of minus infinity dropped, extra cells - minus infinity elsewhere |
| `hip.moe_route` | a mixture of experts' routing - a softmax or a biased sigmoid gate, top-k and weights - in one kernel (QMoE's routing, in llama.cpp's forms) |
| `hip.strided_gather` | a strided read of a buffer made dense, offset and strides at run time: a view no slice of its storage is |
| `hip.gated_delta_net_ggml` | GGML's gated delta recurrence, including chunked prompt evaluation and state snapshots |
| `hip.gated_delta_net_ggml_cache` | the recurrence with state snapshots written directly into recurrent-cache slots |
| `hip.gated_delta_net_ggml_packed` | normalized query/key heads and gated recurrence over packed projection rows |

The packed-weight kernels read the K-quants Q4_K, Q5_K and Q6_K with products
of their own and every other format through one decoder of 32 values
(`kquant_group_view.h`); MMQ takes every format but IQ1_M, and a K of 32-value
blocks that is no whole number of its 256-value steps with its last step
shifted back to end with the rows. A tile narrower than the widest reads a
step's first activations before it stores the step's weights, so both are one
trip to memory (not for formats whose loaders read a lookup table). A dense
product of few tiles over a long K is split over K: each part a sample of the launch, its sums in the MMQ scratch,
added after in part order (the scratch sized for them too). An ADD_ID of an
expert product's bias is
converted to a gather and an add, which `KQuantMoeFusion.cpp` folds into the
product; the fusions carry it from there. A projection read only in column
ranges - a fused QKV or gate-up weight's parts, as views or a one-operand GLU's
halves - becomes a projection of each range's rows of the weight
(`row_offset`), read in place, so no part is copied out of the product and the
gate-up halves fuse with their GLU (`KQuantSwiGluFusion.cpp`). A
quantization of a product's whole output (a GLU's, or a projection's squared
ReLU) is done by the product itself: its optional `quantized_output`, which
the decode kernels write as they write the output - the lane group that
completes a Q8_1 block quantizes it, counting the block's values in a
per-session counter buffer - and other paths quantize after. A shared
expert's down projection added to the routes' weighted sum is made by the
weighted sum, and a per-expert output scale gathered by the routes' experts
is applied by it too. The GLU of a fused gate-up weight's routed product's
halves is one routed GLU of the weight's gate and up rows.

The row-wise ops between projections are gathered into `hip.row_program`s
(`RowProgramFusion.cpp`): values related through elementwise ops share their
rows, and an op joins the earliest program of its rows at which all it reads
is there, so work only moves earlier; a sandwich-norm block's post-norms,
residual adds, layer scale and the next norm's quantization become one launch.

An encoder's products by f16 weights - a graph without state, its rows dynamic
or at least 64 - are f16 products where their precisions allow one
(`MulMatProducts.h`; BF16 accumulation asks for more range than f16's and
takes a bf16 product, the weight narrowed to bf16, as ggml-hip computes it):
the rows are
narrowed to f16 and the product, hipBLASLt's f16 GEMM, is widened back. Those
conversions join the row programs around the product: the norm, bias or GELU
before it stores f16 rows, and the bias, GELU or residual add after it reads
the f16 product; an f16 product reshaped and narrowed again (attention's keys
and values) is the f16 product reshaped. A clamp (Gemma 4's clippable
projections clamp each product's operand and result) is a minimum and a
maximum by scalars in the same programs, and repeats of an elementwise op of
the same rows by the same values (one norm's rows clamped alike for the
query, key and value products) are computed once. Layer norms and GELU, and
widths not a multiple of 32, join a program only next to such a conversion,
directly or through a few elementwise ops (a GELU between clamps), so a
decoder's row programs are as before.

At the end of `convert-ggml-to-hip`, the scheduler inserts a read-only
`bufferization.to_buffer` for each eligible weight and a prefetch of the next dense
projection's leading weights into the last-level cache on a side stream after
each streaming op, as many as the latency-bound kernels before the projection
should take to run (`hip.prefetch`; `HIPDNN_EP_PREFETCH_SCALE` scales the
budgets, 0 turns them off); an attention in between passes the bytes its cache
streams, and over 16 MB the prefetch is dropped. The default scale is 1 on
Linux and 0 on Windows, where event recording and stream waits can cost more
than prefetching saves. Set `HIPDNN_EP_PREFETCH_SCALE=1` before launching the
process to enable prefetching on Windows.

A few rows (two to eight: a speculative step's) run the few-row kernel
(`kquantMmvqRowsKernel`): a group of lanes computes one or two output columns,
each lane a 32-value group of K at a time, and decodes each weight group once
for all the rows, whose Q8_1 groups it reads once for its columns - so the
weights stream at the memory's rate however many rows there are. Eight lanes
take a column group where K holds up to sixteen Q8 groups, a wave else. The
parts of `hip.kquant_matmul_q8_1_parts` are one launch of it, and the gate and
up projections of `hip.kquant_swiglu_q8_1` one pass that writes their GLU (two
columns a lane group for Q4_K and Q5_K, one for the formats decoded word by
word); their Q8_1 output is quantized after them.

A few tokens' routed products run expert by expert
(`kquantMulMatIdRowsKernel`; up to eight tokens, or up to sixteen while the
experts have a route each at most on average,
`hip_kquant_mul_mat_id_rows_is_supported`): the blocks of a route run when it
is its expert's first, gather all the expert's routes and decode each weight
group once for four of them at a time. An expert's matrix is read once
however many of the step's tokens chose it, where a route each reads it once a
route; a GLU's gate and up are one pass, and a weighted sum's routes go to
scratch, then `hip_kquant_moe_weighted_sum_f32` (but up to eight tokens with a
Q8_0 shared expert, whose down projection the per-route kernel makes in its
own pass). Past that MMQ takes them, over expert-sorted rows.

For a prompt, a `hip.kquant_swiglu_q8_1`'s gate and up projections are one MMQ
pass where a tile divides their rows (`hip_kquant_mmq_glu_from_q8_1`, and for
the routed experts' `hip_kquant_mmq_moe_glu`): a tile's first half of rows are
the gate's, the second the same rows of up's, and the tile writes their GLU, so
neither product is stored. The parts of `hip.kquant_matmul_q8_1_parts` share
one packing of their activation and run as one MMQ launch. A projection's F32
activation is quantized straight into MMQ's layout - for a format that reads
the Q8_1 blocks' sums, as `hip_quantize_q8_1` quantizes it - unless K has
values past its 256-value steps, which are packed from standard Q8_1 rows.

Three kernel choices follow the shape: the kernel of a `hip.token_major_gqa`
call (the matrix-core kernel in one of its instantiations, or llama.cpp's tile
kernel), the tile width of an MMQ product, and the launch of an MMVQ (decode)
product - the lanes an output column takes and the threads a workgroup holds.
Each comes from a measured per-arch table embedded in `custom_kernels_<arch>`,
resolved as GQA's and MatMulNBits' tables are - nearest measured point in
weighted log2 space, a validator that skips configs the call cannot run, a
compiled-in heuristic where the table has no usable point (`token_major_gqa`,
`kquant_mmq` and `kquant_mmvq` under `lib/Runtime/Kernels/hip/autotune`, whose
READMEs describe the sweeps that measure a new shape or arch into the table).

A view is a strided read of the nearest dense value of its chain, which GGML
measures its offset from whatever views led to it (`LayoutConversion.cpp`).
Where its dimensions step along the root's own - a plane of the routes'
products, a cache's first rows, a row's last columns, a token's row - it is a
slice of the root, split where a dimension of the view steps inside one of the
root's (the heads of a row); where its strides nest otherwise (the states a
scan packs after its rows, read as heads), a slice of the root's elements;
otherwise (windows that overlap, a transposing read) `hip.strided_gather`
copies its elements. A start or extent that varies with the request is read
off the input that carries its symbol.

For a sparse `TOP_K_MASK`, `hip.token_major_gqa` takes an optional `visible`
bound (picks times block size plus extra cells). Eligible one- and two-token
decode tiles gather only the visible keys and values.

## Checking it

| test | |
|---|---|
| `MorphizenMLIRLitTests` (lit feature `hip_ggml`) | the `ggml` dialect, `convert-ggml-to-hip` and the `ggml-to-hip-pipeline` |
| `HipepBackendUnitTest` | `hipep-backend-test`: descriptions of CPU-built graphs, the sizes their operations make one, dynamic signatures and fits |
| `ctest -L custom-kernels-gpu` (`test/runtime/custom_kernels`) | the packed-weight, Q8_1, token-major GQA, selective scan and routing kernels on a gfx1151 GPU (built with hip-ep, without `HIPDNN_EP_BUILD_GGML`) |
| `test-backend-ops -b ROCm0 -o MUL_MAT` (llama.cpp, `HIPEP_BACKEND_WAIT=1`) | an operation against ggml's CPU backend, every case compiled |

End to end, against ggml-hip in the same llama.cpp build: the same greedy
text, and `llama-perplexity --kl-divergence` (`-b` equal to `-c`: one stream)
with every split run by compiled code.

| Environment | |
|---|---|
| `HIPEP_BACKEND_LOG=1` | each split (compiled or ggml-hip, and why), each compile, and a summary |
| `GGML_HIP_HIPEP=0` | ggml-hip runs every split alone |
| `HIPEP_BACKEND_WAIT=1` | compiles on the calling thread (ggml-hip) |
| `HIPEP_BACKEND_OPS=MUL_MAT,ADD` | only these operations (bisecting) |
| `HIPEP_BACKEND_PROFILE=1` | where the time went (ggml-hip) |
| `HIPEP_BACKEND_COMPILE=0` | code from the cache only |
| `HIPEP_BACKEND_WARMUP=0` | no warm-up run of the splits not run yet at the first run |
| `HIPEP_BACKEND_DUMP=1` | each compile also keeps, beside its code, the `ggml` module it compiled (`model.ggml.mlir`), the split's description (`split.json`) and the compiler's constants manifest (`model.constants.json`); a compile that fails is kept in `<key>.refused-dump.<n>/` |
