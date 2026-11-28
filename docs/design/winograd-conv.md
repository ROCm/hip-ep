<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Winograd F(2x2, 3x3) fp16 convolution

With `HIPDNN_EP_ROCMLIR=1` and `HIPDNN_EP_WINOGRAD=1`, eligible fp16 3x3
convolutions run as one fused Winograd F(2x2, 3x3) kernel instead of a rocMLIR
conv kernel. The kernel is MIGraphX's `winograd_conv_f23_wmma`
(`third_party/migraphx`, MIT). It needs WMMA, so it is enabled for gfx1151 and
the gfx12 family only.

## Why a kernel per shape

The MIGraphX kernel reads every tensor extent and stride as a compile-time
constant, and its index math depends on them. hip-ep therefore builds one
kernel per convolution shape and epilogue while it compiles the model, the way
the MIGraphX JIT does, instead of shipping a few precompiled kernels:

1. `hip-winograd-conv` (first in the rocMLIR fusion passes) rewrites an eligible
   `hip.conv`, with the LeakyRelu or ReLU that alone consumes it, into
   `hip.winograd_conv`.
2. After the fusion passes, `compileWinogradKernels`
   (`lib/Compiler/WinogradKernel.cpp`) writes the kernel source for each
   distinct (shape, bias, activation): an `args.hpp` with the extents, the
   kernel template with one configuration, and the epilogue. hiprtc compiles it
   against the embedded headers, and the code object, symbol, launch
   geometry and `input_guard_bytes` (16) are stored on the op.
3. After bufferization, `hip-winograd-guard-inputs` makes sure each conv's
   input lives in a runtime memory pool (see "Guard bytes").
4. `hip.winograd_conv` lowers to `wrap_winograd_conv`. On its first call the
   runtime rewrites the constant filter into the kernel's store (C innermost:
   `T = G g` as `[4, 3, K, C]`, or the raw `g` as `[3, 3, K, C]`) and loads the
   code object, both kept in the op state. Each call then launches the conv
   kernel with (input, store, bias, output).

## Guard bytes

The kernel loads each input row of a 2x2 output tile with one 4-wide vector
load that starts at column -1, and relies on the buffer range check to read
zeros for the padding. Two of those loads cross an end of the input tensor:
row 0 of image 0, channel 0, starts 2 bytes before it, and the last row of the
last image and channel ends up to 4 bytes after it. The range check applies
to a whole load, so such a load returns 0 in every lane and the in-range
columns are lost too: unpatched, the top-left 2x2 tile of image 0 and the
bottom-right tiles of the last image come out wrong. Loading those rows per
element inside the kernel spills registers (the kernel already uses 256
VGPRs) and halves its speed.

Instead the vendored header has one local patch
(`third_party/migraphx/patches/`): `MIGRAPHX_WINOGRAD_X_GUARD_BYTES` = G
widens the input buffer descriptor by G bytes on each side and shifts every
input offset by G, so those loads stay in range and the kernel's existing
column masks zero the padding. The default 0 is the upstream behaviour; the
generated source defines G = 16 (`kWinogradInputGuardBytes`, in
`include/hip/artifact_abi.h` so the runtime can check its pool slack against
it). Because the base moves back by G and every offset forward by G, load
addresses, and so their alignment, do not depend on G; it only has to cover
the 2 and 4 byte overruns and be whole halves, so G >= 4 suffices and 16 is a
round margin. Out-of-bounds sentinel offsets still equal the end of the widened
range and read 0.

The kernel may therefore read up to 16 bytes before and after its input, so
that memory must be mapped:

- The runtime allocates every memory pool (`hipdnn_ep_pool_init`,
  `hipdnn_ep_get_pool_base`, and the Scan-body pools) with 256 bytes of slack
  before and after it (`kPoolGuard` in
  `lib/Runtime/hipdnn_ep_runtime_state.cpp`). A read that lands in a
  neighbouring pooled buffer is harmless: the kernel masks those columns.
- `compileWinogradKernels` sets `input_guard_bytes = 16` on each op.
  `hip-winograd-guard-inputs` (after `hip-promote-strided-operands`, before
  `hip-pool-allocs`) follows the input through views to the buffer that owns
  it; unless that is a `memref.alloc` in the function's entry block, it copies
  the input into a fresh alloc, which pooling turns into a pool view. That
  covers graph inputs and loop-body arguments (func arguments), graph outputs
  (`hip.alloc_output`), globals and host scratch. Convs that read the same
  input value share one device copy, unless an op between them may write
  that buffer.
- `hip-winograd-conv` only rewrites convs in the function's entry block,
  since pooling only covers that block.
- The HIP-to-LLVM lowering fails the compile when a conv with
  `input_guard_bytes > 0` has an input that is not a view of `hip.get_pool`.
- Autotuning times each candidate on an input buffer padded by 16 zeroed
  bytes on each side (`benchmarkKernel` guard bytes).

hiprtc is resolved at call time, like the HIP runtime in
`RocMlirKernelCompiler.cpp`, so it adds no load-time dependency. The headers
are embedded as byte arrays by `lib/Compiler/CMakeLists.txt`.

## Eligibility and gate

A conv qualifies when it is fp16, NCHW, rank 4 with static shapes, a 3x3 filter
that is a model constant, stride 1, dilation 1, padding 1 on every side and
group 1, in the function's entry block. It is left to rocMLIR when its input
is an upsample, transpose, reshape or slice, which the rocMLIR conv reads as a
view.

The gate is MIGraphX's NCHW fp16 heuristic (`winograd_f23_profitable`), minus
the band where hip-ep's tuned rocMLIR conv is faster: both channel counts at
least 511 with a spatial side of at most 32. That band came from timing the
Winograd kernel against hip-ep's tuned rocMLIR convs on the conv shapes of a
set of fp16 image models.

## Configuration

With `HIPDNN_EP_ROCMLIR_AUTOTUNE` set, `compileWinogradKernels` times eight of
MIGraphX's fp16 configurations for each distinct conv shape on the device and
keeps the fastest, as the MIGraphX JIT does with its 19. The candidates compile
in parallel (each hiprtc build takes about 1-2 s); each is timed as the median
of 20 launches on zero-filled buffers. Without autotuning, or without a device,
`chooseWinogradConfig` picks by shape: four waves with fold-at-end and the `T`
store by default, three output blocks with the raw filter for a narrow output
over a large image, and eight waves for large channel counts.

## Cache identity

`HIPDNN_EP_WINOGRAD` changes which convolutions run as rocMLIR kernels, so the
artifact target gets a `+winograd` suffix.

## Not covered

- fp32 Winograd (`winograd_conv_fp32.hpp`).
- A residual add or other pointwise ops after the activation: they stay
  separate ops after the `hip.winograd_conv`.
- The default (non-rocMLIR) pipeline.
