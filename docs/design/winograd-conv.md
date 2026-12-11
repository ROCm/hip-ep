<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Winograd convolutions through AMDMLSS

[AMDMLSS](https://github.com/amd/AMDMLSS) ships hand-written Winograd
convolution kernels for RDNA GPUs and, for a convolution and a GPU, returns a
code object with the description of its kernel arguments. hip-ep can run 3x3
`hip.conv` ops on these kernels instead of its HIP convolution kernel. The
compiler selects the kernel and embeds its code object in the model; the
runtime only launches it.

```mermaid
flowchart LR
    conv[hip.conv 3x3] -->|hip-convert-conv-to-winograd + AMDMLSS| wino[hip.winograd_conv]
    wino -->|convert-hip-to-llvm| call[wrap_launch_code_object]
    call --> launch[launch_code_object]
```

## Enabling it

The pass needs AMDMLSS at compile time, so it is a build option, and the EP
runs it only on request:

| Setting | Effect |
|---|---|
| `-DHIPDNN_EP_ENABLE_AMDMLSS=ON -DAMDMLSS_ROOT=<prefix>` | Build the pass against AMDMLSS (`find_package(amdmlss CONFIG)`). Needs the real runtime. |
| `HIPDNN_EP_WINOGRAD=1` | Run `hip-convert-conv-to-winograd` in the ONNX-to-HIP compile. In a build without AMDMLSS the compile fails. |

Build AMDMLSS against the same ROCm SDK as hip-ep (the TheRock SDK that
`cmake/deps.cmake` resolves), so that the compiler process loads one HIP
runtime.

The pass loads `libamdmlss.so` on first use; nothing links it. `libamdmlss.so`
needs HIP, and HIP's comgr needs the SDK's `libLLVM.so`. A program that links
those while it links LLVM statically exports its own LLVM symbols, and
`libLLVM.so` binds to them, so both run the same static destructors at exit
(a double free in the rocMLIR unit tests). Loading AMDMLSS keeps `libLLVM.so`
out of every link, and out of every process that never runs the pass.

A Linux AMDMLSS install does not carry its own dependencies. The pass first
loads the SDK's HIP, unless the process already has a HIP runtime, so that
`libamdmlss.so`'s dependency on HIP resolves to that runtime. It then loads
`libamdmlss.so` from beside the library that holds the pass (an install), or
else from the AMDMLSS install the build was configured with (build-tree
tools). DXC's `libdxcompiler.so` and `libdxil.so` must sit beside
`libamdmlss.so`, whose `$ORIGIN` RUNPATH finds them. `cmake --install` copies
the three libraries into the install `lib/` directory. When AMDMLSS cannot be
loaded, the pass fails with the loader's reasons.

With `HIPDNN_EP_WINOGRAD=1` the target string that the model cache records
(`rocMlirArtifactTarget`) gains `+winograd=<gfx>+cu=<n>`: the embedded code
object is linked for one GPU, and AMDMLSS sizes the grid from the device's
compute-unit count. A cached artifact built without the switch, or for another
GPU, is refused.

## The pass

`hip-convert-conv-to-winograd` (`func.func`, option `arch`; empty selects the
GPU of this machine) runs on tensor IR after the ONNX-to-HIP head, where
`hip-fold-batchnorm` has folded batch norms into the convolution weights and
bias. In the rocMLIR arm it runs in the head before the fusion, so the rocMLIR
anchors do not claim those convolutions.

It offers AMDMLSS each `hip.conv` with:

- rank-4 NCHW operands of static shape and one element type, f32 or f16;
- a 3x3 filter, unit strides and dilations, and one group.

For each one it asks AMDMLSS (`mlssGetBinaries`, kind
`MLSS_BINARY_KIND_HSA_NON_RELOCATABLE`) for the Rage, Fury and Base Winograd
backends in turn, the order AMDMLSS itself tries, and takes the first binary
that:

- is an HSA ET_DYN code object, which `hipModuleLoadData` loads, built for
  exactly the target processor according to its ELF header. For some
  backends and GPUs AMDMLSS returns code for another processor or with no
  processor, which the HIP runtime would refuse at the first launch;
- has a 1-D grid and block and no dynamic shared memory;
- has an argument descriptor whose every entry is an immediate, a null
  pointer, the pointer of the input, the weights, the bias or the output, or
  a scratch buffer of static size (the Base kernel's synchronization counters
  and f32 accumulators for f16 data), which may need zeros before each launch.

AMDMLSS decides which shapes, data types and GPUs it supports, so a
convolution it declines stays a `hip.conv`. Convolutions of one shape query
AMDMLSS once per pass run.

On gfx1151, AMDMLSS links the Base backend's code for the target processor, so
Base kernels are taken for f32 and f16. Rage declines these problems, and Fury
returns f16 code objects whose ELF header names no processor (code object ABI
version 0, no `amdhsa.target`), which the HIP runtime cannot load; those
convolutions fall through to Base.

The pass packs the descriptor the way the HSA kernel argument segment lays it
out: arguments in order, each aligned to its own size, immediates in
little-endian, null pointers as zero. The op keeps the buffer and the byte
offset of each operand's pointer slot. Each scratch buffer becomes a
`tensor.empty` of `i8` of its size, an extra `outs` operand after the output,
so it bufferizes and pools like any transient. AMDMLSS asks for 256-byte
alignment at most, which the pool gives.

## `hip.winograd_conv`

```mlir
%y:3 = hip.winograd_conv(%ctx) ins(%x, %w, %b : tensor<1x64x56x56xf16>,
                                   tensor<64x64x3x3xf16>, tensor<64xf16>)
                               outs(%o, %sync, %acc : tensor<1x64x56x56xf16>,
                                    tensor<80xi8>, tensor<802816xi8>)
     {code_object = "\7FELF...", kernel_name = "main", grid_size = 20 : i64,
      block_size = 256 : i64, kernargs = array<i8: 1, 0, 0, 0, 64, ...>,
      pointer_offsets = array<i64: 32, 40, 88, 48, 208, 216>,
      scratch_zero_init = array<i1: true, true>}
     : tensor<1x64x56x56xf16>, tensor<80xi8>, tensor<802816xi8>
```

A DPS op like `hip.conv`: it bufferizes, pools and takes an output allocation
like any other. `pointer_offsets` lists the input, weights, bias (when present),
output and scratch slots; the verifier checks that each is an 8-byte slot inside
`kernargs`, that each scratch operand is a static 1-D `i8` buffer, and that
`scratch_zero_init` has one entry per scratch operand.

## Lowering and runtime

`convert-hip-to-llvm` copies `kernargs` from a module constant into an 8-byte
aligned stack buffer, stores the operand pointers at their offsets, and calls
`wrap_launch_code_object(state, code_object, func_name, block_size,
grid_size, kernargs, size, zero_buffers, zero_bytes, num_zero)` with the
scratch buffers marked in `scratch_zero_init` and their sizes (see
[compiler-runtime-contract.md](compiler-runtime-contract.md#pre-compiled-code-object-dispatch)).
Code objects are module constants named by content, so convolutions that
selected the same kernel share one copy and one loaded module.

`wrap_launch_code_object` is a C-ABI entry over the runtime's
`launch_code_object`, which `wrap_rocmlir` also uses: it loads and caches the
module per code object and launches on the session stream with the packed
buffer. A failure sets the device error flag.

## Tests

- `test/lit/Dialect/hip-convert-conv-to-winograd.mlir` (`REQUIRES: amdmlss`):
  selection, packing and the convolutions that are not offered.
- `test/lit/Dialect/hip-convert-conv-to-winograd-unavailable.mlir`: the pass
  fails in a build without AMDMLSS.
- `test/lit/Dialect/hip-winograd-conv-invalid.mlir`: the verifier.
- `test/lit/Conversion/hip-to-llvm/test_winograd_conv.mlir`: the lowering.
- `test/numeric/tests/test_conv_winograd.py`: GPU-vs-CPU results with
  `HIPDNN_EP_WINOGRAD=1`.
