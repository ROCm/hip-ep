<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Separated Q4_0 preparation for GGML

This optional SDK feature reuses the existing Q4_0 decoder and MatMulNBits kernel. It prepares a weight once, then reuses that representation for later matrix multiplications. It does not use the first-use fusion kernel.

The matching llama.cpp bridge is required. Replacing the SDK alone does not activate this path in an unmodified caller.

## Data path

```text
First use:   GGML Q4_0 -> temporary RAW snapshot -> prepack -> original weight allocation
                                                                    B + S
                                                                      |
                                             existing MatMulNBits <---+

Later uses:  original allocation B + S -> existing MatMulNBits
```

For `G = N*K/32`, Q4_0 occupies `18*G` bytes. The prepared allocation contains `16*G` bytes of adjacent-K U4 payload followed by `2*G` bytes of FP16 scales. The zero point is the implicit integer 8. The converter preserves scale bits, including negative scales.

The first call copies RAW bytes to separate temporary storage before writing B/S. This prevents a workgroup from overwriting another workgroup's unread source. The temporary snapshot is released after completion. The original allocation remains caller-owned.

GGML F32 activations are cast to FP16, and FP16 results are cast back to F32. FP16 input/output rounding differs from a fully F32 computation, even where the kernel accumulates in FP32. Cast workspace is shared by the weight-buffer registry and grows during graph preparation when required. Repeated calls within the prepared shape bounds do not allocate in the new owner path. Existing allocations inside the ordinary kernel wrapper are unchanged.

## Supported boundary

- Dense Q4_0 `MUL_MAT`, K divisible by 32, one matrix per operand, F16/F32 A and Y where the upstream backend accepts the operation.
- Qualified device selection is currently `gfx1151`; other devices retain the existing GGML path.
- Complete original-graph reader checks run before scheduler copies replace sources. Aliases, GET_ROWS, unsupported readers and cross-device readers keep the weight RAW.
- A newly unsupported reader of an already prepared allocation is rejected. Prepared bytes must never fall through to an unadapted Q4_0 reader.
- Full reload, buffer clear/free and model lifetime changes invalidate the cache. Increasing M for the same weight lifetime grows shared cast workspace without decoding the weight again.
- Other quantization formats retain their existing routes. This component does not add Q4_K/Q2_K decoding.

## Build and SDK compatibility

The normal GGML SDK build enables `HIPDNN_EP_GGML_Q40_SEPARATED` when the `custom_kernels_gfx11-generic` target is present. It links the decoder and host binding into the existing `hipep_backend` library. The additive declarations are in `hipep_backend.h`, and its installed CMake package advertises `hipep_backend_Q40_SEPARATED`. The original backend ABI remains 7; the optional Q4_0 interface has its own version. Existing SDK packaging can use the same library, header and CMake package paths.

For incremental development against an existing matching SDK, a standalone optional library can also be built:

```sh
cmake -S lib/HipepBackend/q40 -B q40-build \
  -DHIP_PATH=/path/to/rocm \
  -DHIPEP_Q40_SDK_ROOT=/path/to/hipep-sdk \
  -DCMAKE_INSTALL_PREFIX=/path/to/hipep-sdk \
  -DCMAKE_BUILD_TYPE=Release
cmake --build q40-build
cmake --install q40-build
```

Use a configured MSVC environment on Windows. The existing SDK must contain the gfx11 generic kernel library and its import library. This diagnostic build installs the additive header and a separate `hipep_q40` library/package, so the base compiler/backend and ordinary kernel binaries can be reused. Normal SDK builds embed the same sources in `hipep_backend` and do not need the standalone library.

The patched caller enables the bridge when the existing backend package advertises Q4_0 support, or when the standalone diagnostic component is installed under that same SDK prefix. With an older SDK it keeps the original path. The caller source and SDK package must both contain the matching changes.

`HIPEP_BACKEND_LOG=1` records `hipep_q40 route=separated`, the shape, preparation count and first reuse. A model labelled Q4_K is not evidence that the Q4_0 path ran.

## Validation

`tests/ggml_binding_test.cpp` uses the real GGML scheduler, allocation callbacks and HIP backend. CPU references come from GGML's own Q4_0 quantizer/dequantizer. It checks two users of one weight, changed activations, M growth, shared weight-buffer lifetimes, exact prepared B/S, reload and unsafe-reader behavior. It contains no independent performance timer.

Build the matching GGML/llama libraries, install their CMake package, then configure `tests` with `hipep_backend_DIR`, `ggml_DIR` (and `hipep_q40_DIR` for a standalone diagnostic build) and `HIPEP_Q40_LLAMA_SOURCE`. GPU execution is a separate step; compilation does not establish correctness or model performance.
