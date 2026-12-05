/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/*
 * XDNA2 NPU prefill offload: GPU staging kernels + host-side XRT shim.
 *
 * The NPU (XDNA2, driven through XRT) computes the leading output columns of
 * large int4 prefill GEMMs while the GPU computes the remainder, splitting
 * compute across two engines that share the same DRAM. The split contract is
 * implemented by npu_matmul_split() (host shim) and executed by the three
 * staging kernels below, which translate between the EP's on-device layouts
 * and the NPU kernel's ATB tile streams (v8bfp16ebs8 blocks: 9 bytes per 8
 * values, shared f32 exponent + 8 int8 mantissas).
 *
 * Layouts are byte-identical to the gufo fork's runtime_k staging kernels
 * (verified: standalone GEMM check + probe suite, see prefill-2x/npu/ws1).
 * Fixed NPU program shape: M=4096 rows, N=1024 columns per launch, K per the
 * loaded instruction stream; larger M is handled by row-blocking, larger N by
 * column slices of 1024.
 *
 * The host shim is built into the custom-kernels library so the runtime
 * bitcode resolves it through the same JIT search generator as the hip_*
 * launchers. Without HIPDNN_EP_HAVE_XRT the shim compiles to stubs that
 * report "off" (symbols always exist: the bitcode always references them).
 */

#ifndef NPU_KERNELS_H
#define NPU_KERNELS_H

#include <stdint.h>

/* Same export convention as hip_custom_kernels.h: the symbols are exported
 * only when building the custom-kernels dll; the runtime bitcode sees plain
 * externs and resolves them through the JIT search generator. */
#ifndef NPU_KERNEL_API
#ifdef _WIN32
#if defined(HIP_CUSTOM_KERNELS_EXPORTS)
#define NPU_KERNEL_API __declspec(dllexport)
#else
#define NPU_KERNEL_API
#endif
#else
#define NPU_KERNEL_API __attribute__((visibility("default")))
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Pack a 4096 x K fp16 activation block (row stride lda elements) into the
 * ATB A stream at dst (4096*K*9/8 bytes). dst is a device buffer; the host
 * shim SDMA-copies it into the NPU-visible staging buffer afterwards. */
NPU_KERNEL_API int hip_npu_pack_a_f16(void *stream, const void *A, int lda,
                                      int K, void *dst);

/* Pack 1024 rows of an int4 block-quantized weight matrix (arrival layout:
 * Bq4 packed uint8 [N, K/2] low nibble first, scales/zeros fp16 [N, K/bs],
 * zeros may be null for symmetric) into the ATB B stream at dst
 * (1024*K*9/8 bytes). The pointers must already be offset to the slice's
 * first row. */
NPU_KERNEL_API int hip_npu_pack_b_q4(void *stream, const void *Bq4,
                                     const void *scales_f16,
                                     const void *zeros_f16, int K,
                                     int block_size, void *dst);

/* Decode a 4096 x n_cols ATB C stream into fp16 row-major output at out
 * (row stride ldc elements). src is a device buffer holding the stream after
 * the host shim SDMA-copied it out of the NPU staging buffer. */
NPU_KERNEL_API int hip_npu_decode_c(void *stream, const void *src, void *out,
                                    int ldc, int n_cols);

/* 1 when HIPDNN_EP_NPU_SLICES > 0 and the XRT context opened successfully.
 * Checked once; a failed init latches off for the process. */
NPU_KERNEL_API int hipdnn_ep_npu_enabled(void);

/* Drive the split GEMM out[:, 0:s*1024) = A @ W[slice rows]^T on the NPU and
 * out[:, s*1024:N) = A @ W[0:s*1024 rows]^T on the GPU, where s comes from
 * HIPDNN_EP_NPU_SLICES. A is fp16 [M, K], B int4 [N, K/2] with per-block
 * fp16 scales/zeros (zeros nullable), out fp16 [M, N]. Returns:
 *   -1  not handled (off, ineligible shape, or NPU unavailable); out untouched
 *    0  handled completely
 *    1  failed after partial output writes; caller must redo the full GEMM
 */
NPU_KERNEL_API int npu_matmul_split(void *stream, const void *A, const void *B,
                                    const void *scales_f16,
                                    const void *zeros_f16, void *out, int M,
                                    int N, int K, int block_size);

#ifdef __cplusplus
}
#endif

#endif /* NPU_KERNELS_H */
