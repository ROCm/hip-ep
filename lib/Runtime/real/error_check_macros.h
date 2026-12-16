/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPDNN_EP_ERROR_CHECK_MACROS_H
#define HIPDNN_EP_ERROR_CHECK_MACROS_H

#include <cstdio>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

//===----------------------------------------------------------------------===//
// Error Checking Macros with Goto Cleanup Pattern
//===----------------------------------------------------------------------===//
//
// These macros provide unified error checking for GPU library calls with
// goto-based cleanup. They replace the CHECK macros that return directly,
// allowing proper resource cleanup on error paths.
//
//===----------------------------------------------------------------------===//

#define HIP_CHECK_GOTO(expr, label)                                            \
  do {                                                                         \
    hipError_t error = static_cast<hipError_t>(expr);                          \
    if (error != hipSuccess) {                                                 \
      fprintf(stderr, "HIP error: %s failed at %s:%d: %s\n", #expr, __FILE__,  \
              __LINE__, hipGetErrorString(error));                             \
      result = -1;                                                             \
      goto label;                                                              \
    }                                                                          \
  } while (0)

#define HIPBLAS_CHECK_GOTO(expr, label)                                        \
  do {                                                                         \
    hipblasStatus_t status = (expr);                                           \
    if (status != HIPBLAS_STATUS_SUCCESS) {                                    \
      fprintf(stderr, "hipBLAS error: %s failed at %s:%d (status=%d)\n",       \
              #expr, __FILE__, __LINE__, status);                              \
      result = -1;                                                             \
      goto label;                                                              \
    }                                                                          \
  } while (0)

// Explains a hipblasLtMatmul failure after the algorithm heuristic found no
// algorithm and the call ran with hipBLASLt's default algorithm (algo=nullptr).
// A plain "hipBLAS error ... status=3" does not say that the call ran without
// an algorithm. Finding no algorithm only means that no kernel matched this
// problem shape; that is normal on GPUs with complete Tensile data (see the
// gfx1151 note in matmul.cpp), so it is not evidence about the whole GPU. The
// message therefore states only what is known. A hint about missing kernels is
// added only for statuses that can mean "no usable kernel" (INVALID_VALUE,
// NOT_SUPPORTED, ARCH_MISMATCH), not for e.g. ALLOC_FAILED or EXECUTION_FAILED.
// Only reports; the caller still fails the op.
static inline void hipep_report_default_algo_failure(const char *op,
                                                     long long M, long long N,
                                                     long long K, int status) {
  const bool kernel_missing_possible = status == HIPBLAS_STATUS_INVALID_VALUE ||
                                       status == HIPBLAS_STATUS_NOT_SUPPORTED ||
                                       status == HIPBLAS_STATUS_ARCH_MISMATCH;
  const char *hint =
      kernel_missing_possible
          ? " hipBLASLt very likely has no kernel that fits this problem. If "
            "its kernel data for this GPU could not be loaded, an earlier "
            "'rocblaslt error' line says so, for example 'Cannot read ... "
            "TensileLibrary_lazy_<gfx>.dat'."
          : "";
  fprintf(stderr,
          "%s: hipblasLtMatmul with hipBLASLt's default algorithm failed "
          "(status=%d) for M=%lld N=%lld K=%lld; the algorithm heuristic had "
          "found no algorithm for this problem.%s\n",
          op, status, M, N, K, hint);
}

// Best-effort cleanup: re-export from shared header for convenience.
#include "../hip_cleanup.h"

#endif // HIPDNN_EP_ERROR_CHECK_MACROS_H
