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
// A plain "hipBLAS error ... status=3" does not say why. The usual cause is a
// hipBLASLt whose library directory has no Tensile data for this GPU (for
// example Ubuntu's libhipblaslt1 on gfx1150): hipBLASLt then logs "rocblaslt
// error: Cannot read .../TensileLibrary_lazy_<gfx>.dat" earlier in the log.
// Only reports; the caller still fails the op.
static inline void hipep_report_default_algo_failure(const char *op,
                                                     long long M, long long N,
                                                     long long K, int status) {
  fprintf(stderr,
          "%s: hipblasLtMatmul with hipBLASLt's default algorithm failed "
          "(status=%d) for M=%lld N=%lld K=%lld, after the heuristic found no "
          "algorithm. hipBLASLt probably has no kernels for this GPU: look "
          "above for 'rocblaslt error: Cannot read ... "
          "TensileLibrary_lazy_<gfx>.dat', and use a hipBLASLt built for this "
          "GPU (its hipblaslt/library directory must have that file).\n",
          op, status, M, N, K);
}

// Best-effort cleanup: re-export from shared header for convenience.
#include "../hip_cleanup.h"

#endif // HIPDNN_EP_ERROR_CHECK_MACROS_H
