/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Vendor-off shim (lib/Runtime/real/vendor_blas_stub.cpp): compile and link it
// against the official hipBLASLt headers, without a BLAS/HIP library or a GPU,
// and check that every entry point the runtime calls reports NOT_SUPPORTED.
#include <hipblaslt/hipblaslt-ext.hpp>

#include <cstdio>
#include <string>
#include <vector>

int main() {
  int failures = 0;
  auto expectUnsupported = [&](hipblasStatus_t status, const char *name) {
    if (status != HIPBLAS_STATUS_NOT_SUPPORTED) {
      std::fprintf(stderr, "%s returned %d instead of NOT_SUPPORTED\n", name,
                   static_cast<int>(status));
      ++failures;
    }
  };

  hipblasLtHandle_t handle = nullptr;
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t layout = nullptr;
  hipblasLtMatmulPreference_t pref = nullptr;
  hipblasLtMatmulAlgo_t algo{};
  hipblasLtMatmulHeuristicResult_t result{};
  int count = 0;
  expectUnsupported(hipblasLtCreate(&handle), "create");
  expectUnsupported(hipblasLtDestroy(handle), "destroy");
  expectUnsupported(
      hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F),
      "desc create");
  expectUnsupported(hipblasLtMatmulDescDestroy(desc), "desc destroy");
  expectUnsupported(hipblasLtMatmulDescSetAttribute(
                        desc, HIPBLASLT_MATMUL_DESC_TRANSA, nullptr, 0),
                    "desc attribute");
  expectUnsupported(hipblasLtMatrixLayoutCreate(&layout, HIP_R_32F, 1, 1, 1),
                    "layout create");
  expectUnsupported(hipblasLtMatrixLayoutDestroy(layout), "layout destroy");
  expectUnsupported(
      hipblasLtMatrixLayoutSetAttribute(
          layout, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, nullptr, 0),
      "layout attribute");
  expectUnsupported(hipblasLtMatmulPreferenceCreate(&pref),
                    "preference create");
  expectUnsupported(hipblasLtMatmulPreferenceDestroy(pref),
                    "preference destroy");
  expectUnsupported(
      hipblasLtMatmulPreferenceSetAttribute(
          pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, nullptr, 0),
      "preference attribute");
  expectUnsupported(hipblasLtMatmulAlgoGetHeuristic(handle, desc, layout,
                                                    layout, layout, layout,
                                                    pref, 1, &result, &count),
                    "heuristic");
  expectUnsupported(hipblasLtMatmul(handle, desc, nullptr, nullptr, layout,
                                    nullptr, layout, nullptr, nullptr, layout,
                                    nullptr, layout, &algo, nullptr, 0,
                                    nullptr),
                    "matmul");

  std::vector<hipblasLtMatmulHeuristicResult_t> results(2);
  expectUnsupported(hipblaslt_ext::getAllAlgos(
                        handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                        HIPBLAS_OP_N, HIPBLAS_OP_N, HIP_R_32F, HIP_R_32F,
                        HIP_R_32F, HIP_R_32F, HIPBLAS_COMPUTE_32F, results),
                    "getAllAlgos");
  size_t workspace = 123;
  expectUnsupported(hipblaslt_ext::matmulIsAlgoSupported(
                        handle, desc, nullptr, layout, layout, nullptr, layout,
                        layout, algo, workspace),
                    "matmulIsAlgoSupported");
  std::vector<int> indices{1, 2};
  std::vector<hipblasLtMatmulHeuristicResult_t> fromIndex(2);
  expectUnsupported(
      hipblaslt_ext::getAlgosFromIndex(handle, indices, fromIndex),
      "getAlgosFromIndex");
  if (hipblaslt_ext::getIndexFromAlgo(algo) != -1) {
    std::fprintf(stderr, "getIndexFromAlgo returned a valid index\n");
    ++failures;
  }
  if (!hipblaslt_ext::getKernelNameFromAlgo(handle, algo).empty()) {
    std::fprintf(stderr, "getKernelNameFromAlgo named a kernel\n");
    ++failures;
  }
  if (!results.empty() || !fromIndex.empty() || workspace != 0) {
    std::fprintf(stderr, "Extension stubs did not clear their outputs\n");
    ++failures;
  }
  return failures ? 1 : 0;
}
