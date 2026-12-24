/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_C_PYTORCH_BACKEND_H
#define HIP_C_PYTORCH_BACKEND_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(HIPEP_PYTORCH_BUILD)
#define HIPEP_PYTORCH_API __declspec(dllexport)
#elif defined(_WIN32)
#define HIPEP_PYTORCH_API __declspec(dllimport)
#else
#define HIPEP_PYTORCH_API __attribute__((visibility("default")))
#endif

/* Matches the "schema" of the capabilities document; bump both together. */
#define HIPEP_PYTORCH_ABI_VERSION 3u

enum hipep_pytorch_status {
  HIPEP_PYTORCH_OK = 0,
  HIPEP_PYTORCH_UNSUPPORTED = 1,
  HIPEP_PYTORCH_INVALID_ARGUMENT = 2,
  HIPEP_PYTORCH_ERROR = 3,
};

enum hipep_pytorch_dtype {
  HIPEP_PYTORCH_FLOAT32 = 1,
  HIPEP_PYTORCH_FLOAT16 = 2,
  HIPEP_PYTORCH_INT64 = 3,
  HIPEP_PYTORCH_INT32 = 4,
  HIPEP_PYTORCH_BOOL = 5,
  HIPEP_PYTORCH_BFLOAT16 = 6,
};

typedef struct hipep_pytorch_tensor_desc {
  uint32_t dtype;
  uint32_t rank;
  const int64_t *sizes;
  const int64_t *strides; /* In elements. */
} hipep_pytorch_tensor_desc;

typedef struct hipep_pytorch_executable hipep_pytorch_executable;

HIPEP_PYTORCH_API uint32_t hipep_pytorch_abi_version(void);

/*
 * Return process-lifetime UTF-8 frontend capabilities JSON, or NULL on
 * error. A listed lowering may support only a subset of operand types,
 * shapes or attributes. The keep_whole list is the import policy.
 */
HIPEP_PYTORCH_API const char *hipep_pytorch_capabilities_json(void);

/*
 * Compile UTF-8 textual Torch MLIR from torch-mlir (or tensor HIP MLIR). Input
 * order is the entry function's argument order. The caller retains ownership
 * of the source buffer. On success, out receives an owned executable.
 * Malformed MLIR returns HIPEP_PYTORCH_INVALID_ARGUMENT; a graph the frontend
 * cannot lower or compile returns HIPEP_PYTORCH_UNSUPPORTED.
 *
 * options_json is NULL, empty or a JSON object with fields of
 * schemas/compilation_options.fbs. Only opt_level (0 to 3, default 2) and
 * verbose are supported. Malformed JSON, an unknown field, another setting or
 * a value out of range returns HIPEP_PYTORCH_INVALID_ARGUMENT.
 */
HIPEP_PYTORCH_API int32_t hipep_pytorch_compile_mlir(
    const char *data, size_t size, int32_t device, const char *options_json,
    hipep_pytorch_executable **out);

/* Return the number of graph inputs or outputs, 0 for a NULL executable. */
HIPEP_PYTORCH_API uint32_t
hipep_pytorch_input_count(const hipep_pytorch_executable *executable);
HIPEP_PYTORCH_API uint32_t
hipep_pytorch_output_count(const hipep_pytorch_executable *executable);

/*
 * Return the compiled input or output descriptor. Indices follow the entry
 * function's arguments and results; its arrays live with the executable.
 * Every tensor is contiguous (row-major) with static sizes. run_graph's
 * buffers must have exactly these dtypes, sizes and layout.
 */
HIPEP_PYTORCH_API int32_t
hipep_pytorch_get_input_desc(const hipep_pytorch_executable *executable,
                             uint32_t index, hipep_pytorch_tensor_desc *out);

HIPEP_PYTORCH_API int32_t
hipep_pytorch_get_output_desc(const hipep_pytorch_executable *executable,
                              uint32_t index, hipep_pytorch_tensor_desc *out);

/*
 * Bind caller-owned GPU buffers in graph input/output order. Buffers must
 * match their compiled descriptors. Output buffers must not overlap each
 * other. An output may alias an input; it is computed into an internal
 * staging buffer and copied back.
 * A null stream selects the HIP default stream. The graph synchronizes the
 * supplied stream before a successful return.
 */
HIPEP_PYTORCH_API int32_t hipep_pytorch_run_graph(
    hipep_pytorch_executable *executable, void *const *inputs,
    uint32_t input_count, void *const *outputs, uint32_t output_count,
    void *stream);

/* Release the executable after all active host calls have returned. */
HIPEP_PYTORCH_API void
hipep_pytorch_release_graph(hipep_pytorch_executable *executable);

/* Return a thread-local diagnostic valid until the next operation. */
HIPEP_PYTORCH_API const char *hipep_pytorch_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
