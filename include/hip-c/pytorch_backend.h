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
 * Every tensor is contiguous (row-major). A size that is dynamic is -1, and a
 * stride that depends on a dynamic size is -1. run_graph's buffers must have
 * exactly these dtypes, sizes and layout; an executable with dynamic sizes is
 * run with run_graph_shaped instead.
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

/*
 * Dynamic sizes. A graph exported with torch.export symbolic dimensions is
 * compiled once and runs for every size in the exported ranges. It stays
 * valid only for inputs that satisfy the export's constraints (the same
 * symbol is the same size everywhere, within its [min, max]); the calls below
 * check them before every run.
 */

/* Nonzero if any input or output size is dynamic. run_graph then fails with
 * HIPEP_PYTORCH_INVALID_ARGUMENT. */
HIPEP_PYTORCH_API uint32_t
hipep_pytorch_is_dynamic(const hipep_pytorch_executable *executable);

/* The graph's shape symbols (e.g. "s0") and their inclusive ranges. The name
 * lives with the executable. */
HIPEP_PYTORCH_API uint32_t
hipep_pytorch_symbol_count(const hipep_pytorch_executable *executable);

HIPEP_PYTORCH_API int32_t hipep_pytorch_get_symbol(
    const hipep_pytorch_executable *executable, uint32_t index,
    const char **name, int64_t *min, int64_t *max);

/*
 * Compute the output sizes for concrete input sizes. input_sizes holds the
 * sizes of every input, concatenated in input order (input_size_count is the
 * sum of the input ranks); output_sizes receives the sizes of every output
 * the same way. Works for static executables too. Sizes that violate the
 * compiled signature return HIPEP_PYTORCH_INVALID_ARGUMENT.
 */
HIPEP_PYTORCH_API int32_t hipep_pytorch_output_shapes(
    const hipep_pytorch_executable *executable, const int64_t *input_sizes,
    size_t input_size_count, int64_t *output_sizes, size_t output_size_count);

/*
 * Like run_graph, for buffers with the concrete sizes given in input_sizes
 * (layout as in output_shapes). Output buffers must have the sizes
 * output_shapes reports. A graph that produces another output size fails
 * with HIPEP_PYTORCH_ERROR instead of writing to the buffers.
 */
HIPEP_PYTORCH_API int32_t hipep_pytorch_run_graph_shaped(
    hipep_pytorch_executable *executable, void *const *inputs,
    uint32_t input_count, const int64_t *input_sizes, size_t input_size_count,
    void *const *outputs, uint32_t output_count, void *stream);

/*
 * FP16 paged causal self-attention, outside any compiled graph. The new keys
 * and values are appended to the caches in place and every query token
 * attends to its request's history. A call is additive within ABI 3.
 *
 * Shapes (T = num_tokens, B = batch; row-major, contiguous, all on the
 * current HIP device):
 *   query, output       [T, num_heads, head_size]
 *   key, value          [T, num_kv_heads, head_size]
 *   key_cache, value_cache [num_blocks, block_size, num_kv_heads, head_size]
 *   query_start         int32 [B + 1], cumulative, starts at 0 and ends at T
 *   past_lengths        int32 [B], the cached length before this call
 *   block_table         int32 [B, max_blocks], physical block of each page
 * query, key, value, caches and output need 16-byte alignment, the metadata
 * 4 bytes. The caches, output and workspace must not overlap each other or
 * the inputs. The caller owns page allocation: a block that receives new
 * tokens has one writer, and no token reads a block another request writes.
 *
 * num_heads must be a multiple of num_kv_heads. The kernel decides which
 * head sizes and head ratios it supports; workspace_size reports one it does
 * not as UNSUPPORTED.
 * scale 0 selects 1 / sqrt(head_size); a positive finite scale is used
 * as given. T = 0 is a no-op that needs no storage.
 *
 * struct_size is sizeof the structure as the caller compiled it. A larger
 * structure from a newer caller is accepted and its extra fields ignored.
 */
typedef struct hipep_pytorch_paged_attention_desc {
  uint32_t struct_size;
  uint32_t dtype; /* HIPEP_PYTORCH_FLOAT16 only. */
  const void *query;
  const void *key;
  const void *value;
  void *key_cache;
  void *value_cache;
  const int32_t *query_start;
  const int32_t *past_lengths;
  const int32_t *block_table;
  void *output;
  int64_t num_tokens;
  int64_t batch;
  int64_t num_heads;
  int64_t num_kv_heads;
  int64_t head_size;
  int64_t num_blocks;
  int64_t block_size;
  int64_t max_blocks;
  float scale;
} hipep_pytorch_paged_attention_desc;

/*
 * Device workspace bytes the call needs for desc. It depends only on the
 * shapes, never on pointers or metadata values, and loads the per-arch kernel
 * library of the current device. Returns HIPEP_PYTORCH_UNSUPPORTED for a
 * geometry the kernel does not support, or when that library is not found
 * beside hipep_pytorch.
 */
HIPEP_PYTORCH_API int32_t hipep_pytorch_paged_attention_workspace_size(
    const hipep_pytorch_paged_attention_desc *desc, size_t *bytes);

/*
 * Submit the attention on stream (null selects the default stream) and return
 * without waiting for the GPU. workspace is device memory of at least
 * workspace_size bytes, 256-byte aligned, and stays untouched until the
 * stream has finished the call. device_status is a caller-owned device int32
 * that must start at zero. The kernel checks the metadata on the device
 * before it writes anything: on a bad cumulative length, past length, block
 * id or table size it writes no cache or output element and latches a nonzero
 * code (hip_paged_attention_device_status_t in hip_custom_kernels.h) into
 * device_status. The word is sticky: once nonzero, later calls that share it
 * write nothing, so read it after the stream has completed. The first call
 * of a geometry may synchronize the stream once; a metadata error found
 * then is also reported as HIPEP_PYTORCH_ERROR.
 * Arguments that can be checked on the host return INVALID_ARGUMENT or
 * UNSUPPORTED and leave all memory untouched.
 */
HIPEP_PYTORCH_API int32_t hipep_pytorch_paged_attention(
    const hipep_pytorch_paged_attention_desc *desc, void *workspace,
    size_t workspace_bytes, int32_t *device_status, void *stream);

/* Release the executable after all active host calls have returned. */
HIPEP_PYTORCH_API void
hipep_pytorch_release_graph(hipep_pytorch_executable *executable);

/* Return a thread-local diagnostic valid until the next operation. */
HIPEP_PYTORCH_API const char *hipep_pytorch_last_error(void);

#ifdef __cplusplus
}
#endif
#endif
