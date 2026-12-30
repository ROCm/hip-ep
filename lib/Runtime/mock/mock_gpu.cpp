/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/elementwise_abi.h"
#include "hipdnn_ep_runtime.h"
#include "runtime_types.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
// On Windows with static CRT, each DLL has its own stdout
// Use OutputDebugString so output appears in DebugView/debugger
// and fprintf(stderr) to try to reach the parent process
#define MOCK_PRINT(...)                                                        \
  do {                                                                         \
    char buf[512];                                                             \
    snprintf(buf, sizeof(buf), __VA_ARGS__);                                   \
    OutputDebugStringA(buf);                                                   \
    fprintf(stderr, "%s", buf);                                                \
    fflush(stderr);                                                            \
  } while (0)
#else
#define MOCK_PRINT(...)                                                        \
  do {                                                                         \
    printf(__VA_ARGS__);                                                       \
    fflush(stdout);                                                            \
  } while (0)
#endif

// Mock type definitions are now in mock_types.h (included via runtime_types.h)
// No need to redefine them here

// Comprehensive mock implementations for all GPU functions
// Prints all operations for debugging and verification

// Mock HIP device functions
extern "C" hipError_t hipGetDeviceCount(int *count) {
  MOCK_PRINT("[MOCK] hipGetDeviceCount\n");
  *count = 1; // Pretend we have one device
  return hipSuccess;
}

extern "C" hipError_t hipSetDevice(int device) {
  MOCK_PRINT("[MOCK] hipSetDevice(%d)\n", device);
  return hipSuccess;
}

extern "C" hipError_t hipGetDevice(int *device) {
  MOCK_PRINT("[MOCK] hipGetDevice\n");
  *device = 0;
  return hipSuccess;
}

extern "C" hipError_t hipGetDeviceProperties(hipDeviceProp_t *prop,
                                             int device) {
  MOCK_PRINT("[MOCK] hipGetDeviceProperties(device=%d)\n", device);
  if (prop) {
    strncpy(prop->name, "Mock GPU Device", sizeof(prop->name));
    strncpy(prop->gcnArchName, "gfx1100", sizeof(prop->gcnArchName));
    prop->integrated = 0;
  }
  return hipSuccess;
}

// Mock HIP stream functions (non-static so test can link against them)
extern "C" hipError_t hipStreamCreate(hipStream_t *stream) {
  *stream = malloc(sizeof(void *)); // Fake handle
  MOCK_PRINT("[MOCK] hipStreamCreate() -> %p\n", *stream);
  return hipSuccess;
}

extern "C" hipError_t hipStreamCreateWithFlags(hipStream_t *stream,
                                               unsigned int) {
  return hipStreamCreate(stream);
}

extern "C" hipError_t hipStreamDestroy(hipStream_t stream) {
  MOCK_PRINT("[MOCK] hipStreamDestroy(%p)\n", stream);
  free(stream);
  return hipSuccess;
}

extern "C" hipError_t hipStreamSynchronize(hipStream_t stream) {
  MOCK_PRINT("[MOCK] hipStreamSynchronize(%p)\n", stream);
  return hipSuccess;
}
extern "C" hipError_t hipDeviceSynchronize() {
  MOCK_PRINT("[MOCK] hipDeviceSynchronize()\n");
  return hipSuccess;
}

extern "C" hipError_t hipEventCreate(hipEvent_t *event) {
  *event = malloc(sizeof(void *));
  return hipSuccess;
}

extern "C" hipError_t hipEventCreateWithFlags(hipEvent_t *event,
                                              unsigned int flags) {
  (void)flags;
  *event = malloc(sizeof(void *));
  return hipSuccess;
}

extern "C" hipError_t hipEventDestroy(hipEvent_t event) {
  free(event);
  return hipSuccess;
}

extern "C" hipError_t hipEventRecord(hipEvent_t event, hipStream_t stream) {
  (void)event;
  (void)stream;
  return hipSuccess;
}

extern "C" hipError_t hipEventSynchronize(hipEvent_t event) {
  (void)event;
  return hipSuccess;
}

extern "C" hipError_t hipEventQuery(hipEvent_t event) {
  (void)event;
  return hipSuccess;
}

extern "C" hipError_t hipEventElapsedTime(float *ms, hipEvent_t start,
                                          hipEvent_t stop) {
  (void)start;
  (void)stop;
  *ms = 0.0f;
  return hipSuccess;
}

// Mock hipHostGetDevicePointer: in real HIP this returns the device-mapped
// address corresponding to a hipHostMallocMapped host pointer. The mock
// allocator returns plain malloc, which is already host-addressable; just
// aliasing the same pointer is sufficient for the runtime drivers that
// expect a "device" pointer to write into and a host pointer to read from.
extern "C" hipError_t hipHostGetDevicePointer(void **devPtr, void *hstPtr,
                                              unsigned int flags) {
  (void)flags;
  *devPtr = hstPtr;
  return hipSuccess;
}

extern "C" const char *hipGetErrorString(hipError_t error) {
  (void)error;
  return "mock_error";
}

// No mock call ever fails, so the last-error slot is always clear. Runtime
// code still reads it to keep launch-status attribution honest on real HIP.
extern "C" hipError_t hipGetLastError() { return hipSuccess; }

// Mock HIP memory functions (non-static for cross-module linking)
extern "C" hipError_t hipMalloc(void **ptr, size_t size) {
  *ptr = malloc(size);
  MOCK_PRINT("[MOCK] hipMalloc(%zu bytes) -> %p\n", size, *ptr);
  return *ptr ? hipSuccess : -1;
}

extern "C" hipError_t hipFree(void *ptr) {
  MOCK_PRINT("[MOCK] hipFree(%p)\n", ptr);
  free(ptr);
  return hipSuccess;
}

extern "C" hipError_t hipHostMalloc(void **ptr, size_t size,
                                    unsigned int flags) {
  (void)flags;
  *ptr = malloc(size);
  MOCK_PRINT("[MOCK] hipHostMalloc(%zu bytes) -> %p\n", size, *ptr);
  return *ptr ? hipSuccess : -1;
}

extern "C" hipError_t hipHostFree(void *ptr) {
  MOCK_PRINT("[MOCK] hipHostFree(%p)\n", ptr);
  free(ptr);
  return hipSuccess;
}

extern "C" hipError_t hipMemcpy(void *dst, const void *src, size_t size,
                                int kind) {
  const char *kind_str = (kind == hipMemcpyHostToDevice)   ? "H2D"
                         : (kind == hipMemcpyDeviceToHost) ? "D2H"
                                                           : "D2D";
  MOCK_PRINT("[MOCK] hipMemcpy(dst=%p, src=%p, size=%zu, %s)\n", dst, src, size,
             kind_str);
  memcpy(dst, src, size);
  return hipSuccess;
}

extern "C" hipError_t hipMemcpyAsync(void *dst, const void *src, size_t size,
                                     int kind, hipStream_t stream) {
  const char *kind_str = (kind == hipMemcpyHostToDevice)   ? "H2D"
                         : (kind == hipMemcpyDeviceToHost) ? "D2H"
                                                           : "D2D";
  MOCK_PRINT("[MOCK] hipMemcpyAsync(dst=%p, src=%p, size=%zu, %s, stream=%p)\n",
             dst, src, size, kind_str, stream);
  memcpy(dst, src, size);
  return hipSuccess;
}

extern "C" hipError_t hipMemsetAsync(void *dst, int value, size_t size,
                                     hipStream_t stream) {
  MOCK_PRINT("[MOCK] hipMemsetAsync(dst=%p, value=%d, size=%zu, stream=%p)\n",
             dst, value, size, stream);
  memset(dst, value, size);
  return hipSuccess;
}

// Mock hipBLASLt types and constants
typedef void *hipblasLtMatrixLayout_t;
typedef void *hipblasLtMatmulDesc_t;
typedef enum { HIPBLAS_R_32F = 0 } hipblasDatatype_t;
typedef enum { HIPBLAS_COMPUTE_32F = 0 } hipblasComputeType_t;

// Mock hipBLASLt handle functions (non-static so test can link against them)
extern "C" hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t *handle) {
  *handle = malloc(sizeof(void *)); // Fake handle
  MOCK_PRINT("[MOCK] hipblasLtCreate() -> %p\n", *handle);
  return HIPBLAS_STATUS_SUCCESS;
}

extern "C" hipblasStatus_t hipblasLtDestroy(hipblasLtHandle_t handle) {
  MOCK_PRINT("[MOCK] hipblasLtDestroy(%p)\n", handle);
  free(handle);
  return HIPBLAS_STATUS_SUCCESS;
}

// Mock hipBLASLt matrix layout functions
static hipblasStatus_t
hipblasLtMatrixLayoutCreate(hipblasLtMatrixLayout_t *layout,
                            hipblasDatatype_t type, uint64_t rows,
                            uint64_t cols, int64_t ld) {
  (void)type;
  (void)ld;
  *layout = malloc(sizeof(void *)); // Fake layout
  MOCK_PRINT("[MOCK]   Matrix layout: [%llu x %llu]\n",
             (unsigned long long)rows, (unsigned long long)cols);
  return HIPBLAS_STATUS_SUCCESS;
}

static hipblasStatus_t
hipblasLtMatrixLayoutDestroy(hipblasLtMatrixLayout_t layout) {
  free(layout);
  return HIPBLAS_STATUS_SUCCESS;
}

// Mock hipBLASLt matmul descriptor functions
static hipblasStatus_t
hipblasLtMatmulDescCreate(hipblasLtMatmulDesc_t *desc,
                          hipblasComputeType_t computeType,
                          hipblasDatatype_t dataType) {
  (void)computeType;
  (void)dataType;
  *desc = malloc(sizeof(void *)); // Fake descriptor
  return HIPBLAS_STATUS_SUCCESS;
}

static hipblasStatus_t hipblasLtMatmulDescDestroy(hipblasLtMatmulDesc_t desc) {
  free(desc);
  return HIPBLAS_STATUS_SUCCESS;
}

// Mock hipBLASLt matmul function
static hipblasStatus_t
hipblasLtMatmul(hipblasLtHandle_t handle, hipblasLtMatmulDesc_t matmul_desc,
                const void *alpha, const void *A, hipblasLtMatrixLayout_t matA,
                const void *B, hipblasLtMatrixLayout_t matB, const void *beta,
                const void *C, hipblasLtMatrixLayout_t matC, void *D,
                hipblasLtMatrixLayout_t matD, const void *algo, void *workspace,
                size_t workspaceSize, hipStream_t stream) {
  (void)handle;
  (void)matmul_desc;
  (void)alpha;
  (void)A;
  (void)matA;
  (void)B;
  (void)matB;
  (void)beta;
  (void)C;
  (void)matC;
  (void)D;
  (void)matD;
  (void)algo;
  (void)workspace;
  (void)workspaceSize;
  (void)stream;

  MOCK_PRINT("[MOCK]   Executing GEMM operation\n");
  return HIPBLAS_STATUS_SUCCESS;
}

// Mock error checking macros
#define HIP_CHECK(cmd)                                                         \
  do {                                                                         \
    (void)(cmd);                                                               \
  } while (0)
#define HIPBLAS_CHECK(cmd)                                                     \
  do {                                                                         \
    (void)(cmd);                                                               \
  } while (0)
// hipGetErrorString is now a real mock function declared above

// Mock wrapper implementations (called from generated MLIR code)

int wrap_conv(RuntimeState *state, int32_t op_state_slot, const void *input,
              const void *weights, const void *bias, void *output,
              int64_t data_type, int64_t spatial_rank, int64_t N, int64_t Cin,
              int64_t Cout, int64_t in0, int64_t in1, int64_t in2, int64_t out0,
              int64_t out1, int64_t out2, int64_t k0, int64_t k1, int64_t k2,
              int64_t s0, int64_t s1, int64_t s2, int64_t p0, int64_t p1,
              int64_t p2, int64_t dil0, int64_t dil1, int64_t dil2,
              int64_t group) {
  if (!state || !input || !weights || !output) {
    fprintf(stderr, "Invalid arguments to wrap_conv\n");
    return -1;
  }
  (void)op_state_slot;

  MOCK_PRINT(
      "[MOCK] wrap_conv(dtype=%s(%lld), rank=%lld, N=%lld, Cin=%lld, "
      "Cout=%lld, group=%lld, in=[%lld,%lld,%lld], out=[%lld,%lld,%lld], "
      "k=[%lld,%lld,%lld], s=[%lld,%lld,%lld], pbegin=[%lld,%lld,%lld], "
      "dil=[%lld,%lld,%lld], bias=%s)\n",
      hipdnn_ep_datatype_name(data_type), (long long)data_type,
      (long long)spatial_rank, (long long)N, (long long)Cin, (long long)Cout,
      (long long)group, (long long)in0, (long long)in1, (long long)in2,
      (long long)out0, (long long)out1, (long long)out2, (long long)k0,
      (long long)k1, (long long)k2, (long long)s0, (long long)s1, (long long)s2,
      (long long)p0, (long long)p1, (long long)p2, (long long)dil0,
      (long long)dil1, (long long)dil2, bias ? "yes" : "null");

  // Zero the output so a mock run leaves the buffer defined. Use the real
  // element size so fp16 buffers are not overrun.
  int64_t elem_bytes = hipdnn_ep_datatype_size(data_type);
  size_t elem = (elem_bytes > 0) ? (size_t)elem_bytes : sizeof(float);
  memset(output, 0, (size_t)N * Cout * out0 * out1 * out2 * elem);

  return 0;
}

int wrap_conv_transpose(RuntimeState *state, int32_t op_state_slot,
                        const void *input, int64_t input_n, int64_t input_c,
                        int64_t input_h, int64_t input_w, const void *weights,
                        const void *bias, void *output, int64_t output_c,
                        int64_t output_h, int64_t output_w, int64_t kernel_h,
                        int64_t kernel_w, int64_t stride_h, int64_t stride_w,
                        int64_t pad_top, int64_t pad_left, int64_t pad_bottom,
                        int64_t pad_right, int64_t dilation_h,
                        int64_t dilation_w, int64_t output_padding_h,
                        int64_t output_padding_w, int64_t group,
                        int64_t data_type) {
  if (!state || !input || !weights || !output) {
    fprintf(stderr, "Invalid arguments to wrap_conv_transpose\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_conv_transpose(\n");
  MOCK_PRINT("[MOCK]   input=[%lld,%lld,%lld,%lld],\n", (long long)input_n,
             (long long)input_c, (long long)input_h, (long long)input_w);
  MOCK_PRINT("[MOCK]   weights=[%lld,%lld,%lld,%lld],\n", (long long)input_c,
             (long long)(output_c / (group ? group : 1)), (long long)kernel_h,
             (long long)kernel_w);
  MOCK_PRINT("[MOCK]   output=[%lld,%lld,%lld,%lld], bias=%s,\n",
             (long long)input_n, (long long)output_c, (long long)output_h,
             (long long)output_w, bias ? "yes" : "null");
  MOCK_PRINT("[MOCK]   stride=[%lld,%lld], pad=[%lld,%lld,%lld,%lld], "
             "dilation=[%lld,%lld], output_padding=[%lld,%lld], group=%lld, "
             "dtype=%s)\n",
             (long long)stride_h, (long long)stride_w, (long long)pad_top,
             (long long)pad_left, (long long)pad_bottom, (long long)pad_right,
             (long long)dilation_h, (long long)dilation_w,
             (long long)output_padding_h, (long long)output_padding_w,
             (long long)group, hipdnn_ep_datatype_name(data_type));

  // Mock: zero the output (the real runtime runs hip_conv_transpose).
  size_t output_size = input_n * output_c * output_h * output_w * sizeof(float);
  memset(output, 0, output_size);

  return 0;
}

int wrap_causal_conv_with_state(
    RuntimeState *state, int op_state_slot, const void *input,
    const void *weight, const void *bias, const void *past_state, void *output,
    void *present_state, int64_t batch_size, int64_t channels, int64_t seq_len,
    int64_t kernel_size, int64_t ndim, int64_t activation,
    int64_t element_size_bytes, int64_t channels_last, int64_t dilation,
    int64_t state_channels_last) {
  (void)op_state_slot;
  if (!state || !input || !weight || !output || !present_state) {
    fprintf(stderr,
            "Invalid required argument in wrap_causal_conv_with_state\n");
    return -1;
  }

  // CausalConvWithState fused activation enum: 0=none, 1=silu/swish.
  const char *act_name = (activation == 1) ? "silu" : "none";

  MOCK_PRINT("[MOCK] wrap_causal_conv_with_state(\n");
  MOCK_PRINT("[MOCK]   batch=%lld, channels=%lld, seq_len=%lld, kernel=%lld,\n",
             (long long)batch_size, (long long)channels, (long long)seq_len,
             (long long)kernel_size);
  MOCK_PRINT("[MOCK]   ndim=%lld, activation=%s(%lld), elem_size=%lld,\n",
             (long long)ndim, act_name, (long long)activation,
             (long long)element_size_bytes);
  MOCK_PRINT("[MOCK]   layout=%s, state=%s, dilation=%lld,\n",
             channels_last ? "channels_last(B,L,C)" : "channels_first(B,C,L)",
             state_channels_last ? "(B,S,C)" : "(B,C,S)", (long long)dilation);
  MOCK_PRINT("[MOCK]   bias=%s, past_state=%s)\n", bias ? "yes" : "null",
             past_state ? "yes" : "null");

  return 0;
}

int wrap_varlen_causal_conv_with_state(
    RuntimeState *state, const void *input, const void *weight,
    const void *cumulative_sequence_length, const void *bias,
    const void *initial_state, void *output, void *final_state,
    int64_t total_tokens, int64_t channels, int64_t batch, int64_t kernel_size,
    int64_t dilation, int64_t state_len, int64_t activation,
    int64_t element_size_bytes) {
  if (!state || !input || !weight || !cumulative_sequence_length ||
      !initial_state || !output || !final_state)
    return -1;
  (void)bias;
  (void)total_tokens;
  (void)channels;
  (void)batch;
  (void)kernel_size;
  (void)dilation;
  (void)state_len;
  (void)activation;
  (void)element_size_bytes;
  return 0;
}

int wrap_hipblasLtGemm(void *handle, void *stream, int64_t m, int64_t n,
                       int64_t k, const void *alpha, const void *A,
                       const void *B, const void *beta, void *C) {
  if (!handle || !stream || !alpha || !A || !B || !beta || !C) {
    fprintf(stderr, "Invalid arguments to wrap_hipblasLtGemm\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_hipblasLtGemm(M=%lld, N=%lld, K=%lld)\n",
             (long long)m, (long long)n, (long long)k);

  hipblasLtHandle_t hipblas_handle = static_cast<hipblasLtHandle_t>(handle);
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  // Create matrix descriptors (assuming float32, column-major)
  hipblasLtMatrixLayout_t matA, matB, matC;
  HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&matA, HIPBLAS_R_32F, m, k, m));
  HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&matB, HIPBLAS_R_32F, k, n, k));
  HIPBLAS_CHECK(hipblasLtMatrixLayoutCreate(&matC, HIPBLAS_R_32F, m, n, m));

  // Create operation descriptor
  hipblasLtMatmulDesc_t matmul_desc;
  HIPBLAS_CHECK(hipblasLtMatmulDescCreate(&matmul_desc, HIPBLAS_COMPUTE_32F,
                                          HIPBLAS_R_32F));

  // Perform GEMM
  HIPBLAS_CHECK(hipblasLtMatmul(hipblas_handle, matmul_desc, alpha, A, matA, B,
                                matB, beta, C, matC, C, matC,
                                nullptr, // algo
                                nullptr, // workspace
                                0,       // workspaceSize
                                hip_stream));

  // Cleanup
  hipblasLtMatrixLayoutDestroy(matA);
  hipblasLtMatrixLayoutDestroy(matB);
  hipblasLtMatrixLayoutDestroy(matC);
  hipblasLtMatmulDescDestroy(matmul_desc);

  return 0;
}

int wrap_hipblasLtMatmul(RuntimeState *state, int op_state_slot, const void *A,
                         const void *B, void *output, int64_t M, int64_t N,
                         int64_t K, int64_t batch_count, int64_t data_type,
                         int64_t b_batch_stride, int64_t transA,
                         int64_t transB) {
  (void)b_batch_stride;
  (void)transA;
  (void)transB;
  (void)op_state_slot;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_hipblasLtMatmul\n");
    return -1;
  }
  // Same types as the real runtime, so a mock run cannot pass one it rejects.
  if (data_type != HIPDNN_EP_DATATYPE_FLOAT &&
      data_type != HIPDNN_EP_DATATYPE_HALF &&
      data_type != HIPDNN_EP_DATATYPE_BFLOAT16 &&
      data_type != HIPDNN_EP_DATATYPE_DOUBLE) {
    fprintf(stderr, "wrap_hipblasLtMatmul: unsupported data_type %s (%lld)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_hipblasLtMatmul(M=%lld, N=%lld, K=%lld, "
             "batch=%lld, data_type=%s, transA=%lld, transB=%lld)\n",
             (long long)M, (long long)N, (long long)K, (long long)batch_count,
             hipdnn_ep_datatype_name(data_type), (long long)transA,
             (long long)transB);

  return 0;
}

int wrap_matmul_broadcast(RuntimeState *state, int op_state_slot, const void *A,
                          const void *B, void *output, int64_t M, int64_t N,
                          int64_t K, int64_t elem_kind, int64_t transA,
                          int64_t transB, int64_t a_batch_rank,
                          const int64_t *a_batch_dims, int64_t b_batch_rank,
                          const int64_t *b_batch_dims) {
  (void)op_state_slot;
  (void)A;
  (void)B;
  (void)output;
  (void)a_batch_dims;
  (void)b_batch_dims;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_matmul_broadcast(M=%lld, N=%lld, K=%lld, "
             "elem_kind=%lld, transA=%lld, transB=%lld, a_rank=%lld, "
             "b_rank=%lld)\n",
             (long long)M, (long long)N, (long long)K, (long long)elem_kind,
             (long long)transA, (long long)transB, (long long)a_batch_rank,
             (long long)b_batch_rank);
  return 0;
}

static int mockDenseInputCode(int64_t kind) {
  return kind == 2 ? 0 : kind == 4 ? 1 : kind == 8 ? 2 : kind == -2 ? 3 : -1;
}
// The typed entries' element kind as wrap_hipblasLtMatmul's
// HIPDNN_EP_DATATYPE_* (the two encodings overlap: 2 is f16 here, bf16 there).
static int64_t mockDenseDataType(int64_t kind) {
  return kind == 2    ? HIPDNN_EP_DATATYPE_HALF
         : kind == 4  ? HIPDNN_EP_DATATYPE_FLOAT
         : kind == 8  ? HIPDNN_EP_DATATYPE_DOUBLE
         : kind == -2 ? HIPDNN_EP_DATATYPE_BFLOAT16
                      : HIPDNN_EP_DATATYPE_UNSUPPORTED;
}
static bool mockDenseOutput(int input, int64_t output) {
  return input >= 0 && output >= 0 && output <= 3 &&
         (input == output || ((input == 0 || input == 3) && output == 1));
}
int wrap_matmul_typed(RuntimeState *state, int op_state_slot, const void *A,
                      const void *B, void *output, int64_t M, int64_t N,
                      int64_t K, int64_t batch_count, int64_t elem_kind,
                      int64_t b_batch_stride, int64_t transA, int64_t transB,
                      int64_t output_code) {
  if (!mockDenseOutput(mockDenseInputCode(elem_kind), output_code))
    return -1;
  MOCK_PRINT("[MOCK] wrap_matmul_typed(output_code=%lld)\n",
             (long long)output_code);
  return wrap_hipblasLtMatmul(state, op_state_slot, A, B, output, M, N, K,
                              batch_count, mockDenseDataType(elem_kind),
                              b_batch_stride, transA, transB);
}
int wrap_matmul_broadcast_typed(
    RuntimeState *state, int op_state_slot, const void *A, const void *B,
    void *output, int64_t M, int64_t N, int64_t K, int64_t elem_kind,
    int64_t transA, int64_t transB, int64_t a_batch_rank,
    const int64_t *a_batch_dims, int64_t b_batch_rank,
    const int64_t *b_batch_dims, int64_t output_code) {
  if (!mockDenseOutput(mockDenseInputCode(elem_kind), output_code))
    return -1;
  MOCK_PRINT("[MOCK] wrap_matmul_broadcast_typed(output_code=%lld)\n",
             (long long)output_code);
  return wrap_matmul_broadcast(state, op_state_slot, A, B, output, M, N, K,
                               elem_kind, transA, transB, a_batch_rank,
                               a_batch_dims, b_batch_rank, b_batch_dims);
}
int wrap_gemm_typed(RuntimeState *state, int op_state_slot, const void *A,
                    const void *B, const void *C, void *output, int64_t M,
                    int64_t N, int64_t K, float alpha, float beta,
                    int64_t transA, int64_t transB, int64_t input_code,
                    int64_t cDim0, int64_t cDim1, int64_t output_code) {
  (void)op_state_slot;
  (void)A;
  (void)B;
  (void)C;
  (void)output;
  (void)alpha;
  (void)beta;
  (void)transA;
  (void)transB;
  (void)cDim0;
  (void)cDim1;
  if (!state || input_code < 0 || input_code > 3 ||
      !mockDenseOutput(static_cast<int>(input_code), output_code))
    return -1;
  MOCK_PRINT("[MOCK] wrap_gemm_typed(M=%lld, N=%lld, K=%lld, input=%lld, "
             "output=%lld)\n",
             (long long)M, (long long)N, (long long)K, (long long)input_code,
             (long long)output_code);
  return 0;
}
int wrap_gemm(RuntimeState *state, int op_state_slot, const void *A,
              const void *B, const void *C, void *output, int64_t M, int64_t N,
              int64_t K, float alpha, float beta, int64_t transA,
              int64_t transB, int64_t typeCode, int64_t cDim0, int64_t cDim1) {
  return wrap_gemm_typed(state, op_state_slot, A, B, C, output, M, N, K, alpha,
                         beta, transA, transB, typeCode, cDim0, cDim1,
                         typeCode);
}

int wrap_matmul_i32(RuntimeState *state, const void *A, const void *B,
                    void *output, int64_t M, int64_t N, int64_t K,
                    int64_t batch_count, int64_t b_batch_stride) {
  (void)A;
  (void)B;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_matmul_i32\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_matmul_i32(M=%lld, N=%lld, K=%lld, batch=%lld, "
             "b_batch_stride=%lld)\n",
             (long long)M, (long long)N, (long long)K, (long long)batch_count,
             (long long)b_batch_stride);
  return 0;
}

// Pre-fill for a hip.rocmlir argument. The mock has no device buffer to fill.
int wrap_rocmlir_prefill(RuntimeState *state, void *buffer, int64_t count,
                         int64_t element_bytes, uint64_t pattern) {
  (void)buffer;
  (void)pattern;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_rocmlir_prefill\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_rocmlir_prefill(count=%lld, element_bytes=%lld)\n",
             (long long)count, (long long)element_bytes);
  return 0;
}

int wrap_winograd_conv(RuntimeState *state, int32_t op_state_slot,
                       const void *input, const void *weights, const void *bias,
                       const void *residual, void *output, int64_t N, int64_t C,
                       int64_t H, int64_t W, int64_t K, int64_t waves,
                       int64_t fold_at_end, int64_t full_transform, int64_t act,
                       double alpha, double post_scale, int64_t post_act,
                       double post_alpha, int64_t shape_class) {
  (void)op_state_slot;
  (void)input;
  (void)weights;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_winograd_conv\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_winograd_conv(%lldx%lldx%lldx%lld->%lld, "
             "nw=%lld fe=%lld ft=%lld, bias=%d, residual=%d, act=%lld, "
             "alpha=%g, scale=%g, post_act=%lld, post_alpha=%g, cls=%lld)\n",
             (long long)N, (long long)C, (long long)H, (long long)W,
             (long long)K, (long long)waves, (long long)fold_at_end,
             (long long)full_transform, bias ? 1 : 0, residual ? 1 : 0,
             (long long)act, alpha, post_scale, (long long)post_act, post_alpha,
             (long long)shape_class);
  return 0;
}

// RocMLIR dispatch (hip.rocmlir). Empty for now: the generated IR builds the
// kernargs buffer and passes the embedded GPU binary + launch geometry, but
// this wrapper does not yet load the module or launch the kernel.
int wrap_rocmlir(RuntimeState *state, const char *kernel_binary,
                 char *func_name, int64_t block_size, int64_t grid_size,
                 void *kernargs, size_t size) {
  (void)kernel_binary;
  (void)func_name;
  (void)block_size;
  (void)grid_size;
  (void)kernargs;
  (void)size;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_rocmlir\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_rocmlir(func=%s, block_size=%lld, grid_size=%lld, "
             "kernargs_size=%zu)\n",
             func_name ? func_name : "(null)", (long long)block_size,
             (long long)grid_size, size);
  return 0;
}

int wrap_group_query_attention_host_length(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    // Whisper bidirectional-attention flag (mock stub ignores it).
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads,
    // key/value layout: 0 = rank-3 BSHD, 1 = rank-4 BNSD (mock stub ignores
    // it).
    int64_t kv_bnsd,
    // key/value sequence length (mock stub ignores it).
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    // Per-key bias row [key_bias_batch, key_bias_len] (mock stub logs it).
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_group_query_attention\n");
    return -1;
  }
  (void)op_state_slot;

  (void)position_ids;
  (void)head_sink;
  (void)k_scale;
  (void)v_scale;
  (void)output_qk;
  (void)local_window_size;
  (void)smooth_softmax;
  (void)qk_output;
  (void)k_quant_type;
  (void)v_quant_type;
  (void)kv_cache_bit_width;
  (void)no_causal;
  (void)past_buf_seq;
  (void)present_key;
  (void)present_value;
  (void)attn_bias_batch;
  (void)attn_bias_num_heads;
  (void)kv_bnsd;
  (void)seq_len_new_kv;
  (void)has_host_length;
  (void)host_length_value;

  MOCK_PRINT("[MOCK] wrap_group_query_attention(\n");
  MOCK_PRINT("[MOCK]   num_heads=%lld, kv_num_heads=%lld,\n",
             (long long)num_heads, (long long)kv_num_heads);
  MOCK_PRINT("[MOCK]   scale=%f, softcap=%f,\n", (double)scale,
             (double)softcap);
  MOCK_PRINT("[MOCK]   do_rotary=%lld, rotary_interleaved=%lld, "
             "rotary_dim=%lld,\n",
             (long long)do_rotary, (long long)rotary_interleaved,
             (long long)rotary_dim);
  MOCK_PRINT("[MOCK]   attention_bias=%p, attn_bias_batch=%lld, "
             "attn_bias_num_heads=%lld,\n",
             attention_bias, (long long)attn_bias_batch,
             (long long)attn_bias_num_heads);
  MOCK_PRINT("[MOCK]   key_bias=%p, key_bias_batch=%lld, key_bias_len=%lld,\n",
             key_bias, (long long)key_bias_batch, (long long)key_bias_len);
  MOCK_PRINT("[MOCK]   batch=%lld, seq_q=%lld, seq_kv=%lld, "
             "past_buf_seq=%lld, head_dim=%lld, elem_size=%lld)\n",
             (long long)batch_size, (long long)seq_len_q, (long long)seq_len_kv,
             (long long)past_buf_seq, (long long)head_dim,
             (long long)element_size_bytes);

  return 0;
}

int wrap_mla_attention(RuntimeState *state, int op_state_slot, void *query,
                       void *cache, void *k_b, void *v_b, void *k_b_scales,
                       void *v_b_scales, void *kv_seqlen, void *output,
                       int64_t num_heads, int64_t kv_lora_rank,
                       int64_t qk_nope_dim, int64_t qk_rope_dim, int64_t v_dim,
                       float scale, int64_t block_size, int64_t batch,
                       int64_t seq_len_q, int64_t cache_seq,
                       int64_t shape_mismatch) {
  if (!state || !query || !cache || !k_b || !v_b || !output) {
    fprintf(stderr, "Invalid argument in wrap_mla_attention\n");
    return -1;
  }
  (void)op_state_slot;
  (void)k_b_scales;
  (void)v_b_scales;
  MOCK_PRINT("[MOCK] wrap_mla_attention(num_heads=%lld, kv_lora_rank=%lld, "
             "qk_nope_dim=%lld, qk_rope_dim=%lld, v_dim=%lld, scale=%f, "
             "block_size=%lld, batch=%lld, seq_q=%lld, cache_seq=%lld, "
             "kv_seqlen=%p, shape_mismatch=%lld)\n",
             (long long)num_heads, (long long)kv_lora_rank,
             (long long)qk_nope_dim, (long long)qk_rope_dim, (long long)v_dim,
             (double)scale, (long long)block_size, (long long)batch,
             (long long)seq_len_q, (long long)cache_seq, kv_seqlen,
             (long long)shape_mismatch);
  return 0;
}

int wrap_gqa_cached(RuntimeState *state, int op_state_slot, void *query,
                    void *key, void *value, void *kv_seqlen, void *output,
                    int64_t num_heads, int64_t kv_num_heads, float scale,
                    int64_t batch, int64_t seq_len_q, int64_t kv_rows,
                    int64_t key_dim, int64_t value_dim,
                    int64_t shape_mismatch) {
  if (!state || !query || !key || !value || !output) {
    fprintf(stderr, "Invalid argument in wrap_gqa_cached\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_gqa_cached(num_heads=%lld, kv_num_heads=%lld, "
             "scale=%f, batch=%lld, seq_q=%lld, kv_rows=%lld, key_dim=%lld, "
             "value_dim=%lld, kv_seqlen=%p, shape_mismatch=%lld)\n",
             (long long)num_heads, (long long)kv_num_heads, (double)scale,
             (long long)batch, (long long)seq_len_q, (long long)kv_rows,
             (long long)key_dim, (long long)value_dim, kv_seqlen,
             (long long)shape_mismatch);
  return 0;
}

int wrap_group_query_attention_ring_f16(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads, int64_t kv_bnsd,
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len) {
  return wrap_group_query_attention_host_length(
      state, op_state_slot, query, key, value, past_key, past_value, seqlens_k,
      total_seq_len, cos_cache, sin_cache, position_ids, attention_bias,
      head_sink, k_scale, v_scale, output, present_key, present_value,
      output_qk, num_heads, kv_num_heads, scale, do_rotary, rotary_interleaved,
      rotary_dim, softcap, local_window_size, smooth_softmax, qk_output,
      k_quant_type, v_quant_type, kv_cache_bit_width, no_causal, batch_size,
      seq_len_q, seq_len_kv, past_buf_seq, head_dim, element_size_bytes,
      attn_bias_batch, attn_bias_num_heads, kv_bnsd, seq_len_new_kv,
      has_host_length, host_length_value, key_bias, key_bias_batch,
      key_bias_len);
}

int wrap_group_query_attention_v5(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads, int64_t kv_bnsd,
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len,
    int64_t past_key_width, int64_t past_value_width, int64_t present_key_width,
    int64_t present_value_width, int32_t fp16_tensors) {
  (void)fp16_tensors;
  (void)past_key_width;
  (void)past_value_width;
  (void)present_key_width;
  (void)present_value_width;
  // The mock records dispatch only; codec execution requires the real runtime.
  return wrap_group_query_attention_host_length(
      state, op_state_slot, query, key, value, past_key, past_value, seqlens_k,
      total_seq_len, cos_cache, sin_cache, position_ids, attention_bias,
      head_sink, k_scale, v_scale, output, present_key, present_value,
      output_qk, num_heads, kv_num_heads, scale, do_rotary, rotary_interleaved,
      rotary_dim, softcap, local_window_size, smooth_softmax, qk_output,
      k_quant_type, v_quant_type, kv_cache_bit_width, no_causal, batch_size,
      seq_len_q, seq_len_kv, past_buf_seq, head_dim, element_size_bytes,
      attn_bias_batch, attn_bias_num_heads, kv_bnsd, seq_len_new_kv,
      has_host_length, host_length_value, key_bias, key_bias_batch,
      key_bias_len);
}

int wrap_multi_head_attention(
    RuntimeState *state, int op_state_slot,
    // Inputs (10)
    void *query, void *key, void *value, void *bias, void *key_padding_mask,
    void *attention_bias, void *past_key, void *past_value,
    void *past_sequence_length, void *cache_indirection,
    // Optional id mask
    void *row_ids, void *col_ids,
    // Outputs (4)
    void *output, void *present_key, void *present_value, void *qk,
    // Attributes (4)
    int64_t num_heads, float mask_filter_value, float scale,
    int64_t unidirectional,
    // Shape info (22)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t query_hidden, int64_t v_hidden, int64_t head_size,
    int64_t query_rank, int64_t element_size_bytes,
    int64_t key_padding_mask_rank, int64_t key_padding_mask_dim0,
    int64_t key_padding_mask_dim1, int64_t key_padding_mask_dim2,
    int64_t bias_len, int64_t key_batch, int64_t key_hidden,
    int64_t value_batch, int64_t value_seq_len, int64_t output_batch,
    int64_t output_seq_len, int64_t output_hidden, int64_t row_ids_len,
    int64_t col_ids_len) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_multi_head_attention\n");
    return -1;
  }
  (void)op_state_slot;
  (void)row_ids;
  (void)col_ids;

  (void)query;
  (void)key_padding_mask;
  (void)attention_bias;
  (void)past_key;
  (void)past_value;
  (void)past_sequence_length;
  (void)cache_indirection;
  (void)output;
  (void)present_key;
  (void)present_value;
  (void)qk;

  MOCK_PRINT("[MOCK] wrap_multi_head_attention(\n");
  MOCK_PRINT("[MOCK]   num_heads=%lld, mask_filter_value=%f, scale=%f, "
             "unidirectional=%lld,\n",
             (long long)num_heads, (double)mask_filter_value, (double)scale,
             (long long)unidirectional);
  MOCK_PRINT("[MOCK]   key=%s, value=%s,\n", key ? "yes" : "null",
             value ? "yes" : "null");
  MOCK_PRINT("[MOCK]   batch=%lld, seq_q=%lld, seq_kv=%lld,\n",
             (long long)batch_size, (long long)seq_len_q,
             (long long)seq_len_kv);
  MOCK_PRINT("[MOCK]   query_hidden=%lld, v_hidden=%lld, head_size=%lld, "
             "query_rank=%lld, elem_size=%lld,\n",
             (long long)query_hidden, (long long)v_hidden, (long long)head_size,
             (long long)query_rank, (long long)element_size_bytes);
  MOCK_PRINT("[MOCK]   bias=%s, bias_len=%lld, key_padding_mask_rank=%lld, "
             "key_padding_mask_dims=%lld,%lld,%lld,\n",
             bias ? "yes" : "null", (long long)bias_len,
             (long long)key_padding_mask_rank, (long long)key_padding_mask_dim0,
             (long long)key_padding_mask_dim1,
             (long long)key_padding_mask_dim2);
  MOCK_PRINT("[MOCK]   key_batch=%lld, key_hidden=%lld, value_batch=%lld, "
             "value_seq_len=%lld, output_dims=%lld,%lld,%lld,\n",
             (long long)key_batch, (long long)key_hidden,
             (long long)value_batch, (long long)value_seq_len,
             (long long)output_batch, (long long)output_seq_len,
             (long long)output_hidden);
  MOCK_PRINT("[MOCK]   row_ids_len=%lld, col_ids_len=%lld)\n",
             (long long)row_ids_len, (long long)col_ids_len);

  return 0;
}

int wrap_paged_attention(RuntimeState *state, void *query, void *key,
                         void *value, void *key_cache, void *value_cache,
                         void *cumulative_sequence_length, void *past_seqlens,
                         void *block_table, void *cos_cache, void *sin_cache,
                         void *output, void *key_cache_out,
                         void *value_cache_out, int64_t num_heads,
                         int64_t kv_num_heads, int64_t do_rotary,
                         int64_t rotary_interleaved, int64_t local_window_size,
                         float scale, int64_t num_tokens, int64_t query_dim1,
                         int64_t element_size_bytes, int64_t batch,
                         int64_t num_blocks, int64_t block_size,
                         int64_t head_size, int64_t max_blocks) {
  (void)batch;
  (void)num_blocks;
  (void)block_size;
  (void)head_size;
  (void)max_blocks;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_paged_attention\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_paged_attention(num_heads=%lld, kv_num_heads=%lld, "
             "do_rotary=%lld, rotary_interleaved=%lld, local_window=%lld, "
             "scale=%f, num_tokens=%lld, query_dim1=%lld, "
             "elem_size=%lld; key=%s value=%s cos=%s sin=%s kco=%s vco=%s)\n",
             (long long)num_heads, (long long)kv_num_heads,
             (long long)do_rotary, (long long)rotary_interleaved,
             (long long)local_window_size, (double)scale, (long long)num_tokens,
             (long long)query_dim1, (long long)element_size_bytes,
             key ? "yes" : "null", value ? "yes" : "null",
             cos_cache ? "yes" : "null", sin_cache ? "yes" : "null",
             key_cache_out ? "yes" : "null", value_cache_out ? "yes" : "null");

  (void)query;
  (void)key_cache;
  (void)value_cache;
  (void)cumulative_sequence_length;
  (void)past_seqlens;
  (void)block_table;
  (void)output;

  return 0;
}

int wrap_linear_attention(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *past_state, const void *decay, const void *beta, void *output,
    void *present_state, int64_t Hq, int64_t Hkv, int64_t Nk,
    int64_t decay_per_key_dim, int64_t beta_per_head, float scale,
    int64_t chunk_size, int64_t update_rule, int64_t B, int64_t seq_len,
    int64_t dk, int64_t dv, int64_t io_type, int64_t state_type,
    const float *decay_bias, const float *decay_scale, int64_t beta_sigmoid) {
  if (!state || !query || !key || !value || !output || !present_state) {
    fprintf(stderr, "Invalid required argument in wrap_linear_attention\n");
    return -1;
  }

  // LinearAttention update_rule enum: 0=linear, 1=gated, 2=delta,
  // 3=gated_delta. Kept inline here because it is op-specific and does not
  // belong to the generic hipdnn_ep_* enum helpers.
  const char *rule_name = "unknown";
  switch (update_rule) {
  case 0:
    rule_name = "linear";
    break;
  case 1:
    rule_name = "gated";
    break;
  case 2:
    rule_name = "delta";
    break;
  case 3:
    rule_name = "gated_delta";
    break;
  }

  MOCK_PRINT("[MOCK] wrap_linear_attention(\n");
  MOCK_PRINT("[MOCK]   B=%lld, seq_len=%lld, dk=%lld, dv=%lld,\n", (long long)B,
             (long long)seq_len, (long long)dk, (long long)dv);
  MOCK_PRINT("[MOCK]   Hq=%lld, Hkv=%lld, Nk=%lld,\n", (long long)Hq,
             (long long)Hkv, (long long)Nk);
  MOCK_PRINT("[MOCK]   decay_per_key_dim=%lld, beta_per_head=%lld,\n",
             (long long)decay_per_key_dim, (long long)beta_per_head);
  MOCK_PRINT("[MOCK]   scale=%f, chunk_size=%lld, update_rule=%s(%lld),\n",
             (double)scale, (long long)chunk_size, rule_name,
             (long long)update_rule);
  MOCK_PRINT("[MOCK]   io_type=%lld, state_type=%lld,\n", (long long)io_type,
             (long long)state_type);
  MOCK_PRINT("[MOCK]   gated_decay=%s, beta_sigmoid=%lld,\n",
             decay_scale ? "yes" : "no", (long long)beta_sigmoid);
  (void)decay_bias;
  MOCK_PRINT("[MOCK]   past_state=%s, decay=%s, beta=%s)\n",
             past_state ? "yes" : "null", decay ? "yes" : "null",
             beta ? "yes" : "null");

  return 0;
}

int wrap_gated_delta_net(
    RuntimeState *state, const void *qkv, const void *decay, const void *beta,
    const void *cumulative_sequence_length, const float *initial_state,
    const float *a_log, const float *dt_bias, void *output, float *final_state,
    int64_t total_tokens, int64_t batch, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size_qk, int64_t head_size_v, float scale,
    int64_t element_size_bytes, int64_t gate_f16, int64_t gate_stride) {
  if (!state || !qkv || !decay || !beta || !initial_state || !a_log ||
      !dt_bias || !output || !final_state) {
    fprintf(stderr, "Invalid required argument in wrap_gated_delta_net\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_gated_delta_net(T=%lld, B=%lld, Hqk=%lld, Hv=%lld, "
             "dk=%lld, dv=%lld, scale=%f, elem=%lld, ragged=%d)\n",
             (long long)total_tokens, (long long)batch, (long long)num_heads_qk,
             (long long)num_heads_v, (long long)head_size_qk,
             (long long)head_size_v, (double)scale,
             (long long)element_size_bytes,
             cumulative_sequence_length != nullptr);
  return 0;
}

int wrap_quantize_q8_1(RuntimeState *state, const float *activation,
                       void *quantized_activation, int64_t M, int64_t K,
                       int64_t batch_count, float input_scale,
                       int64_t input_activation, const float *gate,
                       int64_t gate_activation) {
  (void)input_scale, (void)input_activation, (void)gate, (void)gate_activation;
  if (!state || !activation || !quantized_activation)
    return -1;
  MOCK_PRINT("[MOCK] wrap_quantize_q8_1(M=%lld, K=%lld, batch=%lld)\n",
             (long long)M, (long long)K, (long long)batch_count);
  return 0;
}

int wrap_quantize_q8_1_row_scaled(RuntimeState *state, const float *activation,
                                  void *quantized_activation, float *scales,
                                  int64_t rows, int64_t K, float amax_scale,
                                  float log_scale, float exponent_min,
                                  float exponent_max, float exp_scale,
                                  const float *multipliers) {
  (void)amax_scale, (void)log_scale, (void)exponent_min, (void)exponent_max;
  (void)exp_scale, (void)multipliers;
  if (!state || !activation || !quantized_activation || !scales)
    return -1;
  MOCK_PRINT("[MOCK] wrap_quantize_q8_1_row_scaled(rows=%lld, K=%lld)\n",
             (long long)rows, (long long)K);
  return 0;
}

int wrap_rms_norm_q8_1(RuntimeState *state, const float *input,
                       const float *gamma, void *quantized_activation,
                       int64_t M, int64_t batch_count, int64_t K,
                       int64_t group_width, int64_t gamma_elements,
                       int64_t input_elements, float epsilon,
                       const float *gate) {
  (void)batch_count, (void)gamma_elements, (void)input_elements, (void)epsilon,
      (void)gate;
  if (!state || !input || !gamma || !quantized_activation)
    return -1;
  MOCK_PRINT("[MOCK] wrap_rms_norm_q8_1(M=%lld, K=%lld, group=%lld)\n",
             (long long)M, (long long)K, (long long)group_width);
  return 0;
}

int wrap_skip_rms_norm_q8_1(RuntimeState *state, const float *input,
                            const float *skip, const float *gamma, float *sum,
                            void *quantized_activation, int64_t input_dim0,
                            int64_t input_dim1, int64_t input_dim2,
                            int64_t skip_dim0, int64_t skip_dim1,
                            int64_t skip_dim2, int64_t gamma_elements,
                            int64_t sum_dim0, int64_t sum_dim1,
                            int64_t sum_dim2, int64_t quantized_dim0,
                            int64_t quantized_dim1, int64_t quantized_dim2,
                            int64_t K, float epsilon, float *normalized,
                            const float *skip_gamma, float skip_epsilon) {
  (void)normalized;
  (void)skip_dim0, (void)skip_dim1, (void)skip_dim2, (void)gamma_elements;
  (void)sum_dim0, (void)sum_dim1, (void)sum_dim2, (void)quantized_dim0;
  (void)quantized_dim1, (void)quantized_dim2, (void)epsilon;
  (void)skip_gamma, (void)skip_epsilon;
  if (!state || !input || !skip || !gamma || !sum || !quantized_activation)
    return -1;
  MOCK_PRINT("[MOCK] wrap_skip_rms_norm_q8_1(%lldx%lldx%lld, K=%lld)\n",
             (long long)input_dim0, (long long)input_dim1,
             (long long)input_dim2, (long long)K);
  return 0;
}

int wrap_row_program(RuntimeState *state, const void *const *rows,
                     const float *const *vectors, void *const *outputs,
                     const int32_t *code, int64_t row_inputs,
                     int64_t vector_count, int64_t output_count,
                     int64_t instructions, int64_t registers,
                     int64_t rows_count, int64_t K, int64_t half_rows) {
  (void)rows, (void)vectors, (void)code, (void)row_inputs, (void)vector_count,
      (void)registers, (void)half_rows;
  if (!state || !outputs)
    return -1;
  MOCK_PRINT("[MOCK] wrap_row_program(rows=%lld, K=%lld, outputs=%lld, "
             "instructions=%lld)\n",
             (long long)rows_count, (long long)K, (long long)output_count,
             (long long)instructions);
  return 0;
}

int wrap_kquant_matmul_q8_1_parts(
    RuntimeState *state, const void *quantized_activation, const void *weights0,
    const void *weights1, const void *weights2, const void *weights3,
    float *output0, float *output1, float *output2, float *output3, int64_t M,
    int64_t K, int64_t batch_count, int64_t format_id, int64_t parts,
    int64_t N0, int64_t N1, int64_t N2, int64_t N3) {
  (void)weights1, (void)weights2, (void)weights3, (void)output1, (void)output2,
      (void)output3, (void)batch_count, (void)format_id, (void)N1, (void)N2,
      (void)N3;
  if (!state || !quantized_activation || !weights0 || !output0)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_matmul_q8_1_parts(M=%lld, K=%lld, parts=%lld, "
             "N0=%lld)\n",
             (long long)M, (long long)K, (long long)parts, (long long)N0);
  return 0;
}

int wrap_kquant_matmul(RuntimeState *state, const float *activation,
                       const void *packed_weights, float *output, int64_t M,
                       int64_t N, int64_t K, int64_t batch_count,
                       int64_t format_id) {
  if (!state || !activation || !packed_weights || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_matmul(M=%lld, N=%lld, K=%lld, batch=%lld, "
             "format=%lld)\n",
             (long long)M, (long long)N, (long long)K, (long long)batch_count,
             (long long)format_id);
  return 0;
}

int wrap_kquant_get_rows(RuntimeState *state, const void *table,
                         const int32_t *indices, float *output,
                         int64_t index_count, int64_t row_count, int64_t width,
                         int64_t format_id) {
  if (!state || !table || !indices || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_get_rows(rows=%lld of %lld, K=%lld, "
             "format=%lld)\n",
             (long long)index_count, (long long)row_count, (long long)width,
             (long long)format_id);
  return 0;
}

int wrap_kquant_mul_mat_id_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *packed_weights, const int32_t *expert_ids, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int64_t format_id,
    const void *bias, void *quantized_output, int64_t output_activation,
    int64_t quantized_rows) {
  (void)activation_routes, (void)expert_count, (void)bias;
  (void)quantized_output, (void)output_activation, (void)quantized_rows;
  if (!state || !quantized_activations || !packed_weights || !expert_ids ||
      !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_mul_mat_id_q8_1(T=%lld, S=%lld, N=%lld, "
             "K=%lld, format=%lld)\n",
             (long long)token_count, (long long)selected_experts, (long long)N,
             (long long)K, (long long)format_id);
  return 0;
}

int wrap_kquant_mul_mat_id_swiglu_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *gate_weights, const void *up_weights, const int32_t *expert_ids,
    float *output, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t gate_format_id, int64_t up_format_id, const void *gate_bias,
    const void *up_bias, float alpha, float beta, float limit,
    void *quantized_output, int64_t output_activation, int64_t quantized_rows,
    int64_t gelu, int64_t expert_rows, int64_t gate_row_offset,
    int64_t up_row_offset) {
  (void)quantized_output, (void)output_activation, (void)quantized_rows;
  (void)gelu, (void)expert_rows, (void)gate_row_offset, (void)up_row_offset;
  (void)activation_routes, (void)expert_count, (void)gate_format_id;
  (void)up_format_id, (void)gate_bias, (void)up_bias, (void)alpha, (void)beta;
  (void)limit;
  if (!state || !quantized_activations || !gate_weights || !up_weights ||
      !expert_ids || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_mul_mat_id_swiglu_q8_1(T=%lld, S=%lld, "
             "N=%lld, K=%lld)\n",
             (long long)token_count, (long long)selected_experts, (long long)N,
             (long long)K);
  return 0;
}

int wrap_kquant_mul_mat_id_weighted_sum_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *packed_weights, const int32_t *expert_ids,
    const float *route_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t format_id, const void *bias, const float *addend,
    const float *addend_gate, const void *shared_activation,
    const void *shared_weights, int64_t shared_K, int64_t shared_format_id,
    const float *expert_scale) {
  (void)expert_count, (void)format_id, (void)bias, (void)addend,
      (void)addend_gate;
  (void)shared_activation, (void)shared_weights, (void)shared_K,
      (void)shared_format_id, (void)expert_scale;
  if (!state || !quantized_activations || !packed_weights || !expert_ids ||
      !route_weights || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_mul_mat_id_weighted_sum_q8_1(T=%lld, "
             "S=%lld, N=%lld, K=%lld)\n",
             (long long)token_count, (long long)selected_experts, (long long)N,
             (long long)K);
  return 0;
}

int wrap_set_rows(RuntimeState *state, const float *rows, const void *indices,
                  const void *destination, void *output, int64_t tokens,
                  int64_t width, int64_t capacity, int64_t state_bytes,
                  int64_t index_bytes, const float *cos, const float *sin,
                  const float *norm, int64_t norm_width, float epsilon,
                  int64_t interleaved, int64_t rope_heads, int64_t rotary_dim) {
  (void)state_bytes, (void)index_bytes, (void)cos, (void)sin, (void)norm,
      (void)norm_width, (void)epsilon, (void)interleaved, (void)rope_heads,
      (void)rotary_dim;
  if (!state || !rows || !indices || !destination || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_set_rows(tokens=%lld, width=%lld, capacity=%lld)\n",
             (long long)tokens, (long long)width, (long long)capacity);
  return 0;
}

int wrap_head_norm_rope(RuntimeState *state, const float *rows, float *output,
                        int64_t tokens, int64_t width, const float *cos,
                        const float *sin, const float *norm, int64_t norm_width,
                        float epsilon, float scale, int64_t interleaved,
                        int64_t rope_heads, int64_t rotary_dim) {
  (void)cos, (void)sin, (void)norm, (void)norm_width, (void)epsilon,
      (void)scale, (void)interleaved, (void)rope_heads, (void)rotary_dim;
  if (!state || !rows || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_head_norm_rope(tokens=%lld, width=%lld)\n",
             (long long)tokens, (long long)width);
  return 0;
}

int wrap_gated_delta_net_ggml(RuntimeState *state, const float *query,
                              const float *key, const float *value,
                              const float *gate, const float *beta,
                              const float *initial_state, float *output,
                              int64_t batch, int64_t seq_len,
                              int64_t num_heads_qk, int64_t num_heads_v,
                              int64_t head_size, int64_t snapshots) {
  if (!state || !query || !key || !value || !gate || !beta || !initial_state ||
      !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_gated_delta_net_ggml(B=%lld, T=%lld, Hk=%lld, "
             "Hv=%lld, D=%lld, K=%lld)\n",
             (long long)batch, (long long)seq_len, (long long)num_heads_qk,
             (long long)num_heads_v, (long long)head_size,
             (long long)snapshots);
  return 0;
}

int wrap_prefetch(RuntimeState *state, const void *data, int64_t bytes,
                  int64_t limit, int64_t competing_bytes, int64_t rows) {
  (void)state, (void)data, (void)bytes, (void)limit, (void)competing_bytes,
      (void)rows;
  return 0;
}

int wrap_gated_delta_net_ggml_cache(
    RuntimeState *state, const float *query, const float *key,
    const float *value, const float *gate, const float *beta,
    const float *initial_state, const float *cache, float *output,
    float *cache_out, int64_t batch, int64_t seq_len, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size, int64_t snapshots,
    int64_t first_element, int64_t slot_stride, int64_t cache_elements) {
  if (!state || !query || !key || !value || !gate || !beta || !initial_state ||
      !output || !cache_out || cache_elements <= 0)
    return -1;
  MOCK_PRINT("[MOCK] wrap_gated_delta_net_ggml_cache(B=%lld, T=%lld, "
             "Hk=%lld, Hv=%lld, D=%lld, K=%lld, first=%lld, stride=%lld)\n",
             (long long)batch, (long long)seq_len, (long long)num_heads_qk,
             (long long)num_heads_v, (long long)head_size, (long long)snapshots,
             (long long)first_element, (long long)slot_stride);
  return 0;
}

int wrap_dense_weight_matmul(RuntimeState *state, int32_t op_state_slot,
                             const void *A, const void *B, void *output,
                             int64_t M, int64_t N, int64_t K,
                             int64_t batch_count, int64_t b_batch_stride,
                             int64_t transA, int64_t transB, int64_t a_type,
                             int64_t b_type, int64_t constant_b) {
  (void)op_state_slot, (void)b_batch_stride, (void)transA, (void)transB,
      (void)a_type;
  if (!state || !A || !B || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_dense_weight_matmul(M=%lld, N=%lld, K=%lld, "
             "batch=%lld, type=%lld, constant=%lld)\n",
             (long long)M, (long long)N, (long long)K, (long long)batch_count,
             (long long)b_type, (long long)constant_b);
  return 0;
}

int wrap_strided_gather(RuntimeState *state, const void *source, void *output,
                        int64_t element_bytes, int64_t n0, int64_t n1,
                        int64_t n2, int64_t n3, int64_t offset, int64_t s0,
                        int64_t s1, int64_t s2, int64_t s3) {
  if (!state || !source || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_strided_gather([%lld, %lld, %lld, %lld] of %lld "
             "bytes, offset %lld, strides [%lld, %lld, %lld, %lld])\n",
             (long long)n0, (long long)n1, (long long)n2, (long long)n3,
             (long long)element_bytes, (long long)offset, (long long)s0,
             (long long)s1, (long long)s2, (long long)s3);
  return 0;
}

int wrap_kquant_matmul_q8_1(RuntimeState *state,
                            const void *quantized_activation,
                            const void *packed_weights, float *output,
                            int64_t M, int64_t N, int64_t K,
                            int64_t batch_count, int64_t format_id,
                            void *quantized_output, int64_t output_activation,
                            int64_t quantized_rows, const float *values,
                            int64_t values_rows) {
  (void)quantized_output, (void)output_activation, (void)quantized_rows,
      (void)values, (void)values_rows;
  if (!state || !quantized_activation || !packed_weights || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_matmul_q8_1(M=%lld, N=%lld, K=%lld, "
             "batch=%lld, format=%lld)\n",
             (long long)M, (long long)N, (long long)K, (long long)batch_count,
             (long long)format_id);
  return 0;
}

int wrap_kquant_swiglu_q8_1(
    RuntimeState *state, const void *quantized_activation,
    const void *gate_weights, const void *up_weights, float *output,
    int64_t q8_dim0, int64_t q8_dim1, int64_t q8_dim2,
    int64_t gate_weight_bytes, int64_t up_weight_bytes, int64_t output_dim0,
    int64_t output_dim1, int64_t output_dim2, int64_t K, int64_t N,
    int64_t gate_format_id, int64_t up_format_id, int64_t activation,
    void *quantized_output, int64_t output_activation, int64_t quantized_rows) {
  (void)quantized_output, (void)output_activation, (void)quantized_rows;
  (void)q8_dim0, (void)q8_dim1, (void)gate_weight_bytes, (void)up_weight_bytes;
  (void)output_dim0, (void)output_dim1, (void)output_dim2;
  (void)gate_format_id, (void)up_format_id, (void)activation;
  if (!state || !quantized_activation || !gate_weights || !up_weights ||
      !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_kquant_swiglu_q8_1(M=%lld, N=%lld, K=%lld)\n",
             (long long)q8_dim2, (long long)N, (long long)K);
  return 0;
}

int wrap_ssm_conv_ggml_cache(RuntimeState *state, const float *x,
                             const float *weights, const float *conv_state,
                             float *output, float *new_state, int64_t tokens,
                             int64_t channels, int64_t kernel,
                             int64_t activation, const float *bias) {
  (void)activation, (void)bias;
  if (!state || !x || !weights || !conv_state || !output || !new_state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_ssm_conv_ggml_cache(tokens=%lld, channels=%lld, "
             "kernel=%lld)\n",
             (long long)tokens, (long long)channels, (long long)kernel);
  return 0;
}

int wrap_gated_delta_net_ggml_packed(RuntimeState *state, const float *qkv,
                                     const float *alpha, const float *beta,
                                     const float *dt_bias, const float *a,
                                     const float *rule_state, float *output,
                                     float *new_state, int64_t tokens,
                                     int64_t heads_qk, int64_t heads_v,
                                     int64_t head_size, float norm_epsilon) {
  (void)heads_qk, (void)head_size, (void)norm_epsilon;
  if (!state || !qkv || !alpha || !beta || !dt_bias || !a || !rule_state ||
      !output || !new_state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_gated_delta_net_ggml_packed(tokens=%lld, Hv=%lld)\n",
             (long long)tokens, (long long)heads_v);
  return 0;
}
int wrap_lightning_indexer(RuntimeState *state, const float *q, const void *k,
                           const float *weights, const void *mask,
                           float *output, int64_t tokens, int64_t heads,
                           int64_t width, int64_t keys, int64_t mask_rows,
                           int64_t k_bytes, int64_t mask_bytes) {
  (void)mask_rows, (void)k_bytes, (void)mask_bytes;
  if (!state || !q || !k || !weights || !mask || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_lightning_indexer(tokens=%lld, heads=%lld, "
             "width=%lld, keys=%lld)\n",
             (long long)tokens, (long long)heads, (long long)width,
             (long long)keys);
  return 0;
}

int wrap_select_top_k(RuntimeState *state, const float *input, int32_t *output,
                      int64_t rows, int64_t n, int64_t k) {
  if (!state || !input || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_select_top_k(rows=%lld, n=%lld, k=%lld)\n",
             (long long)rows, (long long)n, (long long)k);
  return 0;
}

int wrap_top_k_mask(RuntimeState *state, const void *mask, const int32_t *top_k,
                    void *output, int64_t rows, int64_t cells,
                    int64_t mask_rows, int64_t picks, const float *score,
                    int64_t score_width, const int32_t *blocks,
                    int64_t block_count, int64_t members, const int32_t *extra,
                    int64_t extra_width, int64_t element_bytes) {
  (void)mask_rows, (void)picks, (void)score, (void)score_width, (void)blocks;
  (void)block_count, (void)members, (void)extra, (void)extra_width;
  (void)element_bytes;
  if (!state || !mask || !top_k || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_top_k_mask(rows=%lld, cells=%lld)\n", (long long)rows,
             (long long)cells);
  return 0;
}

int wrap_moe_route(RuntimeState *state, const float *logits, float *weights,
                   int32_t *expert_ids, int64_t row_count, int64_t expert_count,
                   int64_t selected_count, int64_t gate,
                   float denominator_floor, int64_t delayed_softmax,
                   float scale, int64_t additive_floor, const float *bias) {
  (void)gate, (void)denominator_floor, (void)delayed_softmax, (void)scale;
  (void)additive_floor, (void)bias;
  if (!state || !logits || !weights || !expert_ids)
    return -1;
  MOCK_PRINT("[MOCK] wrap_moe_route(rows=%lld, experts=%lld, k=%lld)\n",
             (long long)row_count, (long long)expert_count,
             (long long)selected_count);
  return 0;
}

int wrap_ssm_scan(RuntimeState *state, const float *states, const float *dt,
                  const float *a, const int32_t *ids, float *output,
                  int64_t state_rows, int64_t sequence_count,
                  int64_t token_count, int64_t head_count, int64_t head_width,
                  int64_t group_count, int64_t state_width, const float *x,
                  int64_t x_sequence_stride, int64_t x_token_stride,
                  const float *b, int64_t b_sequence_stride,
                  int64_t b_token_stride, const float *c,
                  int64_t c_sequence_stride, int64_t c_token_stride,
                  const float *skip, const float *dt_bias,
                  float *final_states) {
  (void)x_sequence_stride, (void)x_token_stride, (void)b_sequence_stride,
      (void)b_token_stride, (void)c_sequence_stride, (void)c_token_stride,
      (void)skip, (void)dt_bias, (void)final_states;
  if (!state || !states || !x || !dt || !a || !b || !c || !ids || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_ssm_scan(rows=%lld, B=%lld, T=%lld, H=%lld, D=%lld, "
             "G=%lld, S=%lld)\n",
             (long long)state_rows, (long long)sequence_count,
             (long long)token_count, (long long)head_count,
             (long long)head_width, (long long)group_count,
             (long long)state_width);
  return 0;
}

int wrap_token_major_gqa(RuntimeState *state, const float *query,
                         const void *key_cache, const void *value_cache,
                         const void *mask, float *output, int64_t batch_count,
                         int64_t query_tokens, int64_t query_heads,
                         int64_t kv_heads, int64_t cache_capacity,
                         int64_t head_dimension, int64_t value_dimension,
                         int64_t value_width, int64_t mask_batch_count,
                         int64_t mask_query_tokens, int64_t output_query_tokens,
                         float scale, const void *written_rows,
                         int64_t written_row_count, const void *sinks,
                         int64_t max_visible) {
  (void)value_dimension, (void)value_width;
  (void)mask_batch_count, (void)mask_query_tokens, (void)output_query_tokens;
  (void)scale, (void)written_rows, (void)written_row_count, (void)sinks;
  if (max_visible < 0)
    return -1;
  if (!state || !query || !key_cache || !value_cache || !mask || !output)
    return -1;
  MOCK_PRINT(
      "[MOCK] wrap_token_major_gqa(B=%lld, S=%lld, H=%lld, G=%lld, C=%lld, "
      "D=%lld, max_visible=%lld)\n",
      (long long)batch_count, (long long)query_tokens, (long long)query_heads,
      (long long)kv_heads, (long long)cache_capacity, (long long)head_dimension,
      (long long)max_visible);
  return 0;
}

int wrap_dynamic_sparse_attention(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *past_key, const void *past_value, const void *selected_indices,
    const void *selected_counts, const void *seqlens_k, const void *gate,
    const void *q_norm_weight, const void *k_norm_weight,
    const void *position_ids, const void *cos_cache, const void *sin_cache,
    void *output, void *present_key, void *present_value, int64_t batch,
    int64_t seq_len, int64_t num_heads, int64_t kv_num_heads, int64_t head_size,
    int64_t capacity, int64_t max_selected, int64_t past_key_batch,
    int64_t past_key_heads, int64_t past_key_head_size,
    int64_t past_value_batch, int64_t past_value_heads,
    int64_t past_value_capacity, int64_t past_value_head_size,
    int64_t present_key_capacity, int64_t present_key_head_size,
    int64_t present_value_capacity, int64_t present_value_head_size,
    int64_t indices_rows, int64_t counts_rows, int64_t seqlens_len,
    int64_t key_batch, int64_t key_seq_len, int64_t key_width,
    int64_t value_batch, int64_t value_seq_len, int64_t value_width,
    int64_t gate_batch, int64_t gate_seq_len, int64_t gate_width,
    int64_t q_norm_len, int64_t k_norm_len, int64_t position_sections,
    int64_t position_batch, int64_t position_seq_len, int64_t cos_rows,
    int64_t cos_width, int64_t sin_rows, int64_t sin_width, int64_t section_t,
    int64_t section_h, int64_t section_w, int64_t mrope_layout, float scale,
    float norm_epsilon, const void *past_sequence_length) {
  const bool packed = !key && !value;
  const int prologue_parts = (q_norm_weight != nullptr) +
                             (k_norm_weight != nullptr) +
                             (position_ids != nullptr) +
                             (cos_cache != nullptr) + (sin_cache != nullptr);
  if (!state || !query || (!packed && (!key || !value)) || !past_key ||
      !past_value || !selected_counts || !seqlens_k || !output ||
      !present_key || !present_value ||
      (prologue_parts != 0 && prologue_parts != 5)) {
    fprintf(stderr,
            "Invalid required argument in wrap_dynamic_sparse_attention\n");
    return -1;
  }
  (void)gate_batch;
  (void)gate_seq_len;
  (void)gate_width;
  (void)q_norm_len;
  (void)k_norm_len;
  (void)position_sections;
  (void)position_batch;
  (void)position_seq_len;
  (void)cos_rows;
  (void)cos_width;
  (void)sin_rows;
  (void)sin_width;
  (void)section_t;
  (void)section_h;
  (void)section_w;
  (void)mrope_layout;
  (void)norm_epsilon;
  (void)key_batch;
  (void)key_seq_len;
  (void)key_width;
  (void)value_batch;
  (void)value_seq_len;
  (void)value_width;
  (void)selected_indices;
  (void)past_key_batch;
  (void)past_key_heads;
  (void)past_key_head_size;
  (void)past_value_batch;
  (void)past_value_heads;
  (void)past_value_capacity;
  (void)past_value_head_size;
  (void)present_key_capacity;
  (void)present_key_head_size;
  (void)present_value_capacity;
  (void)present_value_head_size;
  (void)indices_rows;
  (void)counts_rows;
  (void)seqlens_len;
  MOCK_PRINT("[MOCK] wrap_dynamic_sparse_attention(B=%lld, S=%lld, N=%lld, "
             "kvN=%lld, D=%lld, cap=%lld, max_selected=%lld, scale=%f, "
             "shared_cache=%d, packed=%d, prologue=%d, gate=%d, paired=%d)\n",
             (long long)batch, (long long)seq_len, (long long)num_heads,
             (long long)kv_num_heads, (long long)head_size, (long long)capacity,
             (long long)max_selected, (double)scale,
             past_key == present_key ? 1 : 0, packed ? 1 : 0,
             prologue_parts != 0 ? 1 : 0, gate ? 1 : 0,
             past_sequence_length ? 1 : 0);
  return 0;
}

int wrap_sparse_attention_indexer(
    RuntimeState *state, const void *query, const void *query_norm_weight,
    const void *key_norm_weight, const void *cos_cache, const void *sin_cache,
    const void *mask, const void *past_sequence_length, const void *past_key,
    void *selected_indices, void *present_key, int64_t batch, int64_t seq_len,
    int64_t past_rows, int64_t present_rows, int64_t num_heads,
    int64_t head_size, int64_t rotary_width, int64_t rotary_rows,
    int64_t rotary_batched, int64_t compress_ratio, int64_t token_budget,
    int64_t element_size_bytes, int64_t past_batch, int64_t mask_batch,
    int64_t mask_len, int64_t cos_batch, int64_t sin_batch, int64_t sin_rows,
    float epsilon, float scale, const void *rotary_position_ids,
    const void *rotary_sections, int64_t id_sections, int64_t id_batch,
    int64_t id_rows, void *selected_counts, int64_t pair_format) {
  if (!state || !query || !query_norm_weight || !key_norm_weight ||
      !cos_cache || !sin_cache || (past_rows > 0 && !past_key) ||
      !selected_indices || !present_key ||
      (rotary_position_ids && !rotary_sections) ||
      (pair_format && (mask || !past_sequence_length || !selected_counts))) {
    fprintf(stderr,
            "Invalid required argument in wrap_sparse_attention_indexer\n");
    return -1;
  }
  (void)past_sequence_length;
  (void)present_rows;
  (void)past_batch;
  (void)mask_batch;
  (void)mask_len;
  (void)cos_batch;
  (void)sin_batch;
  (void)sin_rows;
  (void)id_sections;
  (void)id_batch;
  MOCK_PRINT("[MOCK] wrap_sparse_attention_indexer(B=%lld, S=%lld, "
             "past_rows=%lld, N=%lld, D=%lld, R=%lld, X=%lld, batched=%lld, "
             "r=%lld, budget=%lld, elem=%lld, eps=%g, scale=%f, mask=%d, "
             "id_rows=%lld, counts=%d, pair=%d)\n",
             (long long)batch, (long long)seq_len, (long long)past_rows,
             (long long)num_heads, (long long)head_size,
             (long long)rotary_width, (long long)rotary_rows,
             (long long)rotary_batched, (long long)compress_ratio,
             (long long)token_budget, (long long)element_size_bytes,
             (double)epsilon, (double)scale, mask ? 1 : 0,
             (long long)(rotary_position_ids ? id_rows : 0),
             selected_counts ? 1 : 0, pair_format ? 1 : 0);
  return 0;
}

int wrap_packed_sparse_attention_indexer(
    RuntimeState *state, const void *query, const void *key,
    const void *query_norm_weight, const void *key_norm_weight,
    const void *cos_cache, const void *sin_cache,
    const void *cumulative_sequence_lengths, const void *past_sequence_lengths,
    const void *past_key_state, const void *past_kv_buffer,
    const void *past_state_lengths, void *selected_indices,
    void *selected_counts, void *present_key_state, void *present_kv_buffer,
    void *present_state_lengths, int64_t tokens, int64_t batch,
    int64_t num_heads, int64_t head_size, int64_t packed_key,
    int64_t rotary_width, int64_t rotary_rows, int64_t rotary_batched,
    int64_t cos_batch, int64_t sin_batch, int64_t sin_rows, int64_t cu_len,
    int64_t past_lengths_len, int64_t state_capacity, int64_t present_batch,
    int64_t present_capacity, int64_t buffer_batch,
    int64_t present_buffer_batch, int64_t lengths_batch,
    int64_t present_lengths_batch, int64_t compress_ratio, int64_t token_budget,
    int64_t element_size_bytes, float epsilon, float scale) {
  if (!state || !query || (!key && !packed_key) || !query_norm_weight ||
      !key_norm_weight || !cos_cache || !sin_cache ||
      !cumulative_sequence_lengths || !past_sequence_lengths ||
      !past_key_state || !past_kv_buffer || !past_state_lengths ||
      !selected_indices || !selected_counts || !present_key_state ||
      !present_kv_buffer || !present_state_lengths) {
    fprintf(stderr, "Invalid required argument in "
                    "wrap_packed_sparse_attention_indexer\n");
    return -1;
  }
  (void)sin_batch;
  (void)sin_rows;
  (void)cu_len;
  (void)past_lengths_len;
  (void)present_batch;
  (void)present_capacity;
  (void)buffer_batch;
  (void)present_buffer_batch;
  (void)lengths_batch;
  (void)present_lengths_batch;
  MOCK_PRINT("[MOCK] wrap_packed_sparse_attention_indexer(T=%lld, B=%lld, "
             "N=%lld, D=%lld, packed_key=%lld, R=%lld, X=%lld, batched=%lld, "
             "cos_batch=%lld, capacity=%lld, r=%lld, budget=%lld, elem=%lld, "
             "eps=%g, scale=%f)\n",
             (long long)tokens, (long long)batch, (long long)num_heads,
             (long long)head_size, (long long)packed_key,
             (long long)rotary_width, (long long)rotary_rows,
             (long long)rotary_batched, (long long)cos_batch,
             (long long)state_capacity, (long long)compress_ratio,
             (long long)token_budget, (long long)element_size_bytes,
             (double)epsilon, (double)scale);
  return 0;
}

int wrap_sparse_paged_attention(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *key_cache, const void *value_cache,
    const void *cumulative_sequence_length, const void *past_seqlens,
    const void *block_table, const void *selected_indices,
    const void *selected_counts, void *output, void *key_cache_out,
    void *value_cache_out, int64_t tokens, int64_t batch, int64_t num_heads,
    int64_t kv_num_heads, int64_t head_size, int64_t num_blocks,
    int64_t block_size, int64_t max_blocks, int64_t max_selected,
    int64_t element_size_bytes, float scale) {
  (void)query;
  (void)key;
  (void)value;
  (void)selected_indices;
  (void)selected_counts;
  (void)output;
  if (!state || !key_cache || !value_cache || !cumulative_sequence_length ||
      !past_seqlens || !block_table || !key_cache_out || !value_cache_out) {
    fprintf(stderr, "Invalid required argument in "
                    "wrap_sparse_paged_attention\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_sparse_paged_attention(T=%lld, B=%lld, N=%lld, "
             "kvN=%lld, D=%lld, blocks=%lld, block_size=%lld, "
             "max_blocks=%lld, max_selected=%lld, elem=%lld, scale=%f)\n",
             (long long)tokens, (long long)batch, (long long)num_heads,
             (long long)kv_num_heads, (long long)head_size,
             (long long)num_blocks, (long long)block_size,
             (long long)max_blocks, (long long)max_selected,
             (long long)element_size_bytes, (double)scale);
  return 0;
}

int wrap_elementwise(RuntimeState *state, int op_state_slot, void *lhs,
                     void *rhs, void *output, int64_t lhs_n, int64_t lhs_c,
                     int64_t lhs_h, int64_t lhs_w, int64_t rhs_n, int64_t rhs_c,
                     int64_t rhs_h, int64_t rhs_w, int64_t out_n, int64_t out_c,
                     int64_t out_h, int64_t out_w, int64_t data_type,
                     int64_t tensor_op) {
  (void)op_state_slot;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_elementwise\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_elementwise(op=%s, "
             "lhs=[%lld,%lld,%lld,%lld], "
             "rhs=[%lld,%lld,%lld,%lld], "
             "out=[%lld,%lld,%lld,%lld], "
             "data_type=%s(%lld))\n",
             hipdnn_ep_tensor_op_name(tensor_op), (long long)lhs_n,
             (long long)lhs_c, (long long)lhs_h, (long long)lhs_w,
             (long long)rhs_n, (long long)rhs_c, (long long)rhs_h,
             (long long)rhs_w, (long long)out_n, (long long)out_c,
             (long long)out_h, (long long)out_w,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);

  return 0;
}

int wrap_elementwise_nd(RuntimeState *state, int op_state_slot, void *lhs,
                        void *rhs, void *output, const int64_t *lhs_shape,
                        const int64_t *rhs_shape, const int64_t *out_shape,
                        int64_t rank, int64_t data_type, int64_t tensor_op) {
  (void)op_state_slot;
  (void)lhs;
  (void)rhs;
  (void)output;
  (void)lhs_shape;
  (void)rhs_shape;
  if (!state)
    return -1;
  const char *op_name = tensor_op == HIP_ELEMENTWISE_BINARY_ADD   ? "add"
                        : tensor_op == HIP_ELEMENTWISE_BINARY_MUL ? "mul"
                        : tensor_op == HIP_ELEMENTWISE_BINARY_SUB ? "sub"
                        : tensor_op == HIP_ELEMENTWISE_BINARY_DIV ? "div"
                                                                  : "unknown";
  MOCK_PRINT("[MOCK] wrap_elementwise_nd(op=%s, rank=%lld, dtype=%s(%lld))\n",
             op_name, (long long)rank, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  (void)out_shape;
  return 0;
}

int wrap_elementwise_sub(RuntimeState *state, void *lhs, void *rhs,
                         void *output, int64_t lhs_n, int64_t lhs_c,
                         int64_t lhs_h, int64_t lhs_w, int64_t rhs_n,
                         int64_t rhs_c, int64_t rhs_h, int64_t rhs_w,
                         int64_t out_n, int64_t out_c, int64_t out_h,
                         int64_t out_w, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_elementwise_sub\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_elementwise_sub lhs=[%lld,%lld,%lld,%lld] "
             "rhs=[%lld,%lld,%lld,%lld] out=[%lld,%lld,%lld,%lld] dtype=%s\n",
             (long long)lhs_n, (long long)lhs_c, (long long)lhs_h,
             (long long)lhs_w, (long long)rhs_n, (long long)rhs_c,
             (long long)rhs_h, (long long)rhs_w, (long long)out_n,
             (long long)out_c, (long long)out_h, (long long)out_w,
             hipdnn_ep_datatype_name(data_type));

  return 0;
}

int wrap_gather(RuntimeState *state, void *data, void *indices, void *output,
                int64_t axis, int64_t data_num_elements,
                int64_t indices_num_elements, int64_t output_num_elements,
                int64_t axis_size, int64_t inner_size,
                int64_t element_size_bytes,
                int64_t indices_element_size_bytes) {
  (void)data;
  (void)indices;
  (void)output;
  (void)axis_size;
  (void)inner_size;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_gather\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_gather(axis=%lld, data_num_elements=%lld, "
             "indices_num_elements=%lld, output_num_elements=%lld, "
             "axis_size=%lld, inner_size=%lld, element_size=%lld, "
             "indices_element_size=%lld)\n",
             (long long)axis, (long long)data_num_elements,
             (long long)indices_num_elements, (long long)output_num_elements,
             (long long)axis_size, (long long)inner_size,
             (long long)element_size_bytes,
             (long long)indices_element_size_bytes);

  return 0;
}

int wrap_gather_from_file(RuntimeState *state, int64_t constant_index,
                          void *indices, void *output, int64_t axis,
                          int64_t data_num_elements,
                          int64_t indices_num_elements,
                          int64_t output_num_elements, int64_t axis_size,
                          int64_t inner_size, int64_t element_size_bytes,
                          int64_t indices_element_size_bytes) {
  (void)indices;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_gather_from_file\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_gather_from_file(constant=%lld, axis=%lld, "
             "data_num_elements=%lld, indices_num_elements=%lld, "
             "output_num_elements=%lld, axis_size=%lld, inner_size=%lld, "
             "element_size=%lld, indices_element_size=%lld)\n",
             (long long)constant_index, (long long)axis,
             (long long)data_num_elements, (long long)indices_num_elements,
             (long long)output_num_elements, (long long)axis_size,
             (long long)inner_size, (long long)element_size_bytes,
             (long long)indices_element_size_bytes);

  return 0;
}

int wrap_one_hot(RuntimeState *state, void *indices, void *depth, void *values,
                 void *output, int64_t axis, int64_t indices_rank,
                 int64_t output_rank, const int64_t *indices_shape,
                 const int64_t *output_shape, int64_t num_indices,
                 int64_t num_output_elements, int64_t element_size_bytes,
                 int64_t indices_element_size_bytes,
                 int64_t depth_element_size_bytes) {
  (void)indices;
  (void)depth;
  (void)values;
  (void)output;
  (void)indices_shape;
  (void)output_shape;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_one_hot\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_one_hot(axis=%lld, idx_rank=%lld, out_rank=%lld, "
             "num_idx=%lld, num_out=%lld, elem=%lld, idx_elem=%lld, "
             "depth_elem=%lld)\n",
             (long long)axis, (long long)indices_rank, (long long)output_rank,
             (long long)num_indices, (long long)num_output_elements,
             (long long)element_size_bytes,
             (long long)indices_element_size_bytes,
             (long long)depth_element_size_bytes);
  return 0;
}

int wrap_ngram_hash_mapping(RuntimeState *state, void *input_ids,
                            void *multipliers, void *vocab_sizes,
                            void *past_ids, void *head_offsets,
                            void *eos_token_id, void *segment_ids,
                            void *hash_ids, void *present_ids, int64_t batch,
                            int64_t seq_len, int64_t max_ngram_size,
                            int64_t n_head_per_ngram, int64_t pad_id,
                            int64_t reset_on_eos, int64_t element_size_bytes) {
  (void)input_ids;
  (void)multipliers;
  (void)vocab_sizes;
  (void)hash_ids;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_ngram_hash_mapping\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_ngram_hash_mapping(B=%lld, S=%lld, N=%lld, "
             "heads=%lld, pad=%lld, reset_on_eos=%lld, elem=%lld, past=%d, "
             "offsets=%d, eos=%d, seg=%d, present=%d)\n",
             (long long)batch, (long long)seq_len, (long long)max_ngram_size,
             (long long)n_head_per_ngram, (long long)pad_id,
             (long long)reset_on_eos, (long long)element_size_bytes,
             past_ids != nullptr, head_offsets != nullptr,
             eos_token_id != nullptr, segment_ids != nullptr,
             present_ids != nullptr);
  return 0;
}

int wrap_compress(RuntimeState *state, void *input, void *condition,
                  void *output, int64_t flatten, int64_t axis,
                  int64_t input_rank, int64_t output_rank,
                  const int64_t *input_shape, const int64_t *output_shape,
                  int64_t condition_len, int64_t num_output_elements,
                  int64_t element_size_bytes) {
  (void)input;
  (void)condition;
  (void)output;
  (void)input_shape;
  (void)output_shape;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_compress\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_compress(flatten=%lld, axis=%lld, in_rank=%lld, "
             "out_rank=%lld, cond_len=%lld, num_out=%lld, elem=%lld)\n",
             (long long)flatten, (long long)axis, (long long)input_rank,
             (long long)output_rank, (long long)condition_len,
             (long long)num_output_elements, (long long)element_size_bytes);
  return 0;
}

int wrap_scatter_elements(RuntimeState *state, void *data, void *indices,
                          void *updates, void *output, int64_t axis,
                          int64_t reduction_id, int64_t rank,
                          const int64_t *data_shape,
                          const int64_t *indices_shape, int64_t num_updates,
                          int64_t element_size_bytes,
                          int64_t indices_element_size_bytes) {
  (void)data;
  (void)indices;
  (void)updates;
  (void)output;
  (void)data_shape;
  (void)indices_shape;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_scatter_elements\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_scatter_elements(axis=%lld, reduction=%lld, "
             "rank=%lld, num_updates=%lld, element_size=%lld, "
             "indices_element_size=%lld)\n",
             (long long)axis, (long long)reduction_id, (long long)rank,
             (long long)num_updates, (long long)element_size_bytes,
             (long long)indices_element_size_bytes);
  return 0;
}

int wrap_gather_elements(RuntimeState *state, void *data, void *indices,
                         void *output, int64_t axis, int64_t rank,
                         const int64_t *data_shape,
                         const int64_t *indices_shape, int64_t num_elements,
                         int64_t element_size_bytes,
                         int64_t indices_element_size_bytes) {
  (void)data;
  (void)indices;
  (void)output;
  (void)data_shape;
  (void)indices_shape;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_gather_elements\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_gather_elements(axis=%lld, rank=%lld, "
             "num_elements=%lld, element_size=%lld, "
             "indices_element_size=%lld)\n",
             (long long)axis, (long long)rank, (long long)num_elements,
             (long long)element_size_bytes,
             (long long)indices_element_size_bytes);
  return 0;
}

int wrap_random_normal_like(RuntimeState *state, void *output, int64_t rank,
                            const int64_t *shape, int64_t mean_bits,
                            int64_t scale_bits, int64_t seed_bits,
                            int64_t has_seed, int64_t data_type) {
  (void)output;
  (void)shape;
  (void)mean_bits;
  (void)scale_bits;
  (void)seed_bits;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_random_normal_like\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_random_normal_like(rank=%lld, has_seed=%lld, "
             "data_type=%lld)\n",
             (long long)rank, (long long)has_seed, (long long)data_type);
  return 0;
}

int wrap_arg_max(RuntimeState *state, void *data, void *indices, int64_t axis,
                 int64_t keepdims, int64_t select_last_index, int64_t rank,
                 const int64_t *data_shape, int64_t data_type) {
  (void)data;
  (void)indices;
  if (!state || !data_shape) {
    fprintf(stderr, "Invalid state in wrap_arg_max\n");
    if (state)
      hipdnn_ep_state_set_error_flag(state, -1);
    return -1;
  }
  int64_t resolved_axis = axis;
  if (resolved_axis < 0)
    resolved_axis += rank;
  if (resolved_axis >= 0 && resolved_axis < rank &&
      data_shape[resolved_axis] <= 0) {
    fprintf(stderr, "[MOCK] wrap_arg_max: empty reduction axis\n");
    hipdnn_ep_state_set_error_flag(state, -1);
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_arg_max(axis=%lld, keepdims=%lld, "
             "select_last_index=%lld, rank=%lld, data_type=%lld)\n",
             (long long)axis, (long long)keepdims, (long long)select_last_index,
             (long long)rank, (long long)data_type);
  return 0;
}

int wrap_top_k_kvalue(RuntimeState *state, void *x, void *k, int64_t k_value,
                      void *values, void *indices, int64_t axis,
                      int64_t largest, int64_t sorted, int64_t rank,
                      const int64_t *x_shape, int64_t num_elements,
                      int64_t data_type) {
  (void)x;
  (void)k;
  (void)k_value;
  (void)values;
  (void)indices;
  (void)x_shape;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_top_k\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_top_k(axis=%lld, largest=%lld, sorted=%lld, "
             "rank=%lld, num_elements=%lld, data_type=%lld)\n",
             (long long)axis, (long long)largest, (long long)sorted,
             (long long)rank, (long long)num_elements, (long long)data_type);
  return 0;
}

int wrap_top_k(RuntimeState *state, void *x, void *k, void *values,
               void *indices, int64_t axis, int64_t largest, int64_t sorted,
               int64_t rank, const int64_t *x_shape, int64_t num_elements,
               int64_t data_type) {
  return wrap_top_k_kvalue(state, x, k, /*k_value=*/-1, values, indices, axis,
                           largest, sorted, rank, x_shape, num_elements,
                           data_type);
}

int wrap_range(RuntimeState *state, void *start, void *limit, void *delta,
               void *output, int64_t output_num_elements, int64_t hip_dtype) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_range\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_range(output_num_elements=%lld, hip_dtype=%lld)\n",
             (long long)output_num_elements, (long long)hip_dtype);
  return 0;
}

int wrap_reduce_max(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_reduce_max\n");
    return -1;
  }

  MOCK_PRINT(
      "[MOCK] wrap_reduce_max(data_num_elements=%lld, "
      "output_num_elements=%lld, axes_num_elements=%lld, data_type=%s(%lld), "
      "keepdims=%lld, noop_with_empty_axes=%lld)\n",
      (long long)data_num_elements, (long long)output_num_elements,
      (long long)axes_num_elements, hipdnn_ep_datatype_name(data_type),
      (long long)data_type, (long long)keepdims,
      (long long)noop_with_empty_axes);

  return 0;
}

int wrap_reduce_min(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_reduce_min\n");
    return -1;
  }

  MOCK_PRINT(
      "[MOCK] wrap_reduce_min(data_num_elements=%lld, "
      "output_num_elements=%lld, axes_num_elements=%lld, data_type=%s(%lld), "
      "keepdims=%lld, noop_with_empty_axes=%lld)\n",
      (long long)data_num_elements, (long long)output_num_elements,
      (long long)axes_num_elements, hipdnn_ep_datatype_name(data_type),
      (long long)data_type, (long long)keepdims,
      (long long)noop_with_empty_axes);

  return 0;
}

int wrap_reduce_sum(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_reduce_sum\n");
    return -1;
  }

  MOCK_PRINT(
      "[MOCK] wrap_reduce_sum(data_num_elements=%lld, "
      "output_num_elements=%lld, axes_num_elements=%lld, data_type=%s(%lld), "
      "keepdims=%lld, noop_with_empty_axes=%lld)\n",
      (long long)data_num_elements, (long long)output_num_elements,
      (long long)axes_num_elements, hipdnn_ep_datatype_name(data_type),
      (long long)data_type, (long long)keepdims,
      (long long)noop_with_empty_axes);

  return 0;
}

int wrap_reduce_mean(RuntimeState *state, void *data, void *axes, void *output,
                     int64_t data_num_elements, int64_t output_num_elements,
                     int64_t axes_num_elements, int64_t data_type,
                     int64_t keepdims, int64_t noop_with_empty_axes) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_reduce_mean\n");
    return -1;
  }

  MOCK_PRINT(
      "[MOCK] wrap_reduce_mean(data_num_elements=%lld, "
      "output_num_elements=%lld, axes_num_elements=%lld, data_type=%s(%lld), "
      "keepdims=%lld, noop_with_empty_axes=%lld)\n",
      (long long)data_num_elements, (long long)output_num_elements,
      (long long)axes_num_elements, hipdnn_ep_datatype_name(data_type),
      (long long)data_type, (long long)keepdims,
      (long long)noop_with_empty_axes);

  return 0;
}

int wrap_reduce_l2(RuntimeState *state, void *data, void *axes, void *output,
                   int64_t data_num_elements, int64_t output_num_elements,
                   int64_t axes_num_elements, int64_t data_type,
                   int64_t keepdims, int64_t noop_with_empty_axes,
                   int64_t inner_size) {
  (void)axes;
  (void)inner_size;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_reduce_l2\n");
    return -1;
  }

  MOCK_PRINT(
      "[MOCK] wrap_reduce_l2(data_num_elements=%lld, "
      "output_num_elements=%lld, axes_num_elements=%lld, data_type=%s(%lld), "
      "keepdims=%lld, noop_with_empty_axes=%lld, inner_size=%lld)\n",
      (long long)data_num_elements, (long long)output_num_elements,
      (long long)axes_num_elements, hipdnn_ep_datatype_name(data_type),
      (long long)data_type, (long long)keepdims,
      (long long)noop_with_empty_axes, (long long)inner_size);

  return 0;
}

int wrap_cast(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t src_data_type,
              int64_t dst_data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_cast\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_cast(num_elements=%lld, src_dtype=%lld, "
             "dst_dtype=%lld)\n",
             (long long)num_elements, (long long)src_data_type,
             (long long)dst_data_type);

  return 0;
}

int wrap_pool(RuntimeState *state, void *input, void *output, void *indices,
              int64_t data_type, int64_t pool_mode, int64_t spatial_rank,
              int64_t N, int64_t C, int64_t in0, int64_t in1, int64_t in2,
              int64_t out0, int64_t out1, int64_t out2, int64_t k0, int64_t k1,
              int64_t k2, int64_t s0, int64_t s1, int64_t s2, int64_t p0,
              int64_t p1, int64_t p2, int64_t dil0, int64_t dil1, int64_t dil2,
              int64_t storage_order, int64_t ceil_mode, int64_t has_indices,
              int64_t count_include_pad, int64_t p) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_pool\n");
    return -1;
  }
  (void)k0;
  (void)k1;
  (void)k2;
  (void)s0;
  (void)s1;
  (void)s2;
  (void)p0;
  (void)p1;
  (void)p2;
  (void)dil0;
  (void)dil1;
  (void)dil2;
  MOCK_PRINT("[MOCK] wrap_pool(mode=%s, dtype=%s(%lld), rank=%lld, N=%lld, "
             "C=%lld, in=[%lld,%lld,%lld], out=[%lld,%lld,%lld], "
             "storage_order=%lld, ceil_mode=%lld, has_indices=%lld, "
             "count_include_pad=%lld, p=%lld, in=%s, out=%s, idx=%s)\n",
             hipdnn_ep_pool_mode_name(pool_mode),
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)spatial_rank, (long long)N, (long long)C,
             (long long)in0, (long long)in1, (long long)in2, (long long)out0,
             (long long)out1, (long long)out2, (long long)storage_order,
             (long long)ceil_mode, (long long)has_indices,
             (long long)count_include_pad, (long long)p, input ? "yes" : "null",
             output ? "yes" : "null", indices ? "yes" : "null");
  return 0;
}

int wrap_pool_tile_nhwc(RuntimeState *state, void *input, void *output,
                        int64_t data_type, int64_t pool_mode, int64_t N,
                        int64_t H, int64_t W, int64_t C, int64_t K) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_pool_tile_nhwc\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_pool_tile_nhwc(mode=%s, dtype=%s(%lld), N=%lld, "
             "H=%lld, W=%lld, C=%lld, K=%lld, in=%s, out=%s)\n",
             hipdnn_ep_pool_mode_name(pool_mode),
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)N, (long long)H, (long long)W, (long long)C,
             (long long)K, input ? "yes" : "null", output ? "yes" : "null");
  return 0;
}

int wrap_pool_qdq(RuntimeState *state, void *input, void *output, void *indices,
                  int64_t data_type, int64_t pool_mode, int64_t spatial_rank,
                  int64_t N, int64_t C, int64_t in0, int64_t in1, int64_t in2,
                  int64_t out0, int64_t out1, int64_t out2, int64_t k0,
                  int64_t k1, int64_t k2, int64_t s0, int64_t s1, int64_t s2,
                  int64_t p0, int64_t p1, int64_t p2, int64_t dil0,
                  int64_t dil1, int64_t dil2, int64_t storage_order,
                  int64_t ceil_mode, int64_t has_indices,
                  int64_t count_include_pad, int64_t p, float input_scale,
                  int64_t input_zp, float output_scale, int64_t output_zp) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_pool_qdq\n");
    return -1;
  }
  (void)input;
  (void)output;
  (void)indices;
  (void)N;
  (void)C;
  (void)in0;
  (void)in1;
  (void)in2;
  (void)out0;
  (void)out1;
  (void)out2;
  (void)k0;
  (void)k1;
  (void)k2;
  (void)s0;
  (void)s1;
  (void)s2;
  (void)p0;
  (void)p1;
  (void)p2;
  (void)dil0;
  (void)dil1;
  (void)dil2;
  (void)storage_order;
  (void)ceil_mode;
  (void)has_indices;
  (void)count_include_pad;
  (void)p;
  MOCK_PRINT("[MOCK] wrap_pool_qdq(mode=%s, dtype=%s(%lld), rank=%lld, "
             "in=(%g, %lld), out=(%g, %lld))\n",
             hipdnn_ep_pool_mode_name(pool_mode),
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)spatial_rank, (double)input_scale, (long long)input_zp,
             (double)output_scale, (long long)output_zp);
  return 0;
}

int wrap_resize(RuntimeState *state, void *input, void *output,
                int64_t data_type, int64_t spatial_rank, int64_t N, int64_t C,
                int64_t in0, int64_t in1, int64_t in2, int64_t out0,
                int64_t out1, int64_t out2, int64_t mode,
                int64_t coord_transform, int64_t nearest_mode) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_resize\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_resize(dtype=%s(%lld), rank=%lld, N=%lld, C=%lld, "
             "in=[%lld,%lld,%lld], out=[%lld,%lld,%lld], mode=%lld, "
             "coord_transform=%lld, nearest_mode=%lld, in=%s, out=%s)\n",
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)spatial_rank, (long long)N, (long long)C,
             (long long)in0, (long long)in1, (long long)in2, (long long)out0,
             (long long)out1, (long long)out2, (long long)mode,
             (long long)coord_transform, (long long)nearest_mode,
             input ? "yes" : "null", output ? "yes" : "null");
  return 0;
}

int wrap_resize_scaled(RuntimeState *state, void *input, void *output,
                       int64_t data_type, int64_t spatial_rank, int64_t N,
                       int64_t C, int64_t in0, int64_t in1, int64_t in2,
                       int64_t out0, int64_t out1, int64_t out2, int64_t mode,
                       int64_t coord_transform, int64_t nearest_mode,
                       double scale0, double scale1, double scale2) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_resize_scaled\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_resize_scaled(dtype=%s(%lld), rank=%lld, N=%lld, "
             "C=%lld, in=[%lld,%lld,%lld], out=[%lld,%lld,%lld], mode=%lld, "
             "coord_transform=%lld, nearest_mode=%lld, scales=[%g,%g,%g], "
             "in=%s, out=%s)\n",
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)spatial_rank, (long long)N, (long long)C,
             (long long)in0, (long long)in1, (long long)in2, (long long)out0,
             (long long)out1, (long long)out2, (long long)mode,
             (long long)coord_transform, (long long)nearest_mode, scale0,
             scale1, scale2, input ? "yes" : "null", output ? "yes" : "null");
  return 0;
}

int wrap_grid_sample(RuntimeState *state, void *input, void *grid, void *output,
                     int64_t data_type, int64_t n, int64_t c, int64_t in_h,
                     int64_t in_w, int64_t out_h, int64_t out_w, int64_t mode,
                     int64_t padding_mode, int64_t align_corners) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_grid_sample\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_grid_sample(dtype=%s(%lld), N=%lld, C=%lld, "
             "in=%lldx%lld, out=%lldx%lld, mode=%lld, pad=%lld, align=%lld)\n",
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)n, (long long)c, (long long)in_h, (long long)in_w,
             (long long)out_h, (long long)out_w, (long long)mode,
             (long long)padding_mode, (long long)align_corners);
  (void)input;
  (void)grid;
  (void)output;
  return 0;
}

int wrap_roi_align(RuntimeState *state, void *input, void *rois,
                   void *batch_indices, void *output, int64_t data_type,
                   int64_t n, int64_t c, int64_t in_h, int64_t in_w,
                   int64_t num_rois, int64_t out_h, int64_t out_w,
                   int64_t sampling_ratio, float spatial_scale,
                   int64_t half_pixel, int64_t mode) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_roi_align\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_roi_align(dtype=%s(%lld), N=%lld, C=%lld, "
             "in=%lldx%lld, rois=%lld, out=%lldx%lld, sampling_ratio=%lld, "
             "spatial_scale=%f, half_pixel=%lld, mode=%lld)\n",
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)n, (long long)c, (long long)in_h, (long long)in_w,
             (long long)num_rois, (long long)out_h, (long long)out_w,
             (long long)sampling_ratio, (double)spatial_scale,
             (long long)half_pixel, (long long)mode);
  (void)input;
  (void)rois;
  (void)batch_indices;
  (void)output;
  return 0;
}

int wrap_global_pool(RuntimeState *state, void *input, void *output,
                     int64_t outer, int64_t reduce_size, int64_t data_type,
                     int64_t mode, int64_t p) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_global_pool\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_global_pool(mode=%s(%lld), p=%lld, outer=%lld, "
             "reduce_size=%lld, data_type=%s(%lld), elem_size=%lld, in=%s, "
             "out=%s)\n",
             hipdnn_ep_global_pool_mode_name(mode), (long long)mode,
             (long long)p, (long long)outer, (long long)reduce_size,
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (long long)hipdnn_ep_datatype_size(data_type),
             input ? "yes" : "null", output ? "yes" : "null");

  return 0;
}

int wrap_bias_gelu(RuntimeState *state, void *data, void *bias, void *output,
                   int64_t num_elements, int64_t bias_len, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_bias_gelu\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_bias_gelu(num_elements=%lld, bias_len=%lld, "
             "data_type=%s(%lld))\n",
             (long long)num_elements, (long long)bias_len,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);

  return 0;
}

int wrap_fast_gelu(RuntimeState *state, void *input, void *bias, void *output,
                   int64_t num_elements, int64_t bias_len, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_fast_gelu\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_fast_gelu(num_elements=%lld, bias_len=%lld, "
             "data_type=%s(%lld), bias=%s)\n",
             (long long)num_elements, (long long)bias_len,
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             bias ? "yes" : "null");

  return 0;
}

int wrap_softplus(RuntimeState *state, void *input, void *output,
                  int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_softplus\n");
    return -1;
  }

  if (data_type != HIPDNN_EP_DATATYPE_FLOAT &&
      data_type != HIPDNN_EP_DATATYPE_HALF) {
    fprintf(stderr, "[MOCK] wrap_softplus: unsupported data_type %s(%lld)\n",
            hipdnn_ep_datatype_name(data_type), (long long)data_type);
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_softplus(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);

  return 0;
}

int wrap_trilu(RuntimeState *state, void *input, void *output,
               int64_t input_elements, int64_t num_elements, int64_t rows,
               int64_t cols, int64_t k, int64_t upper, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_trilu\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_trilu(input_elements=%lld, num_elements=%lld, "
             "rows=%lld, cols=%lld, k=%lld, upper=%lld, data_type=%s(%lld))\n",
             (long long)input_elements, (long long)num_elements,
             (long long)rows, (long long)cols, (long long)k, (long long)upper,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  (void)input;
  (void)output;
  return 0;
}

int wrap_leaky_relu(RuntimeState *state, void *input, void *output,
                    int64_t num_elements, int64_t data_type, double alpha) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_leaky_relu\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_leaky_relu(num_elements=%lld, data_type=%s(%lld), "
             "alpha=%f)\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type, alpha);

  return 0;
}

int wrap_prelu(RuntimeState *state, void *x, void *slope, void *output,
               const int64_t *x_shape, int64_t x_rank,
               const int64_t *slope_shape, int64_t slope_rank,
               const int64_t *out_shape, int64_t out_rank, int64_t data_type) {
  (void)x;
  (void)slope;
  (void)output;
  (void)x_shape;
  (void)slope_shape;
  (void)out_shape;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_prelu\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_prelu(x_rank=%lld, slope_rank=%lld, out_rank=%lld, "
             "data_type=%s(%lld))\n",
             (long long)x_rank, (long long)slope_rank, (long long)out_rank,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  return 0;
}

int wrap_lrn(RuntimeState *state, const void *input, void *output, int64_t n,
             int64_t channels, int64_t spatial, int64_t size, double alpha,
             double beta, double bias, int64_t data_type) {
  (void)input;
  (void)output;
  (void)alpha;
  (void)beta;
  (void)bias;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_lrn\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_lrn(n=%lld, channels=%lld, spatial=%lld, size=%lld, "
             "data_type=%s(%lld))\n",
             (long long)n, (long long)channels, (long long)spatial,
             (long long)size, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_pow(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type, double exponent) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_pow\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_pow(num_elements=%lld, data_type=%s(%lld), "
             "exponent=%f)\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type, exponent);
  return 0;
}

int wrap_swish(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type, double alpha,
               double input_scale) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_swish\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_swish(num_elements=%lld, data_type=%s(%lld), "
             "alpha=%f, input_scale=%f)\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type, alpha, input_scale);
  return 0;
}

int wrap_swiglu(RuntimeState *state, void *gate, void *up, void *output,
                int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_swiglu\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_swiglu(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_geglu(RuntimeState *state, void *input, void *output, int64_t rows,
               int64_t half_cols, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid argument in wrap_geglu\n");
    return -1;
  }
  if (rows <= 0 || half_cols <= 0)
    return 0;
  if (!input || !output) {
    fprintf(stderr, "Invalid argument in wrap_geglu\n");
    return -1;
  }
  MOCK_PRINT(
      "[MOCK] wrap_geglu(rows=%lld, half_cols=%lld, data_type=%s(%lld))\n",
      (long long)rows, (long long)half_cols, hipdnn_ep_datatype_name(data_type),
      (long long)data_type);
  return 0;
}

int wrap_gemm_geglu(RuntimeState *state, const void *input, const void *weight,
                    const void *bias, void *output, int64_t M, int64_t K,
                    int64_t H) {
  if (!state || !input || !weight || !bias || !output) {
    fprintf(stderr, "Invalid argument in wrap_gemm_geglu\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_gemm_geglu(M=%lld, K=%lld, H=%lld)\n", (long long)M,
             (long long)K, (long long)H);
  return 0;
}

// Mock impl of the runtime symbol referenced by the hip.miopen.softmax
// lowering. Signature must match lib/Runtime/real/activation.cpp.
extern "C" int hip_softmax_typed(RuntimeState *state, const void *input,
                                 void *output, int64_t rows, int64_t cols,
                                 int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in hip_softmax_typed\n");
    return -1;
  }
  (void)input;
  (void)output;
  MOCK_PRINT("[MOCK] hip_softmax_typed(rows=%lld, cols=%lld, "
             "data_type=%s(%lld))\n",
             (long long)rows, (long long)cols,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  return 0;
}

// Mock impl of the runtime symbol referenced by the non-last-axis
// hip.miopen.softmax lowering. Signature must match
// lib/Runtime/real/activation.cpp.
extern "C" int hip_softmax_strided_typed(RuntimeState *state, const void *input,
                                         void *output, int64_t outer,
                                         int64_t axis_len, int64_t inner,
                                         int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in hip_softmax_strided_typed\n");
    return -1;
  }
  (void)input;
  (void)output;
  MOCK_PRINT("[MOCK] hip_softmax_strided_typed(outer=%lld, axis_len=%lld, "
             "inner=%lld, data_type=%s(%lld))\n",
             (long long)outer, (long long)axis_len, (long long)inner,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  return 0;
}

extern "C" int hip_log_softmax_typed(RuntimeState *state, const void *input,
                                     void *output, int64_t rows, int64_t cols,
                                     int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in hip_log_softmax_typed\n");
    return -1;
  }
  (void)input;
  (void)output;
  MOCK_PRINT("[MOCK] hip_log_softmax_typed(rows=%lld, cols=%lld, "
             "data_type=%s(%lld))\n",
             (long long)rows, (long long)cols,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  return 0;
}

// Signature must match lib/Runtime/real/activation.cpp.
extern "C" int hip_softmax_typed_qdq(RuntimeState *state, const void *input,
                                     void *output, int64_t rows, int64_t cols,
                                     int64_t data_type, float input_scale,
                                     int64_t input_zp, float output_scale,
                                     int64_t output_zp) {
  if (!state) {
    fprintf(stderr, "Invalid state in hip_softmax_typed_qdq\n");
    return -1;
  }
  (void)input;
  (void)output;
  MOCK_PRINT("[MOCK] hip_softmax_typed_qdq(rows=%lld, cols=%lld, "
             "data_type=%s(%lld), in=(%g, %lld), out=(%g, %lld))\n",
             (long long)rows, (long long)cols,
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             (double)input_scale, (long long)input_zp, (double)output_scale,
             (long long)output_zp);
  return 0;
}
// Signature must match lib/Runtime/real/activation.cpp.
extern "C" int hip_scaled_masked_softmax(
    RuntimeState *state, const void *input, const void *row_ids,
    const void *col_ids, void *output, int64_t outer, int64_t rows,
    int64_t cols, int64_t row_ids_len, int64_t col_ids_len,
    int64_t elem_size_bytes, float scale, float fill) {
  if (!state) {
    fprintf(stderr, "Invalid state in hip_scaled_masked_softmax\n");
    return -1;
  }
  (void)input;
  (void)row_ids;
  (void)col_ids;
  (void)output;
  MOCK_PRINT("[MOCK] hip_scaled_masked_softmax(outer=%lld, rows=%lld, "
             "cols=%lld, row_ids=%lld, col_ids=%lld, elem_size=%lld, "
             "scale=%g, fill=%g)\n",
             (long long)outer, (long long)rows, (long long)cols,
             (long long)row_ids_len, (long long)col_ids_len,
             (long long)elem_size_bytes, (double)scale, (double)fill);
  return 0;
}

int wrap_rotary_embedding(RuntimeState *state, void *input, void *position_ids,
                          void *cos_cache, void *sin_cache, void *output,
                          int64_t interleaved, int64_t batch_size,
                          int64_t seq_len, int64_t num_heads, int64_t head_dim,
                          int64_t rotary_dim, int64_t cos_cache_num_elements,
                          int64_t element_size_bytes, int64_t is_bnsh) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_rotary_embedding\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_rotary_embedding(interleaved=%lld, batch=%lld, "
             "seq_len=%lld, num_heads=%lld, head_dim=%lld, rotary_dim=%lld, "
             "cos_cache_num_elements=%lld, element_size=%lld, is_bnsh=%lld)\n",
             (long long)interleaved, (long long)batch_size, (long long)seq_len,
             (long long)num_heads, (long long)head_dim, (long long)rotary_dim,
             (long long)cos_cache_num_elements, (long long)element_size_bytes,
             (long long)is_bnsh);

  return 0;
}

int wrap_mrotary_embedding(RuntimeState *state, void *input, void *position_ids,
                           void *cos_cache, void *sin_cache, void *output,
                           int64_t batch_size, int64_t seq_len,
                           int64_t num_heads, int64_t head_dim,
                           int64_t rotary_dim, int64_t max_position,
                           int64_t section_t, int64_t section_h,
                           int64_t section_w, int64_t mrope_layout, float scale,
                           int64_t element_size_bytes, int64_t position_batch,
                           int64_t position_seq_len, int64_t sin_rows) {
  if (!state || !input || !position_ids || !cos_cache || !sin_cache ||
      !output) {
    fprintf(stderr, "Invalid required argument in wrap_mrotary_embedding\n");
    return -1;
  }
  (void)position_batch;
  (void)position_seq_len;
  (void)sin_rows;
  MOCK_PRINT(
      "[MOCK] wrap_mrotary_embedding(batch=%lld, seq_len=%lld, "
      "num_heads=%lld, head_dim=%lld, rotary_dim=%lld, "
      "max_position=%lld, section=[%lld,%lld,%lld], layout=%lld, "
      "scale=%f, element_size=%lld)\n",
      (long long)batch_size, (long long)seq_len, (long long)num_heads,
      (long long)head_dim, (long long)rotary_dim, (long long)max_position,
      (long long)section_t, (long long)section_h, (long long)section_w,
      (long long)mrope_layout, (double)scale, (long long)element_size_bytes);
  return 0;
}

int wrap_rms_norm(RuntimeState *state, void *input, void *scale, void *output,
                  int64_t input_num_elements, int64_t scale_num_elements,
                  int64_t norm_num_elements, int64_t input_dtype,
                  int64_t scale_dtype, int64_t output_dtype, int64_t axis,
                  float epsilon, int64_t stash_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_rms_norm\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_rms_norm(input_num_elements=%lld, "
             "scale_num_elements=%lld, norm_num_elements=%lld, "
             "dtype in/scale/out=%lld/%lld/%lld, axis=%lld, epsilon=%f, "
             "stash_type=%lld)\n",
             (long long)input_num_elements, (long long)scale_num_elements,
             (long long)norm_num_elements, (long long)input_dtype,
             (long long)scale_dtype, (long long)output_dtype, (long long)axis,
             (double)epsilon, (long long)stash_type);

  return 0;
}

int wrap_rms_norm_steps(RuntimeState *state, void *input, void *scale,
                        void *output, int64_t input_num_elements,
                        int64_t scale_num_elements, int64_t norm_num_elements,
                        int64_t input_dtype, int64_t scale_dtype,
                        int64_t output_dtype, int64_t axis, float epsilon,
                        int64_t stash_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_rms_norm_steps\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_rms_norm_steps(input_num_elements=%lld, "
             "scale_num_elements=%lld, norm_num_elements=%lld, "
             "dtype in/scale/out=%lld/%lld/%lld, axis=%lld, epsilon=%f, "
             "stash_type=%lld)\n",
             (long long)input_num_elements, (long long)scale_num_elements,
             (long long)norm_num_elements, (long long)input_dtype,
             (long long)scale_dtype, (long long)output_dtype, (long long)axis,
             (double)epsilon, (long long)stash_type);
  return 0;
}

int wrap_gated_rms_norm(RuntimeState *state, void *input, void *scale,
                        void *gate, void *output, int64_t input_num_elements,
                        int64_t norm_size, int64_t input_dtype,
                        int64_t scale_dtype, int64_t gate_dtype,
                        int64_t output_dtype, int64_t activation,
                        float epsilon) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_gated_rms_norm\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_gated_rms_norm(input_num_elements=%lld, "
             "norm_size=%lld, dtype in/scale/gate/out=%lld/%lld/%lld/%lld, "
             "activation=%lld, epsilon=%f)\n",
             (long long)input_num_elements, (long long)norm_size,
             (long long)input_dtype, (long long)scale_dtype,
             (long long)gate_dtype, (long long)output_dtype,
             (long long)activation, (double)epsilon);

  return 0;
}

int wrap_engram_gate(RuntimeState *state, void *key, void *query, void *value,
                     void *key_scale, void *query_scale, void *conv_scale,
                     void *output, void *normed, int64_t key_num_elements,
                     int64_t hc, int64_t hidden, int64_t element_size_bytes,
                     float epsilon) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_engram_gate\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_engram_gate(key_num_elements=%lld, hc=%lld, "
             "hidden=%lld, normed=%s, element_size=%lld, epsilon=%f)\n",
             (long long)key_num_elements, (long long)hc, (long long)hidden,
             normed ? "yes" : "no", (long long)element_size_bytes,
             (double)epsilon);

  return 0;
}

int wrap_hyper_connection_pre_mix(
    RuntimeState *state, void *streams, void *pre_mix, void *output,
    int64_t stream_num_elements, int64_t branches, int64_t hidden,
    int64_t feature_gate, int64_t gate_sigmoid, int64_t element_size_bytes,
    float reduction_scale, void *a_quant, void *a_scale) {
  (void)gate_sigmoid;
  (void)streams;
  (void)pre_mix;
  (void)output;
  (void)a_scale;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_hyper_connection_pre_mix\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_hyper_connection_pre_mix(elements=%lld, "
             "branches=%lld, hidden=%lld, feature_gate=%lld, "
             "element_size=%lld, scale=%f, quant=%s)\n",
             (long long)stream_num_elements, (long long)branches,
             (long long)hidden, (long long)feature_gate,
             (long long)element_size_bytes, (double)reduction_scale,
             a_quant ? "yes" : "no");
  return 0;
}

int wrap_hyper_connection_up_pre_mix(
    RuntimeState *state, int op_state_slot, void *x, void *weights,
    void *scales, void *zero_points, void *bias, void *streams, void *silu_out,
    void *gate, void *output, void *a_quant, void *a_scale, int64_t M,
    int64_t batch_count, int64_t K, int64_t N, int64_t bits, int64_t block_size,
    int64_t zp_elem_size, int64_t scale_elem_size, int64_t data_type,
    double silu_alpha, double silu_scale, int64_t stream_num_elements,
    int64_t branches, int64_t hidden, int64_t gate_sigmoid,
    float reduction_scale) {
  (void)op_state_slot;
  (void)x;
  (void)weights;
  (void)scales;
  (void)bias;
  (void)streams;
  (void)silu_out;
  (void)gate;
  (void)output;
  (void)a_scale;
  (void)zp_elem_size;
  (void)scale_elem_size;
  (void)data_type;
  (void)silu_alpha;
  (void)gate_sigmoid;
  (void)stream_num_elements;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_hyper_connection_up_pre_mix\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_hyper_connection_up_pre_mix(M=%lld, batch=%lld, "
             "K=%lld, N=%lld, bits=%lld, block_size=%lld, zp=%s, "
             "silu_scale=%f, branches=%lld, hidden=%lld, scale=%f, "
             "quant=%s)\n",
             (long long)M, (long long)batch_count, (long long)K, (long long)N,
             (long long)bits, (long long)block_size, zero_points ? "yes" : "no",
             silu_scale, (long long)branches, (long long)hidden,
             (double)reduction_scale, a_quant ? "yes" : "no");
  return 0;
}

int wrap_hyper_connection_post_mix(RuntimeState *state, void *streams,
                                   void *block_output, void *post_mix,
                                   void *stream_mix, void *output,
                                   int64_t stream_num_elements,
                                   int64_t branches, int64_t hidden,
                                   int64_t feature_gate,
                                   int64_t element_size_bytes) {
  (void)streams;
  (void)block_output;
  (void)post_mix;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_hyper_connection_post_mix\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_hyper_connection_post_mix(elements=%lld, "
             "branches=%lld, hidden=%lld, feature_gate=%lld, "
             "stream_mix=%s, element_size=%lld)\n",
             (long long)stream_num_elements, (long long)branches,
             (long long)hidden, (long long)feature_gate,
             stream_mix ? "yes" : "no", (long long)element_size_bytes);
  return 0;
}

int wrap_hyper_connection_post_mix_norm(
    RuntimeState *state, void *streams, void *block_output, void *gate,
    void *stream_mix, void *norm_scale, void *residual, void *normed,
    int64_t stream_num_elements, int64_t branches, int64_t hidden,
    int64_t feature_gate, int64_t gate_activation, int64_t element_size_bytes,
    float epsilon, void *a_quant, void *a_scale) {
  (void)streams;
  (void)block_output;
  (void)gate;
  (void)norm_scale;
  (void)residual;
  (void)normed;
  (void)a_scale;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_hyper_connection_post_mix_norm\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_hyper_connection_post_mix_norm(elements=%lld, "
             "branches=%lld, hidden=%lld, feature_gate=%lld, "
             "gate_activation=%lld, stream_mix=%s, element_size=%lld, "
             "epsilon=%f, quant=%s)\n",
             (long long)stream_num_elements, (long long)branches,
             (long long)hidden, (long long)feature_gate,
             (long long)gate_activation, stream_mix ? "yes" : "no",
             (long long)element_size_bytes, (double)epsilon,
             a_quant ? "yes" : "no");
  return 0;
}

int wrap_hyper_connection_pre_mix_q8_1(
    RuntimeState *state, const float *streams, const float *pre_mix,
    float *output, void *quantized, int64_t stream_num_elements,
    int64_t branches, int64_t hidden, int64_t feature_gate,
    int64_t gate_sigmoid, float reduction_scale) {
  (void)feature_gate, (void)gate_sigmoid, (void)reduction_scale;
  if (!state || !streams || !pre_mix || !output || !quantized)
    return -1;
  MOCK_PRINT("[MOCK] wrap_hyper_connection_pre_mix_q8_1(elements=%lld, "
             "branches=%lld, hidden=%lld)\n",
             (long long)stream_num_elements, (long long)branches,
             (long long)hidden);
  return 0;
}

int wrap_hyper_connection_post_mix_norm_q8_1(
    RuntimeState *state, const float *streams, const float *block_output,
    const float *gate, const float *stream_mix, const float *norm_scale,
    float *residual, float *normed, void *quantized,
    int64_t stream_num_elements, int64_t branches, int64_t hidden,
    int64_t feature_gate, int64_t gate_activation, float epsilon) {
  (void)stream_mix, (void)feature_gate, (void)gate_activation, (void)epsilon;
  if (!state || !streams || !block_output || !gate || !norm_scale ||
      !residual || !normed || !quantized)
    return -1;
  MOCK_PRINT("[MOCK] wrap_hyper_connection_post_mix_norm_q8_1(elements=%lld, "
             "branches=%lld, hidden=%lld)\n",
             (long long)stream_num_elements, (long long)branches,
             (long long)hidden);
  return 0;
}

int wrap_skip_simplified_layer_norm(
    RuntimeState *state, void *input, void *skip, void *gamma, void *bias,
    void *output, void *input_skip_bias_sum, int64_t input_num_elements,
    int64_t gamma_num_elements, int64_t element_size_bytes, float epsilon,
    void *a_quant, void *a_scale, int64_t quant_block_size) {
  (void)a_scale;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_skip_simplified_layer_norm\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_skip_simplified_layer_norm(input_num_elements=%lld, "
             "gamma_num_elements=%lld, element_size=%lld, epsilon=%f, "
             "bias=%s, input_skip_bias_sum=%s, quant=%s, "
             "quant_block_size=%lld)\n",
             (long long)input_num_elements, (long long)gamma_num_elements,
             (long long)element_size_bytes, (double)epsilon,
             bias ? "yes" : "no", input_skip_bias_sum ? "yes" : "no",
             a_quant ? "yes" : "no", (long long)quant_block_size);

  return 0;
}

int wrap_skip_simplified_layer_norm_mixed(
    RuntimeState *state, void *input, void *skip, void *gamma, void *bias,
    void *output, void *input_skip_bias_sum, int64_t input_num_elements,
    int64_t gamma_num_elements, int64_t input_element_size,
    int64_t skip_element_size, int64_t gamma_element_size,
    int64_t output_element_size, int64_t sum_element_size, float epsilon,
    int32_t round_sum) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_skip_simplified_layer_norm_mixed\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_skip_simplified_layer_norm_mixed("
             "input_num_elements=%lld, gamma_num_elements=%lld, "
             "element_sizes=%lld/%lld/%lld/%lld/%lld, epsilon=%f, bias=%s, "
             "input_skip_bias_sum=%s, round_sum=%d)\n",
             (long long)input_num_elements, (long long)gamma_num_elements,
             (long long)input_element_size, (long long)skip_element_size,
             (long long)gamma_element_size, (long long)output_element_size,
             (long long)sum_element_size, (double)epsilon, bias ? "yes" : "no",
             input_skip_bias_sum ? "yes" : "no", (int)round_sum);

  return 0;
}

int wrap_matmul_nbits(RuntimeState *state, int op_state_slot, const void *A,
                      const void *B, const void *scales,
                      const void *zero_points, const void *g_idx,
                      const void *bias, void *output, int64_t M, int64_t N,
                      int64_t K, int64_t batch_count, int64_t bits,
                      int64_t block_size, int64_t elem_size,
                      int64_t zp_elem_size, int64_t scale_elem_size) {
  (void)op_state_slot;
  (void)scale_elem_size;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_matmul_nbits\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_matmul_nbits(M=%lld, N=%lld, K=%lld, "
             "batch=%lld, bits=%lld, block_size=%lld, elem_size=%lld, "
             "zero_points=%s, g_idx=%s, bias=%s)\n",
             (long long)M, (long long)N, (long long)K, (long long)batch_count,
             (long long)bits, (long long)block_size, (long long)elem_size,
             zero_points ? "yes" : "null", g_idx ? "yes" : "null",
             bias ? "yes" : "null");

  return 0;
}

int wrap_matmul_nbits_hc_pre_mix(
    RuntimeState *state, int op_state_slot, const void *A, const void *B,
    const void *scales, const void *streams, void *output, int64_t rows,
    int64_t N, int64_t K, int64_t bits, int64_t block_size, int64_t elem_size,
    int64_t scale_elem_size, int64_t branches, int64_t hidden,
    float reduction_scale, void *a_quant, void *a_scale) {
  (void)op_state_slot;
  (void)A;
  (void)B;
  (void)scales;
  (void)streams;
  (void)output;
  (void)a_quant;
  (void)a_scale;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_matmul_nbits_hc_pre_mix\n");
    return -1;
  }
  MOCK_PRINT(
      "[MOCK] wrap_matmul_nbits_hc_pre_mix(rows=%lld, N=%lld, K=%lld, "
      "bits=%lld, block_size=%lld, elem_size=%lld, scale_elem_size=%lld, "
      "branches=%lld, hidden=%lld, scale=%f)\n",
      (long long)rows, (long long)N, (long long)K, (long long)bits,
      (long long)block_size, (long long)elem_size, (long long)scale_elem_size,
      (long long)branches, (long long)hidden, (double)reduction_scale);
  return 0;
}

int wrap_dequant_bnb4(RuntimeState *state, void *packed, void *absmax,
                      void *output, int64_t n, int64_t k, int64_t block_size,
                      int64_t quant_type) {
  (void)packed;
  (void)absmax;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_dequant_bnb4\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_dequant_bnb4(N=%lld, K=%lld, block_size=%lld, "
             "quant_type=%lld)\n",
             (long long)n, (long long)k, (long long)block_size,
             (long long)quant_type);
  return 0;
}

int wrap_matmul_nbits_group(
    RuntimeState *state, int op_state_slot, const void *A, int64_t nseg,
    const void *B0, const void *B1, const void *B2, const void *B3,
    const void *scales0, const void *scales1, const void *scales2,
    const void *scales3, const void *zero_points0, const void *zero_points1,
    const void *zero_points2, const void *zero_points3, void *out0, void *out1,
    void *out2, void *out3, int64_t N0, int64_t N1, int64_t N2, int64_t N3,
    int64_t M, int64_t K, int64_t batch_count, int64_t bits, int64_t block_size,
    int64_t elem_size, int64_t zp_elem_size, int64_t scale_elem_size,
    int64_t epilogue, const void *a_quant, const void *a_scale) {
  (void)op_state_slot;
  (void)zero_points1;
  (void)zero_points2;
  (void)zero_points3;
  (void)a_quant;
  (void)a_scale;
  (void)A;
  (void)B0;
  (void)B1;
  (void)B2;
  (void)B3;
  (void)scales0;
  (void)scales1;
  (void)scales2;
  (void)scales3;
  (void)out0;
  (void)out1;
  (void)out2;
  (void)out3;
  (void)zp_elem_size;
  (void)scale_elem_size;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_matmul_nbits_group\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_matmul_nbits_group(nseg=%lld, N=%lld+%lld+%lld+%lld, "
             "M=%lld, K=%lld, batch=%lld, bits=%lld, block_size=%lld, "
             "elem_size=%lld, epilogue=%lld, zero_points=%s)\n",
             (long long)nseg, (long long)N0, (long long)N1, (long long)N2,
             (long long)N3, (long long)M, (long long)K, (long long)batch_count,
             (long long)bits, (long long)block_size, (long long)elem_size,
             (long long)epilogue, zero_points0 ? "yes" : "null");

  return 0;
}

int wrap_gather_block_quantized(
    RuntimeState *state, const void *data, const void *indices,
    const void *scales, const void *zero_points, void *output,
    const int64_t *data_shape, int64_t data_rank, const int64_t *indices_shape,
    int64_t indices_rank, const int64_t *scales_shape, int64_t scales_rank,
    const int64_t *output_shape, int64_t output_rank, int64_t bits,
    int64_t block_size, int64_t gather_axis, int64_t quantize_axis,
    int64_t data_dtype, int64_t indices_dtype, int64_t scales_dtype) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_gather_block_quantized\n");
    return -1;
  }
  (void)data;
  (void)indices;
  (void)scales;
  (void)zero_points;
  (void)output;
  (void)data_shape;
  (void)indices_shape;
  (void)scales_shape;
  (void)output_shape;

  MOCK_PRINT(
      "[MOCK] wrap_gather_block_quantized(data_rank=%lld, indices_rank=%lld, "
      "scales_rank=%lld, output_rank=%lld, bits=%lld, block_size=%lld, "
      "gather_axis=%lld, quantize_axis=%lld, data_dtype=%s(%lld), "
      "indices_dtype=%s(%lld), scales_dtype=%s(%lld), zero_points=%s)\n",
      (long long)data_rank, (long long)indices_rank, (long long)scales_rank,
      (long long)output_rank, (long long)bits, (long long)block_size,
      (long long)gather_axis, (long long)quantize_axis,
      hipdnn_ep_datatype_name(data_dtype), (long long)data_dtype,
      hipdnn_ep_datatype_name(indices_dtype), (long long)indices_dtype,
      hipdnn_ep_datatype_name(scales_dtype), (long long)scales_dtype,
      zero_points ? "yes" : "null");
  return 0;
}

int wrap_gather_block_quantized_from_file(
    RuntimeState *state, int64_t constant_index, const void *indices,
    const void *scales, const void *zero_points, void *output,
    const int64_t *data_shape, int64_t data_rank, const int64_t *indices_shape,
    int64_t indices_rank, const int64_t *scales_shape, int64_t scales_rank,
    const int64_t *output_shape, int64_t output_rank, int64_t bits,
    int64_t block_size, int64_t gather_axis, int64_t quantize_axis,
    int64_t data_dtype, int64_t indices_dtype, int64_t scales_dtype) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_gather_block_quantized_from_file\n");
    return -1;
  }
  (void)indices;
  (void)scales;
  (void)zero_points;
  (void)output;
  (void)data_shape;
  (void)indices_shape;
  (void)scales_shape;
  (void)output_shape;
  (void)data_dtype;
  (void)indices_dtype;
  (void)scales_dtype;

  MOCK_PRINT("[MOCK] wrap_gather_block_quantized_from_file(constant=%lld, "
             "data_rank=%lld, indices_rank=%lld, scales_rank=%lld, "
             "output_rank=%lld, bits=%lld, block_size=%lld, gather_axis=%lld, "
             "quantize_axis=%lld)\n",
             (long long)constant_index, (long long)data_rank,
             (long long)indices_rank, (long long)scales_rank,
             (long long)output_rank, (long long)bits, (long long)block_size,
             (long long)gather_axis, (long long)quantize_axis);
  return 0;
}

int wrap_quantize_linear(RuntimeState *state, const void *input,
                         const void *scale, const void *zero_point,
                         void *output, const int64_t *input_shape,
                         int64_t input_rank, const int64_t *scale_shape,
                         int64_t scale_rank, int64_t axis, int64_t block_size,
                         int64_t precision, int64_t saturate,
                         int64_t input_dtype, int64_t scale_dtype,
                         int64_t output_dtype, int64_t output_bits) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_quantize_linear\n");
    return -1;
  }
  (void)input;
  (void)scale;
  (void)output;
  (void)input_shape;
  (void)scale_shape;

  MOCK_PRINT("[MOCK] wrap_quantize_linear(input_rank=%lld, scale_rank=%lld, "
             "axis=%lld, block_size=%lld, precision=%lld, saturate=%lld, "
             "input_dtype=%s(%lld), "
             "scale_dtype=%s(%lld), output_dtype=%s(%lld), output_bits=%lld, "
             "zero_point=%s)\n",
             (long long)input_rank, (long long)scale_rank, (long long)axis,
             (long long)block_size, (long long)precision, (long long)saturate,
             hipdnn_ep_datatype_name(input_dtype), (long long)input_dtype,
             hipdnn_ep_datatype_name(scale_dtype), (long long)scale_dtype,
             hipdnn_ep_datatype_name(output_dtype), (long long)output_dtype,
             (long long)output_bits, zero_point ? "yes" : "null");
  return 0;
}

int wrap_dequantize_linear(RuntimeState *state, const void *input,
                           const void *scale, const void *zero_point,
                           void *output, const int64_t *input_shape,
                           int64_t input_rank, const int64_t *scale_shape,
                           int64_t scale_rank, int64_t axis, int64_t block_size,
                           int64_t input_dtype, int64_t scale_dtype,
                           int64_t output_dtype, int64_t input_bits) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_dequantize_linear\n");
    return -1;
  }
  (void)input;
  (void)scale;
  (void)output;
  (void)input_shape;
  (void)scale_shape;

  MOCK_PRINT("[MOCK] wrap_dequantize_linear(input_rank=%lld, scale_rank=%lld, "
             "axis=%lld, block_size=%lld, "
             "input_dtype=%s(%lld), input_bits=%lld, scale_dtype=%s(%lld), "
             "output_dtype=%s(%lld), zero_point=%s)\n",
             (long long)input_rank, (long long)scale_rank, (long long)axis,
             (long long)block_size, hipdnn_ep_datatype_name(input_dtype),
             (long long)input_dtype, (long long)input_bits,
             hipdnn_ep_datatype_name(scale_dtype), (long long)scale_dtype,
             hipdnn_ep_datatype_name(output_dtype), (long long)output_dtype,
             zero_point ? "yes" : "null");
  return 0;
}

int wrap_qmoe(RuntimeState *state, const void *input, const void *router_probs,
              const void *router_weights, const void *fc1_weights,
              const void *fc1_scales, const void *fc1_bias,
              const void *fc2_weights, const void *fc2_scales,
              const void *fc2_bias, const void *fc3_weights,
              const void *fc3_scales, const void *fc3_bias,
              const void *fc1_zero_points, const void *fc2_zero_points,
              const void *fc3_zero_points, void *output, int64_t num_tokens,
              int64_t hidden_size, int64_t inter_size, int64_t num_experts,
              int64_t k, int64_t expert_weight_bits, int64_t block_size,
              int64_t swiglu_fusion, int64_t activation_type,
              float activation_alpha, float activation_beta, float swiglu_limit,
              int64_t normalize_routing_weights, int64_t elem_size,
              const void *correction_bias, int64_t routing_type,
              float routed_scaling_factor, float routing_norm_eps,
              const hipdnn_qmoe_offload_t *offload) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_qmoe\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_qmoe(\n");
  MOCK_PRINT("[MOCK]   num_tokens=%lld, hidden_size=%lld, inter_size=%lld,\n",
             (long long)num_tokens, (long long)hidden_size,
             (long long)inter_size);
  MOCK_PRINT("[MOCK]   num_experts=%lld, k=%lld, bits=%lld,\n",
             (long long)num_experts, (long long)k,
             (long long)expert_weight_bits);
  MOCK_PRINT("[MOCK]   block_size=%lld, swiglu_fusion=%lld, "
             "activation_type=%lld,\n",
             (long long)block_size, (long long)swiglu_fusion,
             (long long)activation_type);
  MOCK_PRINT("[MOCK]   alpha=%f, beta=%f, limit=%f, normalize=%lld, "
             "elem_size=%lld,\n",
             (double)activation_alpha, (double)activation_beta,
             (double)swiglu_limit, (long long)normalize_routing_weights,
             (long long)elem_size);
  MOCK_PRINT("[MOCK]   fc1_bias=%s, fc2_bias=%s, fc3_weights=%s, "
             "fc1_zp=%s, fc2_zp=%s, router_weights=%s)\n",
             fc1_bias ? "yes" : "null", fc2_bias ? "yes" : "null",
             fc3_weights ? "yes" : "null", fc1_zero_points ? "yes" : "null",
             fc2_zero_points ? "yes" : "null", router_weights ? "yes" : "null");
  MOCK_PRINT("[MOCK]   routing_type=%lld, correction_bias=%s, "
             "routed_scaling_factor=%f, routing_norm_eps=%g\n",
             (long long)routing_type, correction_bias ? "yes" : "null",
             (double)routed_scaling_factor, (double)routing_norm_eps);
  if (offload) {
    MOCK_PRINT(
        "[MOCK]   offload node=%lld/%lld, constants=%lld,%lld,%lld,"
        "%lld,%lld,%lld\n",
        (long long)offload->node, (long long)offload->num_nodes,
        (long long)offload->constants[0], (long long)offload->constants[1],
        (long long)offload->constants[2], (long long)offload->constants[3],
        (long long)offload->constants[4], (long long)offload->constants[5]);
  }

  return 0;
}

// com.amd::QMoE (LatentMoE) mock stub. Independent pipeline from wrap_qmoe
// above -- see lib/Runtime/real/qmoe_amd.cpp for the real implementation.
// Just logs and zero-fills the output.
int wrap_qmoe_amd(
    RuntimeState *state, const void *hidden_states,
    const void *fc1_experts_weights, const void *fc1_experts_scales,
    const void *fc2_experts_weights, const void *fc2_experts_scales,
    const void *fc1_latent_weights, const void *fc1_latent_scales,
    const void *fc2_latent_weights, const void *fc2_latent_scales,
    const void *shared_fc1_weights, const void *shared_fc1_scales,
    const void *shared_fc2_weights, const void *shared_fc2_scales,
    const void *router_weight, const void *correction_bias, void *output,
    int64_t num_tokens, int64_t hidden_size, int64_t latent_size,
    int64_t moe_intermediate_size, int64_t shared_intermediate_size,
    int64_t num_experts, int64_t k, int64_t expert_weight_bits,
    int64_t block_size, int64_t normalize_routing_weights,
    int64_t use_correction_bias, float routed_scaling_factor,
    int64_t activation_type, int64_t routing_type, int64_t elem_size) {
  if (!state || !hidden_states || !fc1_experts_weights || !fc1_experts_scales ||
      !fc2_experts_weights || !fc2_experts_scales || !fc1_latent_weights ||
      !fc1_latent_scales || !fc2_latent_weights || !fc2_latent_scales ||
      !shared_fc1_weights || !shared_fc1_scales || !shared_fc2_weights ||
      !shared_fc2_scales || !router_weight || !output) {
    fprintf(stderr, "Invalid state or null tensor in wrap_qmoe_amd\n");
    return -1;
  }
  if (use_correction_bias != 0 && !correction_bias) {
    fprintf(stderr,
            "wrap_qmoe_amd: use_correction_bias=1 but correction_bias is "
            "null\n");
    return -1;
  }
  // Mirror the real implementation's mode rejection so a mock run cannot pass
  // a configuration the GPU path refuses.
  if (activation_type != HIPDNN_EP_QMOE_AMD_ACTIVATION_RELU2 ||
      routing_type != HIPDNN_EP_QMOE_AMD_ROUTING_SIGMOID) {
    fprintf(stderr,
            "wrap_qmoe_amd: unsupported activation_type=%lld / "
            "routing_type=%lld (only relu2 / sigmoid are implemented)\n",
            (long long)activation_type, (long long)routing_type);
    return -1;
  }
  // Same reason: the real path's per-expert strides assume 4-bit packing.
  if (expert_weight_bits != 4) {
    fprintf(stderr,
            "wrap_qmoe_amd: only 4-bit expert weights supported, got "
            "expert_weight_bits=%lld\n",
            (long long)expert_weight_bits);
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_qmoe_amd(\n");
  MOCK_PRINT("[MOCK]   num_tokens=%lld, hidden_size=%lld, latent_size=%lld,\n",
             (long long)num_tokens, (long long)hidden_size,
             (long long)latent_size);
  MOCK_PRINT("[MOCK]   moe_intermediate_size=%lld, "
             "shared_intermediate_size=%lld, num_experts=%lld,\n",
             (long long)moe_intermediate_size,
             (long long)shared_intermediate_size, (long long)num_experts);
  MOCK_PRINT("[MOCK]   k=%lld, expert_weight_bits=%lld, block_size=%lld,\n",
             (long long)k, (long long)expert_weight_bits,
             (long long)block_size);
  MOCK_PRINT("[MOCK]   normalize_routing_weights=%lld, "
             "use_correction_bias=%lld, routed_scaling_factor=%f, "
             "elem_size=%lld)\n",
             (long long)normalize_routing_weights,
             (long long)use_correction_bias, (double)routed_scaling_factor,
             (long long)elem_size);

  hipStream_t stream =
      static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state));
  HIP_CHECK(
      hipMemsetAsync(output, 0, num_tokens * hidden_size * elem_size, stream));
  return 0;
}

int wrap_hipMalloc(void **ptr, int64_t size) {
  HIP_CHECK(hipMalloc(ptr, size));
  return 0;
}

int wrap_hipFree(void *ptr) {
  HIP_CHECK(hipFree(ptr));
  return 0;
}

int wrap_hipMemcpyH2D(void *dst, const void *src, int64_t size, void *stream) {
  HIP_CHECK(hipMemcpyAsync(dst, src, size, hipMemcpyHostToDevice,
                           static_cast<hipStream_t>(stream)));
  return 0;
}

// hip.reciprocal / hip.sqrt lower to wrap_power(..., alpha, beta, gamma).
int wrap_power(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type, double alpha,
               double beta, double gamma) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_power\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_power(num_elements=%lld, data_type=%s(%lld), "
             "alpha=%g, beta=%g, gamma=%g)\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type, alpha, beta, gamma);

  return 0;
}

// ONNX Where: output[i] = condition[i] ? x[i] : y[i] with multidirectional
// broadcasting. Mirrors the validation in real/where.cpp so the same bad
// inputs are rejected in both builds.
int wrap_where(RuntimeState *state, void *condition, void *x, void *y,
               void *output, const int64_t *cond_shape, int64_t cond_rank,
               const int64_t *x_shape, int64_t x_rank, const int64_t *y_shape,
               int64_t y_rank, const int64_t *out_shape, int64_t out_rank,
               int64_t data_type) {
  if (!state || !condition || !x || !y || !output) {
    fprintf(stderr, "wrap_where: null tensor argument\n");
    return -1;
  }
  if ((cond_rank > 0 && !cond_shape) || (x_rank > 0 && !x_shape) ||
      (y_rank > 0 && !y_shape) || (out_rank > 0 && !out_shape)) {
    fprintf(stderr, "wrap_where: null shape argument with non-zero rank\n");
    return -1;
  }

  auto dump_shape = [](const char *name, const int64_t *shape, int64_t rank) {
    char buf[256];
    int n = snprintf(buf, sizeof(buf), "[MOCK]   %s rank=%lld shape=[", name,
                     (long long)rank);
    for (int64_t i = 0; i < rank && n < (int)sizeof(buf); ++i) {
      n += snprintf(buf + n, sizeof(buf) - n, "%s%lld", i ? "," : "",
                    (long long)shape[i]);
    }
    if (n < (int)sizeof(buf))
      snprintf(buf + n, sizeof(buf) - n, "]\n");
    MOCK_PRINT("%s", buf);
  };

  MOCK_PRINT("[MOCK] wrap_where(data_type=%s(%lld))\n",
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  dump_shape("condition", cond_shape, cond_rank);
  dump_shape("x", x_shape, x_rank);
  dump_shape("y", y_shape, y_rank);
  dump_shape("output", out_shape, out_rank);

  return 0;
}

int wrap_bitwise(RuntimeState *state, const void *, const void *, void *,
                 const int64_t *, const int64_t *, const int64_t *,
                 int64_t rank, int32_t element_bytes, int32_t kind) {
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_bitwise(kind=%d, rank=%lld, element_bytes=%d)\n",
             kind, (long long)rank, element_bytes);
  return 0;
}

int wrap_equal(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
               int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
               int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
               int64_t out_h, int64_t out_w, int64_t data_type) {
  (void)a;
  (void)b;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_equal\n");
    return -1;
  }
  MOCK_PRINT(
      "[MOCK] wrap_equal a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld] "
      "out=[%lld,%lld,%lld,%lld] dtype=%s\n",
      (long long)a_n, (long long)a_c, (long long)a_h, (long long)a_w,
      (long long)b_n, (long long)b_c, (long long)b_h, (long long)b_w,
      (long long)out_n, (long long)out_c, (long long)out_h, (long long)out_w,
      hipdnn_ep_datatype_name(data_type));
  return 0;
}

int wrap_or(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
            int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
            int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
            int64_t out_h, int64_t out_w, int64_t data_type) {
  (void)a;
  (void)b;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_or\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_or a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld] "
             "out=[%lld,%lld,%lld,%lld] dtype=%s\n",
             (long long)a_n, (long long)a_c, (long long)a_h, (long long)a_w,
             (long long)b_n, (long long)b_c, (long long)b_h, (long long)b_w,
             (long long)out_n, (long long)out_c, (long long)out_h,
             (long long)out_w, hipdnn_ep_datatype_name(data_type));
  return 0;
}

int wrap_qelementwise(RuntimeState *state, void *lhs, void *rhs, void *output,
                      int64_t kind, const int64_t *lhs_shape, int64_t lhs_rank,
                      const int64_t *rhs_shape, int64_t rhs_rank,
                      const int64_t *out_shape, int64_t out_rank,
                      int64_t data_type, float M_a, int64_t lhs_zp, float M_b,
                      int64_t rhs_zp, int64_t output_zp) {
  (void)lhs;
  (void)rhs;
  (void)output;
  (void)kind;
  (void)lhs_shape;
  (void)lhs_rank;
  (void)rhs_shape;
  (void)rhs_rank;
  (void)out_shape;
  (void)out_rank;
  (void)data_type;
  (void)M_a;
  (void)lhs_zp;
  (void)M_b;
  (void)rhs_zp;
  (void)output_zp;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qelementwise,kind=%lld", (long long)kind);
  return 0;
}

int wrap_reduce_product(RuntimeState *state, void *lhs, void *rhs, void *output,
                        const int64_t *lhs_shape, int64_t lhs_rank,
                        const int64_t *rhs_shape, int64_t rhs_rank,
                        int64_t first_axis, int64_t num_axes, int64_t mean,
                        int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_reduce_product\n");
    return -1;
  }
  (void)lhs;
  (void)rhs;
  (void)output;
  (void)lhs_shape;
  (void)rhs_shape;
  MOCK_PRINT("[MOCK] wrap_reduce_product(lhs_rank=%lld, rhs_rank=%lld, "
             "first_axis=%lld, num_axes=%lld, mean=%lld, data_type=%s)\n",
             (long long)lhs_rank, (long long)rhs_rank, (long long)first_axis,
             (long long)num_axes, (long long)mean,
             hipdnn_ep_datatype_name(data_type));
  return 0;
}

int wrap_sinkhorn_norm(RuntimeState *state, void *input, void *output,
                       int64_t batch, int64_t sequence, int64_t epsilon_bits,
                       int64_t iterations) {
  (void)input;
  (void)output;
  (void)epsilon_bits;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_sinkhorn_norm(batch=%lld, sequence=%lld, "
             "iterations=%lld)\n",
             (long long)batch, (long long)sequence, (long long)iterations);
  return 0;
}

int wrap_qmatmul(RuntimeState *state, const void *A, const void *B, void *Y,
                 const void *B_scales, const void *B_zero_points, int64_t M,
                 int64_t N, int64_t K, int64_t batch_count,
                 int64_t b_batch_stride, int64_t trans_a, int64_t trans_b,
                 int64_t a_data_type, int64_t b_data_type, int64_t y_data_type,
                 int64_t b_bits, float M_scale, float AY_ratio,
                 int64_t A_zero_point, int64_t B_zero_point,
                 int64_t Y_zero_point) {
  (void)A;
  (void)B;
  (void)Y;
  (void)B_zero_points;
  (void)b_batch_stride;
  (void)a_data_type;
  (void)b_data_type;
  (void)y_data_type;
  (void)AY_ratio;
  (void)A_zero_point;
  (void)B_zero_point;
  (void)Y_zero_point;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qmatmul(M=%lld, N=%lld, K=%lld, batch=%lld, "
             "trans=(%lld,%lld), b_bits=%lld, per_column=%d, M_scale=%g)",
             (long long)M, (long long)N, (long long)K, (long long)batch_count,
             (long long)trans_a, (long long)trans_b, (long long)b_bits,
             B_scales != nullptr, (double)M_scale);
  return 0;
}

int wrap_qgemm(RuntimeState *state, const void *A, const void *B, const void *C,
               const void *B_scales, const void *B_zero_points, void *Y,
               int64_t M, int64_t N, int64_t K, int64_t trans_a,
               int64_t trans_b, int64_t a_data_type, int64_t b_data_type,
               int64_t c_data_type, int64_t y_data_type, int64_t b_bits,
               int64_t c_dim0, int64_t c_dim1, float M_ab, float M_c,
               int64_t A_zero_point, int64_t B_zero_point, int64_t C_zero_point,
               int64_t Y_zero_point) {
  (void)A;
  (void)B;
  (void)B_zero_points;
  (void)Y;
  (void)c_data_type;
  (void)c_dim0;
  (void)c_dim1;
  (void)M_c;
  (void)A_zero_point;
  (void)B_zero_point;
  (void)C_zero_point;
  (void)Y_zero_point;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qgemm(M=%lld, N=%lld, K=%lld, trans=(%lld,%lld), "
             "%s/%s->%s, b_bits=%lld, per_channel=%s, bias=%s, M_ab=%g)",
             (long long)M, (long long)N, (long long)K, (long long)trans_a,
             (long long)trans_b, hipdnn_ep_datatype_name(a_data_type),
             hipdnn_ep_datatype_name(b_data_type),
             hipdnn_ep_datatype_name(y_data_type), (long long)b_bits,
             B_scales ? "yes" : "no", C ? "yes" : "null", (double)M_ab);
  return 0;
}

int wrap_qconv(RuntimeState *state, const void *input, const void *weights,
               const void *weight_scales, const void *weight_zero_points,
               const void *bias, void *output, int64_t batch,
               int64_t in_channels, int64_t out_channels, int64_t spatial_size,
               int64_t activation_dtype, int64_t weight_dtype,
               int64_t weight_bits, int64_t bias_dtype, float input_scale,
               int64_t input_zp, float output_scale, int64_t output_zp) {
  (void)input;
  (void)weights;
  (void)weight_scales;
  (void)weight_zero_points;
  (void)bias;
  (void)output;
  (void)bias_dtype;
  (void)input_scale;
  (void)input_zp;
  (void)output_scale;
  (void)output_zp;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qconv N=%lld K=%lld M=%lld P=%lld act=%s w=%s "
             "w_bits=%lld\n",
             (long long)batch, (long long)in_channels, (long long)out_channels,
             (long long)spatial_size, hipdnn_ep_datatype_name(activation_dtype),
             hipdnn_ep_datatype_name(weight_dtype), (long long)weight_bits);
  return 0;
}

int wrap_qlinear_conv(
    RuntimeState *state, const void *input, const void *input_scale,
    const void *input_zero_point, const void *weights, const void *weight_scale,
    const void *weight_zero_point, const void *output_scale,
    const void *output_zero_point, const void *bias, void *output,
    int64_t batch, int64_t in_channels, int64_t out_channels, int64_t height_in,
    int64_t width_in, int64_t height_out, int64_t width_out, int64_t kernel_h,
    int64_t kernel_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t dilation_h, int64_t dilation_w, int64_t group,
    int64_t input_dtype, int64_t weight_dtype, int64_t output_dtype,
    int64_t bias_dtype, int64_t input_scale_count, int64_t weight_scale_count,
    int64_t output_scale_count, int64_t input_zp_count, int64_t weight_zp_count,
    int64_t output_zp_count) {
  (void)input;
  (void)input_scale;
  (void)input_zero_point;
  (void)weights;
  (void)weight_scale;
  (void)weight_zero_point;
  (void)output_scale;
  (void)output_zero_point;
  (void)bias;
  (void)output;
  (void)bias_dtype;
  (void)input_scale_count;
  (void)weight_scale_count;
  (void)output_scale_count;
  (void)input_zp_count;
  (void)weight_zp_count;
  (void)output_zp_count;
  (void)pad_h;
  (void)pad_w;
  (void)dilation_h;
  (void)dilation_w;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qlinear_conv N=%lld Cin=%lld Cout=%lld "
             "Hout=%lld Wout=%lld k=%lld g=%lld %s\n",
             (long long)batch, (long long)in_channels, (long long)out_channels,
             (long long)height_out, (long long)width_out, (long long)kernel_h,
             (long long)group, hipdnn_ep_datatype_name(input_dtype));
  (void)width_in;
  (void)height_in;
  (void)kernel_w;
  (void)stride_h;
  (void)stride_w;
  (void)weight_dtype;
  (void)output_dtype;
  return 0;
}

int wrap_qlinear_matmul(RuntimeState *state, const void *a, const void *a_scale,
                        const void *a_zero_point, const void *b,
                        const void *b_scale, const void *b_zero_point,
                        const void *y_scale, const void *y_zero_point, void *y,
                        int64_t m, int64_t k, int64_t n, int64_t a_dtype,
                        int64_t b_dtype, int64_t y_dtype, int64_t a_scale_count,
                        int64_t b_scale_count, int64_t y_scale_count,
                        int64_t a_zp_count, int64_t b_zp_count,
                        int64_t y_zp_count) {
  (void)a;
  (void)a_scale;
  (void)a_zero_point;
  (void)b;
  (void)b_scale;
  (void)b_zero_point;
  (void)y_scale;
  (void)y_zero_point;
  (void)y;
  (void)b_dtype;
  (void)y_dtype;
  (void)a_scale_count;
  (void)b_scale_count;
  (void)y_scale_count;
  (void)a_zp_count;
  (void)b_zp_count;
  (void)y_zp_count;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qlinear_matmul M=%lld K=%lld N=%lld %s\n",
             (long long)m, (long long)k, (long long)n,
             hipdnn_ep_datatype_name(a_dtype));
  return 0;
}

int wrap_qlpnormalization(RuntimeState *state, const void *input, void *output,
                          int64_t num_elements, int64_t norm_num_elements,
                          int64_t data_type, float input_scale,
                          int64_t input_zp, float output_scale,
                          int64_t output_zp, int64_t axis, int64_t p) {
  (void)input;
  (void)output;
  (void)input_scale;
  (void)input_zp;
  (void)output_scale;
  (void)output_zp;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qlpnormalization numel=%lld N=%lld dtype=%s "
             "axis=%lld p=%lld\n",
             (long long)num_elements, (long long)norm_num_elements,
             hipdnn_ep_datatype_name(data_type), (long long)axis, (long long)p);
  return 0;
}

int wrap_reduce_qdq(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes,
                    int64_t inner_size, int64_t reduce_mode, float input_scale,
                    int64_t input_zp, float output_scale, int64_t output_zp) {
  (void)data;
  (void)axes;
  (void)output;
  (void)axes_num_elements;
  (void)keepdims;
  (void)noop_with_empty_axes;
  (void)inner_size;
  (void)input_scale;
  (void)input_zp;
  (void)output_scale;
  (void)output_zp;
  if (!state)
    return -1;
  MOCK_PRINT(
      "[MOCK] wrap_reduce_qdq(data_num_elements=%lld, "
      "output_num_elements=%lld, data_type=%s(%lld), reduce_mode=%lld)\n",
      (long long)data_num_elements, (long long)output_num_elements,
      hipdnn_ep_datatype_name(data_type), (long long)data_type,
      (long long)reduce_mode);
  return 0;
}

int wrap_qsigmoid(RuntimeState *state, const void *input, void *output,
                  int64_t num_elements, int64_t data_type, float input_scale,
                  int64_t input_zp, float output_scale, int64_t output_zp) {
  (void)input;
  (void)output;
  (void)input_scale;
  (void)input_zp;
  (void)output_scale;
  (void)output_zp;
  if (!state)
    return -1;
  MOCK_PRINT("[MOCK] wrap_qsigmoid(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_and(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
             int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
             int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
             int64_t out_h, int64_t out_w, int64_t data_type) {
  (void)a;
  (void)b;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_and\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_and a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld] "
             "out=[%lld,%lld,%lld,%lld] dtype=%s\n",
             (long long)a_n, (long long)a_c, (long long)a_h, (long long)a_w,
             (long long)b_n, (long long)b_c, (long long)b_h, (long long)b_w,
             (long long)out_n, (long long)out_c, (long long)out_h,
             (long long)out_w, hipdnn_ep_datatype_name(data_type));
  return 0;
}

int wrap_div(RuntimeState *state, void *lhs, void *rhs, void *output,
             int64_t lhs_n, int64_t lhs_c, int64_t lhs_h, int64_t lhs_w,
             int64_t rhs_n, int64_t rhs_c, int64_t rhs_h, int64_t rhs_w,
             int64_t out_n, int64_t out_c, int64_t out_h, int64_t out_w,
             int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_div\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_div lhs=[%lld,%lld,%lld,%lld] "
             "rhs=[%lld,%lld,%lld,%lld] out=[%lld,%lld,%lld,%lld] dtype=%s\n",
             (long long)lhs_n, (long long)lhs_c, (long long)lhs_h,
             (long long)lhs_w, (long long)rhs_n, (long long)rhs_c,
             (long long)rhs_h, (long long)rhs_w, (long long)out_n,
             (long long)out_c, (long long)out_h, (long long)out_w,
             hipdnn_ep_datatype_name(data_type));
  return 0;
}

int wrap_abs(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_abs\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_abs(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_neg(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_neg\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_neg(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_not(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_not\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_not(num_elements=%lld, data_type=%lld)\n",
             (long long)num_elements, (long long)data_type);
  return 0;
}

int wrap_isnan(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_isnan\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_isnan(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  (void)input;
  (void)output;
  return 0;
}

// Mock memory is plain host memory, so we can compute the true non-zero count
// directly from `input`. This makes the host-readback path (hip.readback_dim
// -> hipdnn_ep_readback_i32) return a meaningful dynamic dim under mock builds.
template <typename T>
static int32_t mock_count_nonzero(const void *data, int64_t n) {
  const T *p = static_cast<const T *>(data);
  int32_t count = 0;
  for (int64_t i = 0; i < n; ++i)
    if (p[i] != static_cast<T>(0))
      ++count;
  return count;
}

int wrap_nonzero(RuntimeState *state, void *input, void *output,
                 int32_t *count_ptr, int64_t input_num_elements,
                 int64_t input_rank, const int64_t *input_dims,
                 int64_t output_capacity, int64_t input_data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_nonzero\n");
    return -1;
  }
  (void)output;
  (void)input_dims;

  int32_t count = 0;
  if (input && count_ptr) {
    switch (input_data_type) {
    case HIPDNN_EP_DATATYPE_FLOAT:
      count = mock_count_nonzero<float>(input, input_num_elements);
      break;
    case HIPDNN_EP_DATATYPE_INT32:
      count = mock_count_nonzero<int32_t>(input, input_num_elements);
      break;
    case HIPDNN_EP_DATATYPE_INT64:
      count = mock_count_nonzero<int64_t>(input, input_num_elements);
      break;
    case HIPDNN_EP_DATATYPE_INT8:
    case HIPDNN_EP_DATATYPE_UINT8:
      count = mock_count_nonzero<int8_t>(input, input_num_elements);
      break;
    default:
      // f16 and any other types: leave count at 0 (mock has no fp16 type).
      break;
    }
  }
  if (count_ptr)
    *count_ptr = count;

  MOCK_PRINT("[MOCK] wrap_nonzero(input_num_elements=%lld, input_rank=%lld, "
             "output_capacity=%lld, input_data_type=%s(%lld)) -> count=%d\n",
             (long long)input_num_elements, (long long)input_rank,
             (long long)output_capacity,
             hipdnn_ep_datatype_name(input_data_type),
             (long long)input_data_type, count);
  return 0;
}

int wrap_non_max_suppression(
    RuntimeState *state, const float *boxes, const float *scores,
    const int64_t *max_output_boxes_per_class, const float *iou_threshold,
    const float *score_threshold, int64_t *selected, int32_t *count_ptr,
    int64_t num_batches, int64_t num_classes, int64_t num_boxes,
    int64_t capacity, int64_t center_point_box, int64_t has_score_threshold) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_non_max_suppression\n");
    return -1;
  }
  (void)boxes;
  (void)scores;
  (void)max_output_boxes_per_class;
  (void)iou_threshold;
  (void)score_threshold;
  (void)selected;
  // The mock selects nothing; downstream shapes see N = 0.
  if (count_ptr)
    *count_ptr = 0;
  MOCK_PRINT("[MOCK] wrap_non_max_suppression(B=%lld, C=%lld, S=%lld, "
             "capacity=%lld, center_point_box=%lld, "
             "has_score_threshold=%lld)\n",
             (long long)num_batches, (long long)num_classes,
             (long long)num_boxes, (long long)capacity,
             (long long)center_point_box, (long long)has_score_threshold);
  return 0;
}

int32_t hipdnn_ep_readback_i32(RuntimeState *state, const void *device_scalar) {
  (void)state;
  // Mock "device" memory is host memory: read the scalar directly.
  if (!device_scalar)
    return 0;
  return *static_cast<const int32_t *>(device_scalar);
}

void hipdnn_ep_readback_scalar(RuntimeState *state, void *host_dst,
                               const void *device_scalar, int64_t num_bytes) {
  (void)state;
  // Mock "device" memory is host memory: copy the scalar directly.
  if (!host_dst || !device_scalar || num_bytes <= 0)
    return;
  memcpy(host_dst, device_scalar, static_cast<size_t>(num_bytes));
}

int wrap_cos(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_cos\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_cos(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_erf(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_erf\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_erf(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  (void)input;
  (void)output;
  return 0;
}

int wrap_sin(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_sin\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_sin(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_ceil(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_ceil\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_ceil(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_round(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_round\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_round(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_atan(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_atan\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_atan(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_floor(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_floor\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_floor(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_exp(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_exp\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_exp(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_sigmoid(RuntimeState *state, void *input, void *output,
                 int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_sigmoid\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_sigmoid(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_tanh(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_tanh\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_tanh(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_log(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_log\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_log(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_cumsum(RuntimeState *state, void *x, void *axis, void *y,
                const int64_t *data_shape, int64_t data_rank,
                int64_t num_elements, int64_t data_type, int64_t axis_dtype,
                int64_t exclusive, int64_t reverse) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_cumsum\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_cumsum(data_rank=%lld, num_elements=%lld, "
             "data_type=%s(%lld), axis_dtype=%s(%lld), exclusive=%lld, "
             "reverse=%lld)\n",
             (long long)data_rank, (long long)num_elements,
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             hipdnn_ep_datatype_name(axis_dtype), (long long)axis_dtype,
             (long long)exclusive, (long long)reverse);
  return 0;
}

int wrap_pad(RuntimeState *state, void *data, void *pads, void *constant_value,
             void *axes, void *output, const int64_t *data_shape,
             int64_t data_rank, const int64_t *output_shape,
             int64_t output_rank, int64_t pads_num_elements,
             int64_t axes_num_elements, int64_t data_type, int64_t mode_id) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_pad\n");
    return -1;
  }
  static const char *kPadModes[] = {"constant", "reflect", "edge", "wrap"};
  const char *mode_name =
      (mode_id >= 0 && mode_id < 4) ? kPadModes[mode_id] : "unknown";
  MOCK_PRINT("[MOCK] wrap_pad(data_rank=%lld, output_rank=%lld, "
             "pads_num=%lld, axes_num=%lld, data_type=%s(%lld), mode=%s(%lld), "
             "cval=%s)\n",
             (long long)data_rank, (long long)output_rank,
             (long long)pads_num_elements, (long long)axes_num_elements,
             hipdnn_ep_datatype_name(data_type), (long long)data_type,
             mode_name, (long long)mode_id, constant_value ? "yes" : "null");
  return 0;
}

int wrap_pad_static(RuntimeState *state, void *data, void *output,
                    const int64_t *data_shape, const int64_t *output_shape,
                    const int64_t *lower_pads, int64_t rank, int64_t data_type,
                    int64_t mode_id, const void *constant_value) {
  (void)constant_value;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_pad_static\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_pad_static(rank=%lld, data_type=%s(%lld), "
             "mode=%lld)\n",
             (long long)rank, hipdnn_ep_datatype_name(data_type),
             (long long)data_type, (long long)mode_id);
  return 0;
}

int wrap_tile(RuntimeState *state, void *input, void *repeats, void *output,
              const int64_t *input_shape, int64_t input_rank,
              const int64_t *output_shape, int64_t output_rank,
              int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_tile\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_tile(input_rank=%lld, output_rank=%lld, "
             "data_type=%s(%lld))\n",
             (long long)input_rank, (long long)output_rank,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  return 0;
}

int wrap_expand(RuntimeState *state, void *input, void *shape, void *output,
                const int64_t *input_shape, int64_t input_rank,
                const int64_t *output_shape, int64_t output_rank,
                int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_expand\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_expand(input_rank=%lld, output_rank=%lld, "
             "data_type=%s(%lld))\n",
             (long long)input_rank, (long long)output_rank,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  return 0;
}

int wrap_reduce_prod(RuntimeState *state, void *data, void *axes, void *output,
                     int64_t data_num_elements, int64_t output_num_elements,
                     int64_t axes_num_elements, int64_t data_type,
                     int64_t keepdims, int64_t noop_with_empty_axes) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_reduce_prod\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_reduce_prod(data_num_elements=%lld, "
             "output_num_elements=%lld, axes_num_elements=%lld, "
             "data_type=%s(%lld), keepdims=%lld, noop_with_empty_axes=%lld)\n",
             (long long)data_num_elements, (long long)output_num_elements,
             (long long)axes_num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type, (long long)keepdims,
             (long long)noop_with_empty_axes);
  return 0;
}

int wrap_less(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
              int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
              int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
              int64_t out_h, int64_t out_w, int64_t data_type) {
  (void)a;
  (void)b;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_less\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_less a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld] "
             "out=[%lld,%lld,%lld,%lld] dtype=%s\n",
             (long long)a_n, (long long)a_c, (long long)a_h, (long long)a_w,
             (long long)b_n, (long long)b_c, (long long)b_h, (long long)b_w,
             (long long)out_n, (long long)out_c, (long long)out_h,
             (long long)out_w, hipdnn_ep_datatype_name(data_type));
  return 0;
}

int wrap_gather_nd(RuntimeState *state, void *data, void *indices, void *output,
                   const int64_t *data_shape, int64_t data_rank,
                   const int64_t *indices_shape, int64_t indices_rank,
                   const int64_t *output_shape, int64_t output_rank,
                   int64_t batch_dims, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_gather_nd\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_gather_nd(data_rank=%lld, indices_rank=%lld, "
             "output_rank=%lld, batch_dims=%lld, data_type=%s(%lld))\n",
             (long long)data_rank, (long long)indices_rank,
             (long long)output_rank, (long long)batch_dims,
             hipdnn_ep_datatype_name(data_type), (long long)data_type);
  return 0;
}

int wrap_slice_typed(RuntimeState *state, void *data, void *starts, void *ends,
                     void *axes, void *steps, void *output,
                     const int64_t *data_shape, int64_t data_rank,
                     const int64_t *output_shape, int64_t output_rank,
                     int64_t starts_num_elements, int64_t axes_num_elements,
                     int64_t steps_num_elements, int64_t data_type,
                     int64_t index_type) {
  (void)index_type;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_slice\n");
    return -1;
  }
  (void)data;
  (void)starts;
  (void)ends;
  (void)output;
  (void)data_shape;
  (void)output_shape;
  MOCK_PRINT("[MOCK] wrap_slice(data_rank=%lld, output_rank=%lld, "
             "starts_n=%lld, axes_n=%lld (%s), steps_n=%lld (%s), "
             "data_type=%s(%lld))\n",
             (long long)data_rank, (long long)output_rank,
             (long long)starts_num_elements, (long long)axes_num_elements,
             axes ? "yes" : "null", (long long)steps_num_elements,
             steps ? "yes" : "null", hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_slice_static(RuntimeState *state, void *data, void *output,
                      const int64_t *data_shape, const int64_t *output_shape,
                      const int64_t *starts, const int64_t *steps, int64_t rank,
                      int64_t data_type) {
  (void)data;
  (void)output;
  (void)data_shape;
  (void)output_shape;
  (void)starts;
  (void)steps;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_slice_static\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_slice_static(rank=%lld, data_type=%s(%lld))\n",
             (long long)rank, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_slice(RuntimeState *state, void *data, void *starts, void *ends,
               void *axes, void *steps, void *output, const int64_t *data_shape,
               int64_t data_rank, const int64_t *output_shape,
               int64_t output_rank, int64_t starts_num_elements,
               int64_t axes_num_elements, int64_t steps_num_elements,
               int64_t data_type) {
  return wrap_slice_typed(
      state, data, starts, ends, axes, steps, output, data_shape, data_rank,
      output_shape, output_rank, starts_num_elements, axes_num_elements,
      steps_num_elements, data_type, HIPDNN_EP_DATATYPE_INT64);
}

int wrap_scatter_nd(RuntimeState *state, void *data, void *indices,
                    void *updates, void *output, const int32_t *count_ptr,
                    const int64_t *data_shape, int64_t data_rank,
                    const int64_t *indices_shape, int64_t indices_rank,
                    const int64_t *updates_shape, int64_t updates_rank,
                    const int64_t *output_shape, int64_t output_rank,
                    int64_t reduction_id, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_scatter_nd\n");
    return -1;
  }
  (void)data;
  (void)indices;
  (void)updates;
  (void)output;
  (void)count_ptr;
  (void)data_shape;
  (void)indices_shape;
  (void)updates_shape;
  (void)output_shape;
  MOCK_PRINT("[MOCK] wrap_scatter_nd(data_rank=%lld, indices_rank=%lld, "
             "updates_rank=%lld, output_rank=%lld, reduction_id=%lld, "
             "data_type=%s(%lld), has_count=%d)\n",
             (long long)data_rank, (long long)indices_rank,
             (long long)updates_rank, (long long)output_rank,
             (long long)reduction_id, hipdnn_ep_datatype_name(data_type),
             (long long)data_type, count_ptr != nullptr);
  return 0;
}

int wrap_tensor_scatter(RuntimeState *state, void *data, void *updates,
                        void *offsets, void *output, int64_t elem_bytes,
                        int64_t batch, int64_t outer, int64_t axis_size,
                        int64_t update_len, int64_t inner, int64_t circular,
                        int64_t shape_mismatch) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_tensor_scatter\n");
    return -1;
  }
  (void)updates;
  MOCK_PRINT("[MOCK] wrap_tensor_scatter(elem_bytes=%lld, batch=%lld, "
             "outer=%lld, axis_size=%lld, update_len=%lld, inner=%lld, "
             "circular=%lld, shape_mismatch=%lld, in_place=%d, "
             "has_offsets=%d)\n",
             (long long)elem_bytes, (long long)batch, (long long)outer,
             (long long)axis_size, (long long)update_len, (long long)inner,
             (long long)circular, (long long)shape_mismatch, data == output,
             offsets != nullptr);
  return 0;
}

int wrap_sign(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_sign\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_sign(num_elements=%lld, data_type=%s(%lld))\n",
             (long long)num_elements, hipdnn_ep_datatype_name(data_type),
             (long long)data_type);
  return 0;
}

int wrap_mod(RuntimeState *state, void *lhs, void *rhs, void *output,
             int64_t a_n, int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n,
             int64_t b_c, int64_t b_h, int64_t b_w, int64_t out_n,
             int64_t out_c, int64_t out_h, int64_t out_w, int64_t data_type,
             int64_t fmod) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_mod\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_mod a=[%lld,%lld,%lld,%lld] b=[%lld,%lld,%lld,%lld] "
             "out=[%lld,%lld,%lld,%lld] dtype=%s fmod=%lld\n",
             (long long)a_n, (long long)a_c, (long long)a_h, (long long)a_w,
             (long long)b_n, (long long)b_c, (long long)b_h, (long long)b_w,
             (long long)out_n, (long long)out_c, (long long)out_h,
             (long long)out_w, hipdnn_ep_datatype_name(data_type),
             (long long)fmod);
  return 0;
}

int wrap_layer_normalization(RuntimeState *state, void *input, void *scale,
                             void *bias, void *output, void *mean,
                             void *inv_std, int64_t input_num_elements,
                             int64_t scale_num_elements,
                             int64_t element_size_bytes, int64_t axis,
                             float epsilon, int64_t stash_type) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_layer_normalization\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_layer_normalization(input_num_elements=%lld, "
             "scale_num_elements=%lld, element_size_bytes=%lld, "
             "axis=%lld, epsilon=%f, stash_type=%lld, "
             "bias=%s, mean=%s, inv_std=%s)\n",
             (long long)input_num_elements, (long long)scale_num_elements,
             (long long)element_size_bytes, (long long)axis, epsilon,
             (long long)stash_type, bias ? "yes" : "null",
             mean ? "yes" : "null", inv_std ? "yes" : "null");

  return 0;
}

int wrap_layer_normalization_qdq(
    RuntimeState *state, void *input, void *scale, void *bias, void *output,
    void *mean, void *inv_std, int64_t input_num_elements,
    int64_t scale_num_elements, int64_t element_size_bytes, int64_t axis,
    float epsilon, int64_t stash_type, int64_t data_type, float input_scale,
    int64_t input_zp, float output_scale, int64_t output_zp) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_layer_normalization_qdq\n");
    return -1;
  }
  (void)input;
  (void)scale;
  (void)output;
  (void)mean;
  (void)inv_std;
  (void)element_size_bytes;
  (void)stash_type;
  MOCK_PRINT("[MOCK] wrap_layer_normalization_qdq(input_num_elements=%lld, "
             "scale_num_elements=%lld, axis=%lld, epsilon=%f, dtype=%s, "
             "bias=%s, in=(%g, %lld), out=(%g, %lld))\n",
             (long long)input_num_elements, (long long)scale_num_elements,
             (long long)axis, epsilon, hipdnn_ep_datatype_name(data_type),
             bias ? "yes" : "null", (double)input_scale, (long long)input_zp,
             (double)output_scale, (long long)output_zp);
  return 0;
}

int wrap_skip_layer_norm(RuntimeState *state, void *input, void *skip,
                         void *gamma, void *beta, void *bias, void *output,
                         void *input_skip_bias_sum, int64_t input_num_elements,
                         int64_t skip_num_elements, int64_t gamma_num_elements,
                         int64_t element_size_bytes, float epsilon,
                         int32_t round_sum) {
  (void)input;
  (void)skip;
  (void)round_sum;
  (void)gamma;
  (void)output;
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_skip_layer_norm\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_skip_layer_norm(input_num_elements=%lld, "
             "skip_num_elements=%lld, gamma_num_elements=%lld, "
             "element_size_bytes=%lld, epsilon=%f, beta=%s, bias=%s, sum=%s)\n",
             (long long)input_num_elements, (long long)skip_num_elements,
             (long long)gamma_num_elements, (long long)element_size_bytes,
             epsilon, beta ? "yes" : "null", bias ? "yes" : "null",
             input_skip_bias_sum ? "yes" : "null");

  return 0;
}

int wrap_skip_layer_norm_qdq(
    RuntimeState *state, void *input, void *skip, void *gamma, void *beta,
    void *bias, void *output, void *input_skip_bias_sum,
    int64_t input_num_elements, int64_t skip_num_elements,
    int64_t gamma_num_elements, int64_t element_size_bytes, float epsilon,
    int32_t round_sum, int64_t data_type, float input_scale, int64_t input_zp,
    float output_scale, int64_t output_zp, float skip_scale, int64_t skip_zp) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_skip_layer_norm_qdq\n");
    return -1;
  }
  (void)input;
  (void)skip;
  (void)gamma;
  (void)output;
  (void)input_skip_bias_sum;
  (void)element_size_bytes;
  (void)round_sum;
  MOCK_PRINT("[MOCK] wrap_skip_layer_norm_qdq(input_num_elements=%lld, "
             "skip_num_elements=%lld, gamma_num_elements=%lld, epsilon=%f, "
             "dtype=%s, beta=%s, bias=%s, in=(%g, %lld), out=(%g, %lld), "
             "skip=(%g, %lld))\n",
             (long long)input_num_elements, (long long)skip_num_elements,
             (long long)gamma_num_elements, epsilon,
             hipdnn_ep_datatype_name(data_type), beta ? "yes" : "null",
             bias ? "yes" : "null", (double)input_scale, (long long)input_zp,
             (double)output_scale, (long long)output_zp, (double)skip_scale,
             (long long)skip_zp);
  return 0;
}

int wrap_instance_normalization(RuntimeState *state, void *input, void *scale,
                                void *bias, void *output, int64_t n, int64_t c,
                                int64_t spatial, int64_t data_type,
                                float epsilon) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_instance_normalization\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_instance_normalization(n=%lld, c=%lld, spatial=%lld, "
             "data_type=%lld, epsilon=%f)\n",
             (long long)n, (long long)c, (long long)spatial,
             (long long)data_type, epsilon);
  (void)input;
  (void)scale;
  (void)bias;
  (void)output;
  return 0;
}

int wrap_instance_normalization_qdq(RuntimeState *state, void *input,
                                    void *scale, void *bias, void *output,
                                    int64_t n, int64_t c, int64_t spatial,
                                    int64_t data_type, float epsilon,
                                    float input_scale, int64_t input_zp,
                                    float output_scale, int64_t output_zp) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_instance_normalization_qdq\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_instance_normalization_qdq(n=%lld, c=%lld, "
             "spatial=%lld, data_type=%s, epsilon=%f, in=(%g, %lld), "
             "out=(%g, %lld))\n",
             (long long)n, (long long)c, (long long)spatial,
             hipdnn_ep_datatype_name(data_type), epsilon, (double)input_scale,
             (long long)input_zp, (double)output_scale, (long long)output_zp);
  (void)input;
  (void)scale;
  (void)bias;
  (void)output;
  return 0;
}

int wrap_batch_normalization(RuntimeState *state, void *input, void *scale,
                             void *bias, void *mean, void *variance,
                             void *output, int64_t n, int64_t c,
                             int64_t spatial, int64_t data_type,
                             float epsilon) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_batch_normalization\n");
    return -1;
  }

  MOCK_PRINT("[MOCK] wrap_batch_normalization(n=%lld, c=%lld, spatial=%lld, "
             "data_type=%lld, epsilon=%f)\n",
             (long long)n, (long long)c, (long long)spatial,
             (long long)data_type, epsilon);
  (void)input;
  (void)scale;
  (void)bias;
  (void)mean;
  (void)variance;
  (void)output;
  return 0;
}

int wrap_batch_normalization_qdq(RuntimeState *state, void *input, void *scale,
                                 void *bias, void *mean, void *variance,
                                 void *output, int64_t n, int64_t c,
                                 int64_t spatial, int64_t data_type,
                                 float epsilon, float input_scale,
                                 int64_t input_zp, float output_scale,
                                 int64_t output_zp) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_batch_normalization_qdq\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_batch_normalization_qdq(n=%lld, c=%lld, "
             "spatial=%lld, data_type=%s, epsilon=%f, in=(%g, %lld), "
             "out=(%g, %lld))\n",
             (long long)n, (long long)c, (long long)spatial,
             hipdnn_ep_datatype_name(data_type), epsilon, (double)input_scale,
             (long long)input_zp, (double)output_scale, (long long)output_zp);
  (void)input;
  (void)scale;
  (void)bias;
  (void)mean;
  (void)variance;
  (void)output;
  return 0;
}

int wrap_group_norm(RuntimeState *state, void *input, void *scale, void *bias,
                    void *residual, void *output, int64_t n, int64_t c,
                    int64_t spatial, int64_t groups, int64_t channels_last,
                    int64_t activation, int64_t data_type, float alpha,
                    float epsilon) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_group_norm\n");
    return -1;
  }

  MOCK_PRINT(
      "[MOCK] wrap_group_norm(n=%lld, c=%lld, spatial=%lld, groups=%lld, "
      "channels_last=%lld, activation=%lld, residual=%d, data_type=%lld, "
      "alpha=%f, epsilon=%f)\n",
      (long long)n, (long long)c, (long long)spatial, (long long)groups,
      (long long)channels_last, (long long)activation, residual ? 1 : 0,
      (long long)data_type, alpha, epsilon);
  (void)input;
  (void)scale;
  (void)bias;
  (void)output;
  return 0;
}

int wrap_group_norm_qdq(RuntimeState *state, void *input, void *scale,
                        void *bias, void *output, int64_t n, int64_t c,
                        int64_t spatial, int64_t groups, int64_t channels_last,
                        int64_t activation, int64_t data_type, float epsilon,
                        float input_scale, int64_t input_zp, float output_scale,
                        int64_t output_zp) {
  if (!state) {
    fprintf(stderr, "Invalid state in wrap_group_norm_qdq\n");
    return -1;
  }
  MOCK_PRINT("[MOCK] wrap_group_norm_qdq(n=%lld, c=%lld, spatial=%lld, "
             "groups=%lld, channels_last=%lld, activation=%lld, data_type=%s, "
             "epsilon=%f, in=(%g, %lld), out=(%g, %lld))\n",
             (long long)n, (long long)c, (long long)spatial, (long long)groups,
             (long long)channels_last, (long long)activation,
             hipdnn_ep_datatype_name(data_type), epsilon, (double)input_scale,
             (long long)input_zp, (double)output_scale, (long long)output_zp);
  (void)input;
  (void)scale;
  (void)bias;
  (void)output;
  return 0;
}

int wrap_hipMemcpyD2H(void *dst, const void *src, int64_t size, void *stream) {
  HIP_CHECK(hipMemcpyAsync(dst, src, size, hipMemcpyDeviceToHost,
                           static_cast<hipStream_t>(stream)));
  return 0;
}

int wrap_hipStreamSynchronize(void *stream) {
  HIP_CHECK(hipStreamSynchronize(static_cast<hipStream_t>(stream)));
  return 0;
}

int wrap_swiglu_promoted(RuntimeState *state, void *gate, void *up,
                         void *output, int64_t num_elements, int64_t data_type,
                         int32_t round_before_cast) {
  if (!state || !gate || !up || !output || data_type != 1)
    return -1;
  MOCK_PRINT("[MOCK] wrap_swiglu_promoted(num_elements=%lld, "
             "round_before_cast=%d)\n",
             (long long)num_elements, (int)round_before_cast);
  return 0;
}

int wrap_swiglu_clamped(RuntimeState *state, void *gate, void *up, void *output,
                        int64_t num_elements, int64_t data_type, float alpha,
                        float beta, float limit) {
  if (!state || !gate || !up || !output)
    return -1;
  MOCK_PRINT("[MOCK] wrap_swiglu_clamped(num_elements=%lld, data_type=%lld, "
             "alpha=%g, beta=%g, limit=%g)\n",
             (long long)num_elements, (long long)data_type, alpha, beta, limit);
  return 0;
}
