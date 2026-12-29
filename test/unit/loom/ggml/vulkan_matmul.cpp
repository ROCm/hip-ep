/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The Vulkan side of the packed-matmul benchmark: one GGML MUL_MAT of packed
// weights and F32 activations on llama.cpp's Vulkan backend, with both
// operands resident on the device the caller names by PCI bus id, so it is
// the GPU the Loom side ran on. The schedule sweep's vulkan stage
// (lib/Loom/Ops/MatmulPacked/Schedules/sweep/vulkan_case.py) binds it with
// ctypes and times each compute with GGML's Vulkan performance logger. The
// weights are uploaded in GGML's block layout as they are; nothing is repacked
// or computed on the CPU. Benchmark only; never loaded by hip-ep's runtime.

#include "ggml-backend.h"
#include "ggml-vulkan.h"
#include "ggml.h"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

thread_local char lastError[1024];

/// The status loom_ggml_vulkan_create returns when the Vulkan backend has no
/// kernel for the MUL_MAT: a property of the format, not a failure.
constexpr int unsupportedStatus = 2;

/// Thrown when the Vulkan backend cannot run the MUL_MAT.
struct Unsupported : std::runtime_error {
  using std::runtime_error::runtime_error;
};

/// Runs fn, recording an exception's message for loom_ggml_vulkan_error.
/// Returns 0 on success, unsupportedStatus for Unsupported and 1 for any
/// other failure.
template <class Fn> int protect(Fn fn) {
  lastError[0] = 0;
  try {
    fn();
    return 0;
  } catch (const Unsupported &e) {
    std::snprintf(lastError, sizeof(lastError), "%s", e.what());
    return unsupportedStatus;
  } catch (const std::exception &e) {
    std::snprintf(lastError, sizeof(lastError), "%s", e.what());
    return 1;
  }
}

std::string lowered(const char *text) {
  std::string result = text ? text : "";
  for (char &c : result)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return result;
}

/// The Vulkan device at PCI bus id pciBusId (domain:bus:device.function).
ggml_backend_dev_t deviceAt(const std::string &pciBusId) {
  ggml_backend_reg_t registry = ggml_backend_vk_reg();
  const std::string wanted = lowered(pciBusId.c_str());
  std::string found;
  for (size_t i = 0; registry && i < ggml_backend_reg_dev_count(registry);
       ++i) {
    ggml_backend_dev_t device = ggml_backend_reg_dev_get(registry, i);
    ggml_backend_dev_props properties{};
    ggml_backend_dev_get_props(device, &properties);
    const std::string id = lowered(properties.device_id);
    if (id == wanted)
      return device;
    found += (found.empty() ? "" : ", ") + (id.empty() ? "no PCI id" : id);
  }
  throw std::runtime_error(
      "no Vulkan device at PCI " + pciBusId +
      " (Vulkan devices: " + (found.empty() ? "none" : found) + ")");
}

/// One MUL_MAT graph with its own backend, context and device buffer.
struct Matmul {
  ggml_backend_t backend = nullptr;
  ggml_context *context = nullptr;
  ggml_backend_buffer_t buffer = nullptr;
  ggml_tensor *weights = nullptr;
  ggml_tensor *input = nullptr;
  ggml_tensor *output = nullptr;
  ggml_cgraph *graph = nullptr;
  std::string description;
  std::string pciBusId;

  ~Matmul() {
    if (backend)
      ggml_backend_synchronize(backend);
    if (buffer)
      ggml_backend_buffer_free(buffer);
    if (context)
      ggml_free(context);
    if (backend)
      ggml_backend_free(backend);
  }
};

} // namespace

extern "C" {

/// The message of the last failed call on this thread.
const char *loom_ggml_vulkan_error() { return lastError; }

/// Creates Y[m, n] = A[m, k] x W[n, k]^T on the Vulkan device at PCI bus id
/// pciBusId, where W holds weightBytes of GGML blocks of the given type and A
/// holds m x k F32 values, and uploads both. Returns 2 when the backend has
/// no kernel for that MUL_MAT and 1 for any other failure.
int loom_ggml_vulkan_create(int type, int64_t m, int64_t n, int64_t k,
                            const char *pciBusId, const void *weights,
                            size_t weightBytes, const void *input,
                            size_t inputBytes, Matmul **out) {
  return protect([&] {
    if (!out || !pciBusId || !weights || !input || m <= 0 || n <= 0 || k <= 0 ||
        type < 0 || type >= GGML_TYPE_COUNT ||
        !ggml_is_quantized(ggml_type(type)) ||
        k % ggml_blck_size(ggml_type(type)))
      throw std::invalid_argument("invalid packed matmul shape or input");
    *out = nullptr;
    auto matmul = std::make_unique<Matmul>();
    ggml_backend_dev_t device = deviceAt(pciBusId);
    ggml_backend_dev_props properties{};
    ggml_backend_dev_get_props(device, &properties);
    matmul->description =
        properties.description ? properties.description : "unknown device";
    matmul->pciBusId = lowered(properties.device_id);
    matmul->backend = ggml_backend_dev_init(device, nullptr);
    if (!matmul->backend)
      throw std::runtime_error("Vulkan backend initialization failed");
    const ggml_init_params params = {ggml_tensor_overhead() * 3 +
                                         ggml_graph_overhead_custom(16, false),
                                     nullptr, true};
    matmul->context = ggml_init(params);
    if (!matmul->context)
      throw std::runtime_error("GGML context allocation failed");
    matmul->weights =
        ggml_new_tensor_2d(matmul->context, ggml_type(type), k, n);
    matmul->input = ggml_new_tensor_2d(matmul->context, GGML_TYPE_F32, k, m);
    matmul->output =
        ggml_mul_mat(matmul->context, matmul->weights, matmul->input);
    if (!ggml_backend_supports_op(matmul->backend, matmul->output))
      throw Unsupported("the Vulkan backend has no kernel for this MUL_MAT");
    if (weightBytes != ggml_nbytes(matmul->weights) ||
        inputBytes != ggml_nbytes(matmul->input))
      throw std::invalid_argument("input byte extent mismatch");
    matmul->graph = ggml_new_graph_custom(matmul->context, 16, false);
    ggml_build_forward_expand(matmul->graph, matmul->output);
    matmul->buffer =
        ggml_backend_alloc_ctx_tensors(matmul->context, matmul->backend);
    if (!matmul->buffer)
      throw std::runtime_error("Vulkan device allocation failed");
    ggml_backend_tensor_set(matmul->weights, weights, 0, weightBytes);
    ggml_backend_tensor_set(matmul->input, input, 0, inputBytes);
    *out = matmul.release();
  });
}

/// The device's description, for example "AMD Radeon 8060S Graphics".
const char *loom_ggml_vulkan_device(Matmul *matmul) {
  return matmul->description.c_str();
}

/// The device's PCI bus id, lower case (domain:bus:device.function).
const char *loom_ggml_vulkan_pci(Matmul *matmul) {
  return matmul->pciBusId.c_str();
}

/// Runs the graph once and waits for it.
int loom_ggml_vulkan_compute(Matmul *matmul) {
  return protect([&] {
    if (ggml_backend_graph_compute(matmul->backend, matmul->graph) !=
        GGML_STATUS_SUCCESS)
      throw std::runtime_error("Vulkan graph execution failed");
  });
}

/// Copies the m x n F32 output (bytes in total) to out.
int loom_ggml_vulkan_download(Matmul *matmul, void *out, size_t bytes) {
  return protect([&] {
    if (!out || bytes != ggml_nbytes(matmul->output))
      throw std::invalid_argument("output byte extent mismatch");
    ggml_backend_tensor_get(matmul->output, out, 0, bytes);
  });
}

void loom_ggml_vulkan_release(Matmul *matmul) { delete matmul; }

} // extern "C"
