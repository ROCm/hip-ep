/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Artifact loader for hip_mlir.runtime. It uses no MLIR API.
// - Loads the per-model artifact with the Execution Provider's loader
//   (LoadedArtifact).
// - Drives the artifact ABI as hip-test does: host inputs, outputs from the
//   output-allocator callback, copied to host after inference_compute.

#include "LoadedArtifact.h"
#include "custom_op_mlir.hpp"
#include "hip/Support/DiskFileSystem.h"
#include "hip/artifact_abi.h"

#ifdef HIPDNN_EP_LINK_HIP_HOST
#include <hip/hip_runtime.h>
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
using mlir_compilation::output_allocator_t;
using mlir_compilation::span_t;
using mlir_compilation::tensor_t;
using mlir_compilation::customop::LoadedArtifact;

namespace {

// Host arrays are copied to the device by the runtime. Arrays on a ROCm/CUDA
// device are passed through by pointer (TENSOR_MEMORY_GPU), so the caller must
// keep them alive and finished (synchronized) for the duration of run().
using InputArray = nb::ndarray<nb::c_contig>;
using ByteArray = nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>;

// Output buffers are owned by this loader and freed once copied to host, so
// they are not the runtime-owned transients that must come from
// hipdnn_ep_state_device_alloc. Device memory on GPU builds; mock builds run
// CPU stubs that write host memory, so their outputs are host buffers.
void *allocateBuffer(size_t numBytes) {
#ifdef HIPDNN_EP_LINK_HIP_HOST
  void *data = nullptr;
  hipError_t status = hipMalloc(&data, numBytes);
  if (status != hipSuccess) {
    std::fprintf(stderr, "hip_mlir.runtime: hipMalloc(%zu) failed: %s\n",
                 numBytes, hipGetErrorString(status));
    return nullptr;
  }
  return data;
#else
  return std::calloc(numBytes, 1);
#endif
}

void freeBuffer(void *data) {
#ifdef HIPDNN_EP_LINK_HIP_HOST
  (void)hipFree(data);
#else
  std::free(data);
#endif
}

std::string copyToHost(void *host, const void *data, size_t numBytes) {
#ifdef HIPDNN_EP_LINK_HIP_HOST
  hipError_t status = hipMemcpy(host, data, numBytes, hipMemcpyDeviceToHost);
  if (status != hipSuccess) {
    return hipGetErrorString(status);
  }
#else
  std::memcpy(host, data, numBytes);
#endif
  return "";
}

struct OutputBuffer {
  std::vector<int64_t> shape;
  int64_t elementSize = 0;
  size_t numBytes = 0;
  void *data = nullptr;
  // Set when the Python allocator supplied `data`. This object keeps it alive,
  // and it is returned to Python instead of being copied to the host.
  nb::object external;

  bool ownsData() const { return data && !external.is_valid(); }
};

// The outputs of one inference_compute call, indexed by out_idx.
struct OutputBuffers {
  OutputBuffers() = default;
  OutputBuffers(const OutputBuffers &) = delete;
  OutputBuffers &operator=(const OutputBuffers &) = delete;
  ~OutputBuffers() {
    for (OutputBuffer &output : outputs)
      if (output.ownsData())
        freeBuffer(output.data);
  }

  std::vector<OutputBuffer> outputs;
  // Optional callable(out_idx, shape) -> device array.
  nb::object allocator;
};

// The generated code writes through an output pointer without checking it, and
// a Python exception cannot cross its C ABI, so a failed request stops the
// process.
[[noreturn]] void failAllocation(const std::string &message) {
  std::fprintf(stderr, "hip_mlir.runtime: %s\n", message.c_str());
  std::abort();
}

// Asks the Python allocator for an output buffer. run() released the GIL, so
// take it back for the call.
void *allocateFromPython(OutputBuffers *buffers, OutputBuffer &output,
                         int64_t outIdx) {
  const std::string who = "the allocator for output " + std::to_string(outIdx);
  nb::gil_scoped_acquire acquire;
  try {
    nb::object array = buffers->allocator(outIdx, nb::cast(output.shape));
    auto view = nb::cast<nb::ndarray<>>(array);
    if (view.device_type() == nb::device::cpu::value)
      failAllocation(who + " returned a host array");
    if (view.nbytes() < output.numBytes)
      failAllocation(who + " returned a buffer that is too small");
    output.external = array;
    return view.data();
  } catch (const nb::python_error &error) {
    failAllocation(who + " raised: " + error.what());
  }
}

// output_allocator_t::allocate, called from inside inference_compute once an
// output's shape is known.
void *allocateOutput(void *self, int64_t outIdx, const int64_t *shape,
                     int64_t rank, int64_t elementSize) {
  auto *buffers = static_cast<OutputBuffers *>(self);
  if (outIdx < 0)
    failAllocation("negative output index " + std::to_string(outIdx));
  if (static_cast<size_t>(outIdx) >= buffers->outputs.size())
    buffers->outputs.resize(static_cast<size_t>(outIdx) + 1);
  OutputBuffer &output = buffers->outputs[static_cast<size_t>(outIdx)];
  if (output.ownsData())
    freeBuffer(output.data);
  output.shape.assign(shape, shape + rank);
  output.elementSize = elementSize;
  output.numBytes = std::accumulate(
      output.shape.begin(), output.shape.end(),
      static_cast<size_t>(elementSize), [](size_t bytes, int64_t extent) {
        return bytes * static_cast<size_t>(extent);
      });
  if (buffers->allocator.is_valid())
    return output.data = allocateFromPython(buffers, output, outIdx);
  output.data = allocateBuffer(output.numBytes ? output.numBytes : 1);
  if (!output.data) {
    failAllocation("cannot allocate " + std::to_string(output.numBytes) +
                   " bytes for output " + std::to_string(outIdx));
  }
  return output.data;
}

class Model {
public:
  explicit Model(const std::string &path)
      : fileSystem_(constantsDirectory(path).c_str()) {
    std::string error;
    artifact_ = LoadedArtifact::createFromFile(path, &error);
    if (!artifact_) {
      throw std::runtime_error("cannot load '" + path + "': " + error);
    }

    auto init = artifact_->get_method<int, void **, void *, const void *>(
        hipdnn::abi::kInferenceInit);
    auto getMetadataJson = artifact_->get_method<const char *>(
        hipdnn::abi::kInferenceGetMetadataJson);
    compute_ = artifact_->get_method<int, void *, void *>(
        hipdnn::abi::kInferenceCompute);
    cleanup_ =
        artifact_->get_method<int, void *>(hipdnn::abi::kInferenceCleanup);
    setOutputAllocator_ =
        artifact_->get_method<void, void *, const output_allocator_t *>(
            hipdnn::abi::kSetOutputAllocator);
    beginCompute_ =
        artifact_->get_method<void, void *>(hipdnn::abi::kRuntimeBeginCompute);
    if (!init || !getMetadataJson || !compute_ || !cleanup_ ||
        !setOutputAllocator_) {
      throw std::runtime_error("'" + path +
                               "' does not export the inference entry points");
    }

    const char *metadataJson = getMetadataJson();
    metadataJson_ = metadataJson ? metadataJson : "";

    // Constants named in the metadata are read through fileSystem_, which is
    // rooted at the artifact's directory.
    int status = init(&state_, &fileSystem_, /*config=*/nullptr);
    if (status != 0) {
      state_ = nullptr;
      throw std::runtime_error("inference_init failed with code " +
                               std::to_string(status));
    }
  }

  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;

  ~Model() {
    if (state_)
      cleanup_(state_);
  }

  const std::string &metadataJson() const { return metadataJson_; }

  // Without an allocator, returns one (shape, element size, bytes) tuple per
  // graph output, copied to the host. With one, each output is written into
  // the device array the allocator returned and that array is returned as is.
  nb::list run(const std::vector<InputArray> &inputs, nb::object allocator) {
    std::vector<std::vector<int64_t>> shapes;
    shapes.reserve(inputs.size());
    std::vector<tensor_t> tensors;
    tensors.reserve(inputs.size());
    for (const InputArray &input : inputs) {
      std::vector<int64_t> &shape = shapes.emplace_back();
      for (size_t dim = 0; dim < input.ndim(); ++dim)
        shape.push_back(static_cast<int64_t>(input.shape(dim)));
      tensor_t tensor;
      tensor.data = const_cast<void *>(static_cast<const void *>(input.data()));
      tensor.shape = shape.data();
      tensor.rank = shape.size();
      tensor.element_size = (input.dtype().bits + 7) / 8;
      tensor.memory_type = input.device_type() == nb::device::cpu::value
                               ? mlir_compilation::TENSOR_MEMORY_CPU
                               : mlir_compilation::TENSOR_MEMORY_GPU;
      tensors.push_back(tensor);
    }
    span_t inputSpan{tensors.data(), tensors.size()};

    OutputBuffers buffers;
    if (!allocator.is_none())
      buffers.allocator = allocator;
    output_allocator_t outputAllocator{&buffers, &allocateOutput};
    int status = 0;
    {
      nb::gil_scoped_release release;
      if (beginCompute_)
        beginCompute_(state_);
      setOutputAllocator_(state_, &outputAllocator);
      status = compute_(state_, &inputSpan);
      setOutputAllocator_(state_, nullptr);
    }
    if (status != 0) {
      throw std::runtime_error("inference_compute failed with code " +
                               std::to_string(status));
    }

    nb::list results;
    for (size_t index = 0; index < buffers.outputs.size(); ++index) {
      const OutputBuffer &output = buffers.outputs[index];
      if (!output.data) {
        throw std::runtime_error("the model did not produce output " +
                                 std::to_string(index));
      }
      if (output.external.is_valid()) {
        results.append(output.external);
        continue;
      }
      auto *host = new std::vector<uint8_t>(output.numBytes);
      nb::capsule owner(host, [](void *bytes) noexcept {
        delete static_cast<std::vector<uint8_t> *>(bytes);
      });
      std::string error =
          copyToHost(host->data(), output.data, output.numBytes);
      if (!error.empty()) {
        throw std::runtime_error("copying output " + std::to_string(index) +
                                 " to host failed: " + error);
      }
      ByteArray bytes(host->data(), {host->size()}, owner);
      results.append(nb::make_tuple(output.shape, output.elementSize, bytes));
    }
    return results;
  }

private:
  static std::string constantsDirectory(const std::string &path) {
    std::filesystem::path directory = std::filesystem::path(path).parent_path();
    return directory.empty() ? std::string(".") : directory.string();
  }

  // Declared first so that it outlives the artifact and its state.
  mlir::hip::DiskFileSystem fileSystem_;
  std::unique_ptr<LoadedArtifact> artifact_;
  void *state_ = nullptr;
  int (*compute_)(void *, void *) = nullptr;
  int (*cleanup_)(void *) = nullptr;
  void (*setOutputAllocator_)(void *, const output_allocator_t *) = nullptr;
  void (*beginCompute_)(void *) = nullptr;
  std::string metadataJson_;
};

} // namespace

NB_MODULE(_hipRuntime, m) {
  m.doc() = "Loads and runs per-model artifacts produced by the HIP compiler";

  nb::class_<Model>(m, "Model")
      .def(nb::init<const std::string &>(), nb::arg("path"),
           "Loads the artifact at path and runs inference_init.")
      .def_prop_ro("metadata_json", &Model::metadataJson,
                   "The artifact's inference_get_metadata_json() string.")
      .def("run", &Model::run, nb::arg("inputs"),
           nb::arg("allocator") = nb::none(),
           "Runs inference_compute on C-contiguous arrays. Host arrays are "
           "copied to the device, device arrays are used in place. Returns "
           "(shape, element_size, bytes) for each graph output, or, when "
           "allocator(out_idx, shape) is given, the device arrays it "
           "returned.");
}
