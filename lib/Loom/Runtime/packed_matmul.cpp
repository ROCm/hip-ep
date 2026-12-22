/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Executes an ahead-of-time compiled hip.matmul_packed: loads the image's code
// objects once per op-state slot and launches the dispatch selected for the
// call's row count on the session stream. Backend-neutral; see
// docs/design/packed-matmul-loom-backend.md.

#include "PackedDeviceProfile.h"
#include "hip_cleanup.h"
#include "hipdnn_ep_runtime.h"
#include "op_state.h"
#include "packed_matmul_image.h"
#include "runtime_state_internal.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using hip::packed::ArgumentSource;
using hip::packed::Dispatch;
using hip::packed::Image;
using GridFunction = int32_t (*)(const int64_t *, size_t, uint64_t *, size_t);

using hip::packed::kMaxDispatchArguments;

struct Range {
  uintptr_t start;
  uint64_t size;
  bool valid() const { return start && size && size <= UINTPTR_MAX - start; }
  bool intersects(Range other) const {
    return start < other.start + other.size && other.start < start + size;
  }
};

struct LoadedKernel {
  hipModule_t module = nullptr;
  hipFunction_t function = nullptr;
};

// A model library reports at most one reason for refusing packed images.
// Every slot of every session of the model shares the flag, so a model does
// not repeat it per projection. It lives here, not in RuntimeState, so builds
// without a compiler backend keep RuntimeState unchanged.
bool packedDiagnosticReported = false;

bool claimDiagnostic(RuntimeState *) {
  return !__atomic_exchange_n(&packedDiagnosticReported, true,
                              __ATOMIC_RELAXED);
}

// Refuses a launch: reports |reason| if it is the model library's first
// refusal, and returns false.
bool decline(RuntimeState *state, const char *reason) {
  if (claimDiagnostic(state))
    std::fprintf(stderr, "HIP-EP packed matmul: %s\n", reason);
  return false;
}

// Owned by one HIP-EP session slot. Module/table storage must outlive every
// submission. Completion belongs to the slot, not to the caller's stream.
struct PackedState final : OpStateT<PackedState> {
  const Image *projection = nullptr;
  const void *image = nullptr;
  int64_t imageBytes = 0;
  int device = -1;
  void *tables = nullptr;
  hipEvent_t completion = nullptr;
  bool recorded = false;
  bool needsDeviceDrain = false;
  bool failedSubmission = false;
  // Device checks passed and the tables were submitted.
  bool prepared = false;
  std::vector<LoadedKernel> kernels;
  std::vector<uint64_t> results;
  PackedState() = default;
  PackedState(const PackedState &) = delete;
  PackedState &operator=(const PackedState &) = delete;
  ~PackedState() {
    if (device < 0)
      return;
    int previous = -1;
    if (hipGetDevice(&previous) != hipSuccess ||
        (previous != device && hipSetDevice(device) != hipSuccess))
      std::terminate();
    // The caller may already have destroyed every stream used for submission.
    if (needsDeviceDrain ||
        (recorded && hipEventSynchronize(completion) != hipSuccess)) {
      if (hipDeviceSynchronize() != hipSuccess)
        std::terminate(); // Retirement is unproven; releasing storage is
                          // unsafe.
    }
    if (completion)
      HIP_CLEANUP(hipEventDestroy(completion));
    for (const auto &kernel : kernels)
      if (kernel.module)
        HIP_CLEANUP(hipModuleUnload(kernel.module));
    if (tables)
      HIP_CLEANUP(hipFree(tables));
    if (previous != device && hipSetDevice(previous) != hipSuccess)
      std::terminate();
  }

  bool bind(const void *bytes, int64_t size) {
    if (image)
      return image == bytes && imageBytes == size;
    const Image *p = hip::packed::verifyImage(bytes, size);
    if (!p)
      return false;
    results.resize(p->result_count());
    kernels.resize(p->dispatches()->size());
    projection = p;
    image = bytes;
    imageBytes = size;
    return true;
  }
  bool prepareDevice(RuntimeState *state, hipStream_t stream) {
    int current = -1;
    if (hipGetDevice(&current) != hipSuccess)
      return decline(state, "cannot query the current device");
    if (device >= 0 && device != current)
      return decline(state, "slot is bound to another device");
    if (prepared)
      // Enqueue the dependency on the current stream. Even a reused stream
      // handle is safe; no old caller-owned handle is saved or dereferenced.
      return hipStreamWaitEvent(stream, completion, 0) == hipSuccess;
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, current) != hipSuccess)
      return decline(state, "cannot query device properties");
    auto length = std::strcspn(properties.gcnArchName, ":");
    if (length != projection->processor()->size() ||
        std::memcmp(properties.gcnArchName, projection->processor()->data(),
                    length) != 0) {
      if (claimDiagnostic(state))
        std::fprintf(stderr,
                     "HIP-EP packed matmul: device %d is %.*s; image "
                     "targets %s\n",
                     current, static_cast<int>(length), properties.gcnArchName,
                     projection->processor()->c_str());
      return false;
    }
    const auto profile = hip::runtime::queryPackedDeviceProfile(current);
    if (profile.error) {
      if (claimDiagnostic(state))
        profile.reportError(current);
      return false;
    }
    if (profile.computeUnits != projection->compute_units()) {
      if (claimDiagnostic(state))
        std::fprintf(stderr,
                     "HIP-EP packed matmul: device %d (PCI %s) has %u "
                     "physical CUs; image compiled for %u\n",
                     current, profile.pciAddress, profile.computeUnits,
                     projection->compute_units());
      return false;
    }
    device = current;
    if (!completion && hipEventCreateWithFlags(
                           &completion, hipEventDisableTiming) != hipSuccess)
      return decline(state, "cannot create the completion event");
    const auto *data = projection->tables();
    if (data->size() == 0) {
      prepared = true;
      return true;
    }
    void *buffer = nullptr;
    if (hipMalloc(&buffer, data->size()) != hipSuccess)
      return decline(state, "cannot allocate the codebook tables");
    tables = buffer;
    if (reinterpret_cast<uintptr_t>(buffer) % 256 != 0) {
      failedSubmission = true;
      return decline(state, "codebook tables are not 256-byte aligned");
    }
    prepared = finishSubmission(
        stream, hipMemcpyAsync(buffer, data->data(), data->size(),
                               hipMemcpyHostToDevice, stream));
    return prepared || decline(state, "the codebook table upload failed");
  }
  bool finishSubmission(hipStream_t stream, hipError_t submitted) {
    // Fence even an error: HIP can report an earlier asynchronous error.
    // A failed record cannot prove that this submission is covered by the
    // previous event. Drain while the caller's stream is still valid.
    if (hipEventRecord(completion, stream) == hipSuccess) {
      recorded = true;
    } else {
      needsDeviceDrain = hipStreamSynchronize(stream) != hipSuccess;
      failedSubmission = true;
    }
    if (submitted != hipSuccess)
      failedSubmission = true;
    return !failedSubmission;
  }
  bool execute(RuntimeState *state, GridFunction grid, void *activation,
               void *weights, void *output, int64_t rows, int64_t destRows,
               hipStream_t stream) {
    // No rows: nothing to compute.
    if (rows == 0 && destRows == 0)
      return true;
    if (!grid || !stream)
      return decline(state, "missing grid function or stream");
    if (failedSubmission)
      return decline(state, "an earlier submission of this slot failed");
    if (rows != destRows || rows < 0 || rows > INT32_MAX)
      return decline(state, "row count outside 0..2^31-1 or unequal to the "
                            "output's");
    const auto &p = *projection;
    // Activations and output use the image's one storage width (2 or 4
    // bytes, checked by verifyImage): hip.matmul_packed's input and result
    // share an element type.
    auto rowSize = [&](uint32_t columns, uint64_t &bytes) {
      uint64_t stride = static_cast<uint64_t>(columns) * p.storage_bytes();
      if (static_cast<uint64_t>(rows) > UINT64_MAX / stride)
        return false;
      bytes = rows * stride;
      return true;
    };
    std::array<Range, 4> roots{
        {{0, p.tables()->size()},
         {reinterpret_cast<uintptr_t>(activation), 0},
         {reinterpret_cast<uintptr_t>(weights), p.packed_bytes()},
         {reinterpret_cast<uintptr_t>(output), 0}}};
    if (!rowSize(p.k(), roots[1].size) || !rowSize(p.n(), roots[3].size) ||
        !roots[1].valid() || !roots[2].valid() || !roots[3].valid())
      return decline(state, "activation, weight or output extent overflows");
    if (roots[3].intersects(roots[1]) || roots[3].intersects(roots[2]))
      return decline(state, "output overlaps the activations or weights");
    if (grid(&rows, 1, results.data(), results.size()) != 0)
      return decline(state, "the grid function refused the row count");
    const Dispatch *selected = nullptr;
    unsigned ordinal = 0;
    std::array<unsigned, 3> xyz{};
    for (unsigned i = 0; i < p.dispatches()->size(); ++i) {
      const auto *d = p.dispatches()->Get(i);
      const uint64_t *tuple = results.data() + d->grid_result();
      if (!tuple[0] || !tuple[1] || !tuple[2])
        continue;
      if (selected)
        return decline(state, "the grid function selected two dispatches");
      const auto *block = d->workgroup();
      const uint32_t workgroup[3] = {block->Get(0), block->Get(1),
                                     block->Get(2)};
      if (!hip::packed::launchFits(tuple, workgroup))
        return decline(state, "the selected grid exceeds the device limits");
      selected = d;
      ordinal = i;
      std::copy_n(tuple, 3, xyz.begin());
    }
    if (!selected)
      return decline(state, "the grid function selected no dispatch");
    for (auto *arg : *selected->arguments()) {
      if (arg->source() == ArgumentSource::HostIndex) {
        if (results[arg->index()] > INT32_MAX)
          return decline(state, "a scalar kernel argument exceeds 2^31-1");
      } else if (arg->bytes() != UINT64_MAX &&
                 arg->bytes() >
                     roots[static_cast<unsigned>(arg->source())].size)
        return decline(state, "a buffer argument exceeds its allocation");
    }
    if (!prepareDevice(state, stream))
      return false; // prepareDevice reported why
    auto &kernel = kernels[ordinal];
    if (!kernel.module &&
        hipModuleLoadData(&kernel.module, selected->code_object()->data()) !=
            hipSuccess)
      return decline(state, "cannot load a code object");
    if (!kernel.function &&
        hipModuleGetFunction(&kernel.function, kernel.module,
                             selected->entry()->c_str()) != hipSuccess)
      return decline(state, "cannot find a kernel entry in its code object");
    roots[0].start = reinterpret_cast<uintptr_t>(tables);
    std::array<uint32_t, kMaxDispatchArguments> scalars{};
    std::array<void *, kMaxDispatchArguments> params{};
    unsigned index = 0;
    for (auto *arg : *selected->arguments()) {
      if (arg->source() == ArgumentSource::HostIndex) {
        scalars[index] = static_cast<uint32_t>(results[arg->index()]);
        params[index] = &scalars[index];
      } else {
        params[index] = &roots[static_cast<unsigned>(arg->source())].start;
      }
      ++index;
    }
    auto *block = selected->workgroup();
    auto err = hipModuleLaunchKernel(
        kernel.function, xyz[0], xyz[1], xyz[2], block->Get(0), block->Get(1),
        block->Get(2), 0, stream, params.data(), nullptr);
    return finishSubmission(stream, err) ||
           decline(state, "the kernel launch or its completion record failed");
  }
};
} // namespace

extern "C" int8_t
hipdnn_ep_op_state_construct_packed_matmul(RuntimeState *state, int32_t slot) {
  hipdnn_ep_op_state_set(state, slot, PackedState::create().release());
  return 0;
}
extern "C" int32_t wrap_packed_matmul(RuntimeState *state, int32_t slot,
                                      const void *image, int64_t size,
                                      GridFunction grid, void *activation,
                                      void *weights, void *output, int64_t rows,
                                      int64_t destRows) {
  auto *packed = PackedState::get_op_state(state, slot);
  bool launched = false;
  if (!packed)
    launched = decline(state, "no packed-matmul state in this slot");
  else if (!packed->bind(image, size))
    launched = decline(state, "the image fails verification or differs from "
                              "the slot's");
  else
    launched = packed->execute(
        state, grid, activation, weights, output, rows, destRows,
        static_cast<hipStream_t>(hipdnn_ep_state_get_stream(state)));
  if (launched)
    return 0;
  hipdnn_ep_state_set_error_flag(state, -1);
  return -1;
}
