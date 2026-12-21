/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef MLIR_CUSTOM_OP_H
#define MLIR_CUSTOM_OP_H

#include "InferenceState.h"
#include "artifact_format.h"
#include "metadata.pb.h"
#include "morphizen/morphizen.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace onnxruntime {
class Model;
}

namespace mlir_compilation {

// One grow-on-demand GPU scratch buffer for a host (CPU) graph output.
// Keeping the pointer and its capacity together (vs two parallel vectors)
// means the two can never fall out of sync on resize.
struct HostOutputScratch {
  void *ptr = nullptr; // device buffer the DLL writes into (nullptr = unset)
  size_t capacity = 0; // bytes currently allocated at ptr
};

// One grow-on-demand GPU scratch buffer allocated through a specific
// InferenceState's transient arena (hipdnn_ep_state_device_alloc/free).
// Tracking `owner` guarantees every allocation is released back to the same
// state's arena on growth, bucket switch, or session teardown.
struct StateDeviceScratch {
  void *ptr = nullptr;
  size_t capacity = 0;
  const customop::InferenceState *owner = nullptr;
};

// Custom Op implementation for MLIR-compiled models
// Loads artifacts from EPContext and executes inference
class MlirCustomOp : public morphizen::CustomOpImp {
public:
  MlirCustomOp(std::shared_ptr<const morphizen::PassContext> context,
               const std::shared_ptr<morphizen::MetaDefProto> &meta_def,
               onnxruntime::Model *model);

  // Defined out-of-line: frees the allocator-mode host-output GPU scratch and
  // releases the lazy-allocated HIPDNN_EP_PERF event pair below
  // (hipEventDestroy lives in the hip header, which we keep out of this
  // header).
  ~MlirCustomOp() override;

  // Execute inference using loaded artifact
  void Compute(const OrtApi *api, OrtKernelContext *context) const override;

private:
  // Output-allocator dispatch (2-arg inference_compute) on `state`. Installs a
  // per-Compute callback that allocates each graph output in-graph, then
  // performs any host-output device->host copies. `padded` > 0 runs `batch`
  // rows padded up to `padded` (dynamic batch): the batch inputs are copied
  // into zero-filled scratch of `padded` rows and only the first `batch` rows
  // of each output reach ORT.
  void compute_with_output_allocator(OrtKernelContext *context,
                                     const customop::InferenceState &state,
                                     int64_t batch, int64_t padded) const;

  // Loads an artifact into a runtime state with this session's file system
  // (or `fs_override` when non-null) and provider options.
  // Null with the reason in `*error` when given; fatal otherwise.
  std::unique_ptr<customop::InferenceState>
  load_state(const std::vector<uint8_t> &artifact_bytes,
             std::string *error = nullptr,
             morphizen::FileSystem *fs_override = nullptr) const;
  void warn_if_buckets_differ_from_options() const;

  // Dynamic batch: the state this call runs. A specialization compiled for
  // the batch; else, when the ops keep samples apart, the nearest larger
  // bucket with `padded` set; else an exact specialization compiled now and
  // kept (up to kMaxRuntimeSpecializations); else (inputs that disagree, a
  // batch 0 whose outputs are not known, a failed or refused compile) the
  // generic artifact, with a one-time warning per reason.
  // `empty` is set when the batch is 0 and the empty outputs were already
  // written (nothing to run).
  const customop::InferenceState &select_state(OrtKernelContext *context,
                                               int64_t &batch, int64_t &padded,
                                               bool &empty) const;
  bool write_empty_outputs(OrtKernelContext *context) const;
  const customop::InferenceState *compile_batch(int64_t batch) const;

  // Inference state owns the artifact (clear ownership via unique_ptr). The
  // generic artifact, compiled for the model's own (possibly dynamic) shapes.
  std::unique_ptr<customop::InferenceState> inference_state_;

  // Metadata from EPContext (contains output shapes)
  mlir_metadata::Metadata metadata_;

  // Maps compiler input index (= DLL input index) to ORT kernel context
  // input index. ORT's fused node may reorder inputs relative to the
  // compiler order; the mapping is derived from input_argument_indice.
  std::vector<int> input_index_map_;

  // Maps metadata output index (= DLL output index) to ORT kernel context
  // output index. Precomputed at construction to handle ordering differences
  // between the metadata (DLL-order) and the fused node (ORT-order).
  std::vector<int> output_index_map_;

  // Host-output GPU scratch: one device buffer per output index,
  // grow-on-demand, reused across Compute() and freed in the dtor. Only
  // populated when an output lands in host (CPU) memory -- the DLL writes GPU
  // results here and Compute() D2H-copies into the ORT host buffer. mutable:
  // Compute() is const but this is a runtime cache, not observable state. Left
  // empty (no allocation) in mock builds.
  mutable std::vector<HostOutputScratch> host_out_scratch_;

  // HIPDNN_EP_PERF wall-clock event pair. Created lazily on the first
  // Compute() that observes perf_enabled(), then reused for the lifetime of
  // this MlirCustomOp instance and destroyed in the destructor. Stored as
  // void* to keep hip headers out of this header; the actual hipEvent_t type
  // is just a pointer typedef on amdhip64, so the round-trip is safe.
  // Mutable because Compute() is const but lazy-init writes these once.
  mutable void *ep_perf_ev_start_ = nullptr;
  mutable void *ep_perf_ev_stop_ = nullptr;

  // ---- Dynamic batch (metadata_.specializations(); see select_state) ----
  std::shared_ptr<const morphizen::PassContext> context_;
  customop::ArtifactKind artifact_kind_ = customop::ArtifactKind::LLVM_IR;
  // Every input whose dim 0 is the batch: compiler input index, ONNX name and
  // the shape recorded at compile time. Empty when dynamic batch is off.
  struct BatchInput {
    int index;
    std::string name;
    std::vector<int64_t> dims;
  };
  std::vector<BatchInput> batch_inputs_;
  // Batch -> its state: the buckets compiled at session creation (`bucket`,
  // the padding targets) plus batches compiled on first use. A null state is
  // a bucket that failed to load or a batch whose compile failed (not
  // retried); it runs the generic artifact or another bucket.
  struct Specialization {
    std::unique_ptr<customop::InferenceState> state;
    bool bucket = false;
  };
  mutable std::map<int64_t, Specialization> specializations_;
  // Each run-time compile keeps a full copy of the weights and takes seconds
  // with the session locked, so a model whose batches are all new (every
  // batch a padding refusal sends here) stops at this many; later ones run
  // the generic artifact.
  static constexpr size_t kMaxRuntimeSpecializations = 4;
  mutable size_t runtime_compiled_ = 0;
  mutable std::set<std::string> generic_warned_;
  // Grow-only device scratch for padded inputs (one per batch input) and
  // padded outputs (one per output index), served from the selected state's
  // transient arena and freed in ~MlirCustomOp before any InferenceState.
  mutable std::vector<StateDeviceScratch> pad_in_scratch_;
  mutable std::vector<StateDeviceScratch> pad_out_scratch_;

  // Held for a whole Compute(). The runtime state, its output-allocator slot,
  // pools and stream, and host_out_scratch_ are shared by every caller, so
  // two concurrent Run calls on one session would corrupt each other's
  // outputs.
  mutable std::mutex compute_mutex_;
};

} // namespace mlir_compilation

#endif
