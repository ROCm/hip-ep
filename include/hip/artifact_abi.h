/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_ARTIFACT_ABI_H
#define HIP_ARTIFACT_ABI_H

#include <cstdint>

// Single source of truth for the per-model artifact's C-ABI symbol names and
// the embedded-metadata global names. These names form the contract between
// the producer (GenerateInterface emits the functions / globals; CompilerDriver
// exports them from the native DLL) and every consumer that resolves them
// (InferenceState / LoadedArtifact in the EP, and the hip-test / hip-inspect
// tools). Defining them once here makes a rename a single compile-checked edit
// instead of a set of string literals that drift into silent runtime
// lookup failures.

namespace hipdnn::abi {

// C-ABI entry points emitted by GenerateInterface and resolved by consumers.
inline constexpr const char *kInferenceInit = "inference_init";
inline constexpr const char *kInferenceCompute = "inference_compute";
inline constexpr const char *kInferenceCleanup = "inference_cleanup";
inline constexpr const char *kInferenceGetMetadataJson =
    "inference_get_metadata_json";

// Optional runtime hooks (consumers probe for these; absent on older
// artifacts).
inline constexpr const char *kRuntimeBeginCompute =
    "hipdnn_ep_runtime_begin_compute";
inline constexpr const char *kSetOutputAllocator =
    "hipdnn_ep_set_output_allocator";
inline constexpr const char *kRuntimeExchangeStream =
    "hipdnn_ep_runtime_exchange_stream";
inline constexpr const char *kRuntimeFlushOpProfile =
    "hipdnn_ep_runtime_flush_op_profile";
// Completion left to the caller, and the stream to order against
// (libhipep_backend's asynchronous runs).
inline constexpr const char *kStateDeferCompletion =
    "hipdnn_ep_state_defer_completion";
inline constexpr const char *kStateFinishCompletion =
    "hipdnn_ep_state_finish_completion";
inline constexpr const char *kStateGetStream = "hipdnn_ep_state_get_stream";

// Per-op-state-slots C-ABI symbol names (see
// docs/design/op-state-slots-design.md). kOpStatesInitFn is emitted by
// GenerateOpStateInit and called from inference_init by GenerateInterface;
// kOpStatesAlloc is defined in lib/Runtime/op_state.cpp and called from that
// emitted init function. kOpStateSet is also defined there but is now called
// internally by each construct_<op> (via OpStateT::create) rather than emitted
// by the pass; it is kept here as the single source of truth for the symbol
// name. Centralizing these keeps the producer (passes) and consumer (runtime)
// from drifting into silent JIT symbol-lookup failures. (op_state_get / _set
// are resolved via the OpStateT runtime template, not emitted by a pass.)
inline constexpr const char *kOpStatesInitFn = "hipdnn_ep_op_states_init_fn";
inline constexpr const char *kOpStatesAlloc = "hipdnn_ep_op_states_alloc";
inline constexpr const char *kOpStateSet = "hipdnn_ep_op_state_set";

// Internal-linkage globals baked into the artifact by GenerateInterface.
//   kMetadataBlobGlobal: FlatBuffers HipModelMetaInfo consumed by
//                        inference_init (constant-weight upload) -- functional.
//   kMetadataJsonGlobal: human-readable mirror, surfaced via
//                        inference_get_metadata_json for the tools.
inline constexpr const char *kMetadataBlobGlobal = "__metadata_blob";
inline constexpr const char *kMetadataJsonGlobal = "__metadata_json";

// Leading part of the artifact ABI fingerprint
// (hip/Compiler/ArtifactAbiFingerprint.h). The rest of the fingerprint follows
// exported runtime signatures, the metadata schema and the EP's boundary struct
// layouts on its own. Bump this when generated code and the runtime or EP
// change what a call means without changing any of those: an argument's units,
// a status code, a struct field's meaning, or a contract the generated code now
// relies on (for example the per-op status checks). Every cached artifact is
// then refused and recompiled.
inline constexpr unsigned kArtifactAbiEpoch = 1;

// Bytes before and after its input that a compiled Winograd conv kernel may
// read (hip.winograd_conv input_guard_bytes). Defined here because both sides
// depend on it: the compiler records it on each op, and the runtime's pool
// slack (kPoolGuard in lib/Runtime/hipdnn_ep_runtime_state.cpp) must cover
// it. The kernels' definition is HIP_WINOGRAD_INPUT_GUARD_BYTES
// (hip_custom_kernels.h); lib/Runtime/real/winograd_conv.cpp static_asserts
// that the two agree. The edge loads reach at most 2 bytes before and 4 bytes
// after the input, so it must be at least 4; 16 is a round margin.
inline constexpr int64_t kWinogradInputGuardBytes = 16;

} // namespace hipdnn::abi

#endif // HIP_ARTIFACT_ABI_H
