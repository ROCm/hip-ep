/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Dependency-free so the level-1 pass and the custom op can both include it
// without pulling in MLIR or rocMLIR headers.

#ifndef HIP_COMPILER_ROCMLIRARTIFACTTARGET_H
#define HIP_COMPILER_ROCMLIRARTIFACTTARGET_H

#include <cstdint>
#include <optional>
#include <string>

namespace hip::compiler {

/// EP provider option keys for the rocMLIR switches. Each overrides the env
/// var named next to it for one session.
inline constexpr const char *kRocMlirOption = "rocmlir";
inline constexpr const char *kRocMlirEnv = "HIPDNN_EP_ROCMLIR";
inline constexpr const char *kRocMlirAutotuneOption = "rocmlir_autotune";
inline constexpr const char *kRocMlirAutotuneEnv = "HIPDNN_EP_ROCMLIR_AUTOTUNE";
inline constexpr const char *kRocMlirPrecisionOption = "rocmlir_precision";
inline constexpr const char *kRocMlirPrecisionEnv =
    "HIPDNN_EP_ROCMLIR_PRECISION";

/// The rocMLIR selection one compile runs with, resolved once per session by
/// resolveRocMlirSettings and then passed down explicitly: to CompilerDriver
/// through CompilationOptions.rocmlir, and to rocMlirArtifactTarget for the
/// cache key. Nothing below the resolver reads the two env vars, so the
/// pipeline choice, the autotune space, the LUT decision and the artifact key
/// cannot disagree, and concurrent sessions in one process do not share it.
struct RocMlirSettings {
  /// Run eligible subgraphs through rocMLIR. Off by default.
  bool enabled = false;
  /// Autotune mode, raw. "" consults the shipped LUT and tunes the quick
  /// space on a miss. "quick", "full" or "exhaustive" skip the LUT and tune
  /// that space. Anything else warns and behaves like "quick" (it still skips
  /// the LUT, as a non-empty HIPDNN_EP_ROCMLIR_AUTOTUNE always has).
  std::string autotune;
  /// Where `autotune` came from, for warnings: the provider option or the
  /// env var.
  bool autotuneFromOption = false;
  /// Compute precision of an fp32 model on the rocMLIR path: "" keeps fp32,
  /// "fp16" runs Conv / ConvTranspose / MatMul / Gemm and the pointwise ops
  /// between them in f16 behind casts (onnx-fp16-compute), graph inputs and
  /// outputs staying f32. Always "" or "fp16": resolveRocMlirSettings maps
  /// "fp32" to "" and warns about anything else.
  std::string precision;
};

/// One rule for both keys: provider option > env var > built-in default.
/// \p rocmlirOption and \p autotuneOption are the provider option values when
/// the session set them, nullopt otherwise. A present option wins even when it
/// is empty: `rocmlir_autotune` = "" selects LUT + quick over any env value.
/// \p precisionOption likewise for `rocmlir_precision` (env
/// HIPDNN_EP_ROCMLIR_PRECISION).
/// `rocmlir` uses the env rule of hip_env_is_on ("", "0", "false", "off",
/// "no" are off, anything else on).
RocMlirSettings resolveRocMlirSettings(
    const std::optional<std::string> &rocmlirOption,
    const std::optional<std::string> &autotuneOption,
    const std::optional<std::string> &precisionOption = std::nullopt);

/// What CompilerDriver embeds rocMLIR code objects for under \p settings, or
/// "" when the rocMLIR path is off (settings.enabled false, or a build
/// without ENABLE_ROCMLIRTRITON).
///
/// The string is the GPU arch, plus `+autotune=<space>` when benchmarking is
/// on, `+mha-split` (the static attention split, in every rocMLIR session),
/// and `+attention[-f32=<bytes>][-hd=<n>][-mha=<scores>]` when attention
/// merges: the f32 cutoff, the f32 head dim limit and the f16 prefill
/// threshold follow in that order, and a zero
/// value omits its part, then `+fp16` when the fp16 compute pass is on. There
/// is no `+lut=` suffix, whether or not the shipped problem-cache LUT was
/// consulted. The model cache / EPContext identity is derived from the graph
/// alone, so an artifact that carries an arch-specific HSACO could otherwise be
/// reused on a different GPU, or after the rocMLIR switch or the autotune space
/// changes. The level-1 pass records this value and the custom op refuses a
/// mismatch; both resolve \p settings from their session's provider options.
std::string rocMlirArtifactTarget(const RocMlirSettings &settings);

/// rocMlirArtifactTarget() with the compute-unit count taken from \p numCU
/// instead of the device (resolveRocMlirNumCU). \p numCU is called only when
/// the rocMLIR path is on, so the device is not queried otherwise. Lets the
/// target string be tested without a GPU.
std::string rocMlirArtifactTargetFor(const RocMlirSettings &settings,
                                     int64_t (*numCU)());

} // namespace hip::compiler

#endif // HIP_COMPILER_ROCMLIRARTIFACTTARGET_H
