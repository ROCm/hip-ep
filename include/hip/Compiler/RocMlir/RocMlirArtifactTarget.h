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
};

/// One rule for both keys: provider option > env var > built-in default.
/// \p rocmlirOption and \p autotuneOption are the provider option values when
/// the session set them, nullopt otherwise. A present option wins even when it
/// is empty: `rocmlir_autotune` = "" selects LUT + quick over any env value.
/// `rocmlir` uses the env rule of hip_env_is_on ("", "0", "false", "off",
/// "no" are off, anything else on).
RocMlirSettings
resolveRocMlirSettings(const std::optional<std::string> &rocmlirOption,
                       const std::optional<std::string> &autotuneOption);

/// What CompilerDriver embeds rocMLIR and Winograd code objects for under
/// \p settings, or "" when it embeds none (the rocMLIR path off, or a build
/// without ENABLE_ROCMLIRTRITON, and HIPDNN_EP_WINOGRAD off).
///
/// The rocMLIR part is the GPU arch, plus `+autotune=<space>` when
/// benchmarking is on, and `+attention` (`+attention-f32=<bytes>` with an f32
/// cutoff) when attention merges. There is no `+lut=` suffix, whether or not
/// the shipped problem-cache LUT was consulted. HIPDNN_EP_WINOGRAD appends
/// `+winograd=<gfx>+cu=<n>` (resolveWinogradDeviceTarget), the GPU the
/// AMDMLSS kernels are linked and sized for. The model cache / EPContext
/// identity is derived from the graph alone, so an artifact that carries an
/// arch-specific code object could otherwise be reused on a different GPU, or
/// after the rocMLIR or Winograd switch or the autotune space changes. The
/// level-1 pass records this value and the custom op refuses a mismatch; both
/// resolve \p settings from their session's provider options.
std::string rocMlirArtifactTarget(const RocMlirSettings &settings);

/// rocMlirArtifactTarget() with the compute-unit count taken from \p numCU
/// instead of the device (resolveRocMlirNumCU). \p numCU is called only when
/// the rocMLIR path is on, so the device is not queried otherwise. Lets the
/// target string be tested without a GPU.
std::string rocMlirArtifactTargetFor(const RocMlirSettings &settings,
                                     int64_t (*numCU)());

} // namespace hip::compiler

#endif // HIP_COMPILER_ROCMLIRARTIFACTTARGET_H
