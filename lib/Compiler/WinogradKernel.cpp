/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- WinogradKernel.cpp - Configure hip.winograd_conv kernels -----------===//
//
// The Winograd conv kernels are compiled ahead of time into
// custom_kernels_<arch> (lib/Runtime/Kernels/hip/winograd), with the shape as
// kernel arguments, plus instances specialized to the hot shapes of an arch's
// Winograd table. While a model compiles, each hip.winograd_conv only gets
// its configuration (which compiled instance runs it) and its input guard.
// Nothing is built or timed here.
//
//===----------------------------------------------------------------------===//

#include "hip/Compiler/WinogradKernel.h"

#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/ADT/StringMap.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/Support/FormatVariadic.h>
#include <mlir/IR/BuiltinAttributes.h>

#include <algorithm>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mlir::hip {

bool winogradKernelSupportsArch(llvm::StringRef arch) {
  return arch == "gfx1151" || arch.starts_with("gfx12");
}

WinogradConfig chooseWinogradConfig(int64_t n, int64_t c, int64_t h, int64_t w,
                                    int64_t k) {
  // The fallback when the configuration is neither in a table row nor timed
  // (tuning off). From per-shape timings of the compiled instances on gfx1151
  // over the shapes that the gate admits: four waves with fold-at-end and the
  // T store win on nearly every shape, including small C over a large image.
  // Eight waves with fold-at-end win when the work per output tile times the
  // tile count is large (N * C * K about 1.5M and up: at 1.64M they win by
  // 3.6 % in a model). The raw filter store (8,1,1,0,1) lost to fold-at-end
  // on every timed shape of that range, so the rule does not pick it (the
  // tuner still times it). Every configuration returned here must be one of
  // the instances compiled in
  // lib/Runtime/Kernels/hip/winograd/winograd_conv_nw<waves>.hip.
  (void)h;
  (void)w;
  WinogradConfig config;
  constexpr int64_t kEightWaveWork = 1500000;
  if (n * c * k >= kEightWaveWork)
    config.waves = 8;
  return config;
}

bool parseWinogradConfig(llvm::StringRef text, WinogradConfig &config) {
  llvm::SmallVector<llvm::StringRef, 5> parts;
  text.trim().split(parts, ',');
  if (parts.size() != 5)
    return false;
  int64_t v[5];
  for (size_t i = 0; i < 5; ++i)
    if (parts[i].trim().getAsInteger(10, v[i]) || v[i] < 0)
      return false;
  if (v[0] < 1 || v[1] < 1 || v[2] < 1 || v[3] > 1 || v[4] > 1)
    return false;
  config.waves = v[0];
  config.outBlocks = v[1];
  config.channelSplit = v[2];
  config.foldAtEnd = v[3] != 0;
  config.fullTransform = v[4] != 0;
  return true;
}

namespace {

std::string configName(const WinogradConfig &c) {
  return llvm::formatv("nw={0} kw={1} sk={2} fe={3} ft={4}", c.waves,
                       c.outBlocks, c.channelSplit, c.foldAtEnd ? 1 : 0,
                       c.fullTransform ? 1 : 0)
      .str();
}

bool sameConfig(const WinogradConfig &a, const WinogradConfig &b) {
  return a.waves == b.waves && a.outBlocks == b.outBlocks &&
         a.channelSplit == b.channelSplit && a.foldAtEnd == b.foldAtEnd &&
         a.fullTransform == b.fullTransform;
}

WinogradConfig makeConfig(int64_t waves, int64_t outBlocks, bool foldAtEnd,
                          bool fullTransform) {
  WinogradConfig c;
  c.waves = waves;
  c.outBlocks = outBlocks;
  c.foldAtEnd = foldAtEnd;
  c.fullTransform = fullTransform;
  return c;
}

// The custom kernel library's Winograd entry points, resolved from the
// library the EP loads (next to this module: custom_kernels_<arch>, else its
// generic family's), on Windows and Linux alike.
using ConvFn = int (*)(void *, const void *, const void *, const void *, void *,
                       int64_t, int64_t, int64_t, int64_t, int64_t, int, int,
                       int, int, int, int, float, int);
using TransformFn = int (*)(void *, const void *, void *, int64_t, int64_t,
                            int);
using FusedFn = int (*)(void *, const void *, const void *, const void *,
                        const void *, void *, int64_t, int64_t, int64_t,
                        int64_t, int64_t, int, int, int, int, int, int, float,
                        float, float, float, int);
struct KernelLib {
  ConvFn conv = nullptr;
  TransformFn transform = nullptr;
  FusedFn fused = nullptr; // null in a library without residual instances
};

const KernelLib &kernelLib(llvm::StringRef arch) {
  static llvm::StringMap<KernelLib> libs;
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  auto [it, inserted] = libs.try_emplace(arch);
  if (!inserted)
    return it->second;
  // The names the runtime loads (LlvmIrJit): the arch's library, else its
  // generic family's.
  llvm::SmallVector<std::string, 2> archs = {arch.str()};
  if (arch.starts_with("gfx11"))
    archs.push_back("gfx11-generic");
  else if (arch.starts_with("gfx12"))
    archs.push_back("gfx12-generic");
  for (const std::string &name : archs) {
#ifdef _WIN32
    void *handle = openLibraryNextToModule({"custom_kernels_" + name + ".dll"});
#else
    void *handle =
        openLibraryNextToModule({"libcustom_kernels_" + name + ".so"});
#endif
    it->second.conv = reinterpret_cast<ConvFn>(
        librarySymbol(handle, "hip_winograd_f23_conv_f16"));
    it->second.transform = reinterpret_cast<TransformFn>(
        librarySymbol(handle, "hip_winograd_f23_weight_transform_f16"));
    it->second.fused = reinterpret_cast<FusedFn>(
        librarySymbol(handle, "hip_winograd_f23_conv_f16_fused"));
    if (it->second.conv && it->second.transform)
      break;
    it->second = KernelLib();
  }
  return it->second;
}

// The configurations timed for a conv: the rule's pick, then the
// runtime-shape instances that win somewhere (4,1,1,1,0, 8,1,1,0,1 and
// 8,1,1,1,0).
SmallVector<WinogradConfig> tuningCandidates(const WinogradConfig &pick) {
  SmallVector<WinogradConfig> out = {pick};
  for (const WinogradConfig &c :
       {makeConfig(4, 1, true, false), makeConfig(8, 1, false, true),
        makeConfig(8, 1, true, false)})
    if (llvm::none_of(
            out, [&](const WinogradConfig &o) { return sameConfig(o, c); }))
      out.push_back(c);
  return out;
}

// The configurations with a residual instance for `channels` input
// channels: 4,1,1,1,0, and 8,1,1,0,1 and 8,1,1,1,0 when C % 16 == 0.
bool hasResidualInstance(const WinogradConfig &c, int64_t channels) {
  if (c.outBlocks != 1 || c.channelSplit != 1)
    return false;
  if (c.waves == 4)
    return c.foldAtEnd && !c.fullTransform;
  return channels % 16 == 0 && c.waves == 8 && c.foldAtEnd != c.fullTransform;
}

// A residual conv's configuration: `c` when it has a residual instance, else
// the one the runtime falls back to for its filter store (4,1,1,1,0 when C
// is not a multiple of 16).
WinogradConfig residualConfig(const WinogradConfig &c, int64_t channels) {
  if (hasResidualInstance(c, channels))
    return c;
  return c.fullTransform && channels % 16 == 0 ? makeConfig(8, 1, false, true)
                                               : makeConfig(4, 1, true, false);
}

struct TuneProblem {
  int64_t n, c, h, w, k;
  bool bias;
  bool residual = false;
  float alpha;
  int variants;
  WinogradConfig pick;
  SmallVector<WinogradConfig> candidates;
  SmallVector<std::optional<double>> ms;
};

// Times every candidate of `p` and returns the fastest when it beats the
// pick (candidates[0]) by more than 3%; else the pick. The inputs are
// constant (fp16 0.0625): the time does not depend on the values.
WinogradConfig tune(TuneProblem &p, const KernelLib &lib) {
  const size_t x = p.n * p.c * p.h * p.w * 2, y = p.n * p.k * p.h * p.w * 2;
  const size_t g = 9 * p.k * p.c * 2, t = 12 * p.k * p.c * 2;
  // Buffers: x, weights g, store T, store g, bias, y. 256 guard bytes cover
  // the kernel's 16 around its input.
  // A residual problem times the residual instances, reading a seventh
  // buffer of the output's size.
  std::vector<size_t> bytes = {x, g, t, g, static_cast<size_t>(p.k * 2), y};
  if (p.residual)
    bytes.push_back(y);
  HostLaunch setup = [&](void *stream, llvm::ArrayRef<void *> b) {
    return lib.transform(stream, b[1], b[2], p.k, p.c, 0) == 0 &&
           lib.transform(stream, b[1], b[3], p.k, p.c, 1) == 0;
  };
  std::vector<HostLaunch> launches;
  for (const WinogradConfig &c : p.candidates)
    launches.push_back([&p, &lib, c](void *stream, llvm::ArrayRef<void *> b) {
      if (p.residual)
        return lib.fused(stream, b[0], c.fullTransform ? b[3] : b[2], b[4],
                         b[6], b[5], p.n, p.c, p.h, p.w, p.k,
                         static_cast<int>(c.waves),
                         static_cast<int>(c.outBlocks),
                         static_cast<int>(c.channelSplit), c.foldAtEnd ? 1 : 0,
                         c.fullTransform ? 1 : 0, 1, p.alpha, 1.0f, 1.0f, 1.0f,
                         p.variants | 4) == 0;
      return lib.conv(stream, b[0], c.fullTransform ? b[3] : b[2],
                      p.bias ? b[4] : nullptr, b[5], p.n, p.c, p.h, p.w, p.k,
                      static_cast<int>(c.waves), static_cast<int>(c.outBlocks),
                      static_cast<int>(c.channelSplit), c.foldAtEnd ? 1 : 0,
                      c.fullTransform ? 1 : 0, 1, p.alpha, p.variants) == 0;
    });
  std::vector<std::optional<double>> ms =
      benchmarkHostLaunches(bytes, 256, setup, launches);
  p.ms.assign(ms.begin(), ms.end());
  if (!ms[0])
    return p.pick;
  size_t best = 0;
  for (size_t i = 1; i < ms.size(); ++i)
    if (ms[i] && *ms[i] < *ms[best])
      best = i;
  return *ms[best] < *ms[0] * (1.0 - kWinogradTuneMargin) ? p.candidates[best]
                                                          : p.pick;
}

} // namespace

LogicalResult assignWinogradConfigs(ModuleOp module, llvm::raw_ostream *log,
                                    const WinogradAssignOptions &options) {
  MLIRContext *ctx = module.getContext();
  Type i64 = IntegerType::get(ctx, 64);
  const WinogradConfig *forced = options.forced;
  // With tuning, time each distinct rule-gated problem once (the epilogue is
  // part of it: a conv without a bias cannot take a shape-class instance).
  llvm::StringMap<TuneProblem> problems;
  const KernelLib *lib = nullptr;
  if (options.tune && !forced) {
    lib = &kernelLib(options.arch);
    if (!lib->conv) {
      if (log)
        *log << "[winograd] tune: no custom kernel library for " << options.arch
             << "; keeping the rule's configurations\n";
      lib = nullptr;
    }
  }
  auto problemKey = [](WinogradConvOp op) {
    auto x = cast<ShapedType>(op.getInput().getType()).getShape();
    const int64_t k = cast<ShapedType>(op.getWeights().getType()).getDimSize(0);
    return llvm::formatv("{0}x{1}x{2}x{3}->{4} {5}{6}", x[0], x[1], x[2], x[3],
                         k, op.getBias() ? "bias" : "nobias",
                         op.getResidual() ? " residual" : "")
        .str();
  };
  const int variants = options.shapeClass ? 2 : 0;
  if (lib) {
    module.walk([&](WinogradConvOp op) {
      if (op.getWaves() != 0)
        return;
      auto x = cast<ShapedType>(op.getInput().getType()).getShape();
      const int64_t k =
          cast<ShapedType>(op.getWeights().getType()).getDimSize(0);
      auto [it, inserted] = problems.try_emplace(problemKey(op));
      if (!inserted)
        return;
      TuneProblem &p = it->second;
      p.n = x[0];
      p.c = x[1];
      p.h = x[2];
      p.w = x[3];
      p.k = k;
      p.bias = static_cast<bool>(op.getBias());
      p.alpha = op.getActivation() == "leaky_relu"
                    ? static_cast<float>(op.getAlpha().convertToDouble())
                    : 0.0f;
      p.variants = variants;
      p.pick = chooseWinogradConfig(x[0], x[1], x[2], x[3], k);
      p.residual = static_cast<bool>(op.getResidual());
      if (p.residual) {
        p.pick = residualConfig(p.pick, p.c);
        // The library may predate the residual instances: keep the pick.
        p.candidates = {p.pick};
        if (lib->fused)
          for (const WinogradConfig &c : tuningCandidates(p.pick))
            if (hasResidualInstance(c, p.c) && !sameConfig(c, p.pick))
              p.candidates.push_back(c);
      } else {
        p.candidates = tuningCandidates(p.pick);
      }
    });
    for (auto &entry : problems) {
      TuneProblem &p = entry.second;
      if (p.residual && (!lib->fused || p.candidates.size() < 2))
        continue;
      p.pick = tune(p, *lib);
      if (!log)
        continue;
      for (size_t i = 0; i < p.candidates.size(); ++i)
        *log << "[winograd] tune " << entry.first() << " "
             << configName(p.candidates[i]) << ": "
             << (i < p.ms.size() && p.ms[i]
                     ? llvm::formatv("{0:f4} ms", *p.ms[i]).str()
                     : std::string("n/a"))
             << "\n";
    }
  }

  llvm::StringSet<> logged;
  module.walk([&](WinogradConvOp op) {
    auto x = cast<ShapedType>(op.getInput().getType()).getShape();
    const int64_t k = cast<ShapedType>(op.getWeights().getType()).getDimSize(0);
    // hip-winograd-conv already set the configuration of a conv that a
    // Winograd table row decided (waves != 0); the rest take the rule's, or
    // the timed pick.
    WinogradConfig config;
    if (forced) {
      config = *forced;
    } else if (op.getWaves() != 0) {
      config.waves = op.getWaves();
      config.outBlocks = op.getOutBlocks();
      config.channelSplit = op.getChannelSplit();
      config.foldAtEnd = op.getFoldAtEnd();
      config.fullTransform = op.getFullTransform();
    } else if (auto it = problems.find(problemKey(op)); it != problems.end()) {
      config = it->second.pick;
    } else {
      config = chooseWinogradConfig(x[0], x[1], x[2], x[3], k);
    }
    // A residual conv runs a residual instance (also under a forced
    // configuration).
    if (op.getResidual())
      config = residualConfig(config, x[1]);
    // A forced configuration is a runtime-shape instance.
    if (forced)
      op.setSpecializedAttr(BoolAttr::get(ctx, false));
    op.setShapeClassAttr(BoolAttr::get(ctx, options.shapeClass));
    op.setWavesAttr(IntegerAttr::get(i64, config.waves));
    op.setOutBlocksAttr(IntegerAttr::get(i64, config.outBlocks));
    op.setChannelSplitAttr(IntegerAttr::get(i64, config.channelSplit));
    op.setFoldAtEndAttr(BoolAttr::get(ctx, config.foldAtEnd));
    op.setFullTransformAttr(BoolAttr::get(ctx, config.fullTransform));
    op.setInputGuardBytesAttr(IntegerAttr::get(i64, kWinogradInputGuardBytes));
    if (!log)
      return;
    std::string line = llvm::formatv(
        "[winograd] config {0}x{1}x{2}x{3}->{4} {5} {6} {7:f2}: nw={8} "
        "kw={9} sk={10} fe={11} ft={12} spec={13} cls={14}",
        x[0], x[1], x[2], x[3], k, op.getBias() ? "true" : "false",
        op.getActivation(), op.getAlpha().convertToDouble(), config.waves,
        config.outBlocks, config.channelSplit, config.foldAtEnd ? 1 : 0,
        config.fullTransform ? 1 : 0, op.getSpecialized() ? 1 : 0,
        options.shapeClass ? 1 : 0);
    if (logged.insert(line).second)
      *log << line << "\n";
  });
  return success();
}

} // namespace mlir::hip
