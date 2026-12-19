/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/CompilerDriver.h"
#include "hip/Compiler/PluginRegistry.h"
#include "hip/Compiler/RocMlir/RocMlirArtifactTarget.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/ConvLayoutParams.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/InitAllPasses.h"
#include "hip/Support/DiskFileSystem.h"

#ifdef ENABLE_ROCMLIRTRITON
#include "hip/Compiler/RocMlir/RocMlirAutotune.h"
#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Compiler/RocMlir/RocMlirProblemCache.h"
#include "hip/Compiler/RocMlirChannelsLastGate.h"
#include "hip/Compiler/WinogradKernel.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/Passes.h"
#include <functional>
#include <optional>
#endif

#if HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS
#include "hip/Target/LLVM/DLLLinker.h"
#endif
#include "hip/Target/LLVM/LLVMBackend.h"
#include "hip/artifact_abi.h"
#include "hip/native_artifacts.h"

#include "mlir/Dialect/Bufferization/Transforms/Passes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

#include "hip/debug_log.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <sstream>

namespace hip::compiler {

namespace {
bool fileExists(const std::string &path) {
  llvm::sys::fs::file_status status;
  std::error_code EC = llvm::sys::fs::status(path, status);
  return !EC && llvm::sys::fs::exists(status);
}

// Offload eligible subgraphs to rocMLIR instead of the hipBLASLt/hipDNN
// library path. Opt-in because it compiles GPU kernels during session
// creation: a graph with many outlined kernels pays that serially, once per
// session. The switch is resolved once per session (provider option `rocmlir`,
// else HIPDNN_EP_ROCMLIR) by resolveRocMlirSettings; "0" turns it off, so a
// run can be forced back onto the library path without unsetting anything.
bool rocMlirPipelineRequested(const RocMlirSettings &settings) {
#ifdef ENABLE_ROCMLIRTRITON
  return settings.enabled;
#else
  (void)settings;
  return false;
#endif
}

// The session's selection when the caller passed one in CompilationOptions,
// else the env vars (hip-compiler and other callers without provider options).
RocMlirSettings
rocMlirSettingsFor(const mlir::hip::CompilationOptionsT &options) {
  if (!options.rocmlir)
    return resolveRocMlirSettings(std::nullopt, std::nullopt);
  RocMlirSettings settings;
  settings.enabled = options.rocmlir->enabled;
  settings.autotune = options.rocmlir->autotune;
  settings.autotuneFromOption = options.rocmlir->autotune_from_option;
  return settings;
}

#ifdef ENABLE_ROCMLIRTRITON
// HIPDNN_EP_ROCMLIR_PRE_FUSION_DUMP=<dir> writes the IR that the rocMLIR
// fusion reads, one file per compiled graph. The first line records the
// fusion options in --hip-rocmlir-fusion syntax, so that hip-mlir-opt can
// replay the same fusion without a GPU.
void dumpPreFusionIR(
    mlir::ModuleOp module,
    const mlir::hip::FuseRocMlirAnchorPassOptions &fuseOpts,
    const mlir::hip::FuseRocMlirAttentionPassOptions &attentionOpts) {
  std::string dir = hip_get_env("HIPDNN_EP_ROCMLIR_PRE_FUSION_DUMP");
  if (dir.empty())
    return;
  static std::atomic<unsigned> sDumpSeq{0};
  if (std::error_code ec = llvm::sys::fs::create_directories(dir)) {
    llvm::errs() << "[CompilerDriver] cannot create " << dir << ": "
                 << ec.message() << "\n";
    return;
  }
  llvm::SmallString<256> path(dir);
  llvm::sys::path::append(
      path, "pre-fusion." + std::to_string(sDumpSeq.fetch_add(1)) + ".mlir");
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec) {
    llvm::errs() << "[CompilerDriver] cannot open " << path << ": "
                 << ec.message() << "\n";
    return;
  }
  os << "// hip-rocmlir-fusion: arch=" << fuseOpts.arch
     << " gemm-gemm-accel-types="
     << llvm::join(fuseOpts.gemmGemmAccelTypes, ",")
     << " standalone-elementwise="
     << (fuseOpts.standaloneElementwise ? "true" : "false")
     << " int4-weights=" << (fuseOpts.int4Weights ? "true" : "false")
     << " attention=" << (fuseOpts.attention ? "true" : "false")
     << " force-attention=" << (attentionOpts.force ? "true" : "false")
     << " num-cu=" << attentionOpts.numCU
     << " cache-bytes=" << attentionOpts.cacheBytes << "\n";
  module->print(os);
}

// What HIPDNN_EP_ROCMLIR_DUMP_IR asks for in one compile. The value is the
// stage to dump, `hip` or `tosa` (case-insensitive); they are the provider's
// counterparts of hip-rocmlir-compiler's --dump-hip and --dump-tosa. The file
// is written to the current working directory as hip.<N>.mlir or
// tosa.<N>.mlir.
//
// ORT can invoke the compiler more than once per session, and a single sink
// would be overwritten by each call, so every compile that asks for a dump
// takes a process-wide sequence number: hip.0.mlir, hip.1.mlir, ...
struct RocMlirDump {
  enum class Kind { None, Hip, Tosa };
  Kind kind = Kind::None;
  std::string path;
};

RocMlirDump rocMlirDumpFromEnv() {
  RocMlirDump dump;
  std::string value = hip_get_env("HIPDNN_EP_ROCMLIR_DUMP_IR");
  if (value.empty())
    return dump;
  std::string lower = llvm::StringRef(value).lower();
  if (lower == "hip")
    dump.kind = RocMlirDump::Kind::Hip;
  else if (lower == "tosa")
    dump.kind = RocMlirDump::Kind::Tosa;
  else {
    llvm::errs() << "[CompilerDriver] ignoring HIPDNN_EP_ROCMLIR_DUMP_IR='"
                 << value << "': expected 'hip' or 'tosa'\n";
    return dump;
  }
  static std::atomic<unsigned> sDumpSeq{0};
  dump.path = (llvm::Twine(lower) + "." +
               std::to_string(sDumpSeq.fetch_add(1)) + ".mlir")
                  .str();
  return dump;
}

// Write a module as MLIR text. These dumps are diagnostics, so a failure is
// reported and the compile goes on, as in hip-rocmlir-compiler.
void dumpModuleText(mlir::ModuleOp module, llvm::StringRef label,
                    llvm::StringRef path) {
  llvm::StringRef parent = llvm::sys::path::parent_path(path);
  if (!parent.empty())
    llvm::sys::fs::create_directories(parent);
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec) {
    llvm::errs() << "[CompilerDriver] cannot open '" << path << "' to dump "
                 << label << " MLIR: " << ec.message() << "\n";
    return;
  }
  module->print(os);
  os << "\n";
  // A full disk shows up only when the stream is flushed.
  os.flush();
  if (os.has_error()) {
    llvm::errs() << "[CompilerDriver] failed writing " << label << " MLIR to "
                 << path << ": " << os.error().message() << "\n";
    os.clear_error();
    return;
  }
  llvm::errs() << "[CompilerDriver] wrote " << label << " MLIR to " << path
               << "\n";
}
#endif

#ifdef ENABLE_ROCMLIRTRITON
// The Winograd kernels exist for gfx1151 and the gfx12 family only.
// HIPDNN_EP_WINOGRAD unset: on where the arch's parameter set says so
// (winogradDefaultOn, ConvLayoutParams.h); 0 / off: off; anything else: on
// wherever the kernels exist.
// HIPDNN_EP_ROCMLIR_CHANNELS_LAST for this compile. The gated layout reads
// the tables the autotuner reads, so it is off when there are none: no
// autotune (HIP_ROCMLIR_SKIP_BENCHMARKING), or a tuning type, under which the
// tables are not read for hits.
mlir::hip::RocMlirChannelsLastSetting
channelsLastSetting(const RocMlirSettings &settings) {
  mlir::hip::RocMlirChannelsLastSetting setting =
      mlir::hip::parseRocMlirChannelsLastSetting(
          hip_get_env("HIPDNN_EP_ROCMLIR_CHANNELS_LAST"));
  mlir::hip::AutotuneSpace space;
  if (setting.gated && (!mlir::hip::rocMlirAutotuneSpace(settings, space) ||
                        mlir::hip::rocMlirTuningTypeProvided(settings)))
    setting = {};
  return setting;
}

// The form of the concat split the switch turns on: every conv that alone
// reads a two-input channel concat, the ones the Winograd gate admits
// included.
constexpr const char *kConcatSplitDefault = "all";

// The parts of the channels-last layout of one compile.
//
// HIPDNN_EP_ROCMLIR_CHANNELS_LAST is the one switch: when the layout is on,
// every part below is on with the value its rule was fitted to. The variable
// named with each part is a debug and test override: unset, the part follows
// the switch; set, it takes that value. The Winograd parts need Winograd.
struct LayoutFeatures {
  // HIPDNN_EP_WINOGRAD_NHWC (0 / 1): a Winograd conv that only convolution
  // kernels read stores channels-last, so it starts a chain.
  bool winogradStore = false;
  // The parameter set of the arch (ConvLayoutParams.h): its key and its fit.
  // The Winograd gate, the Winograd load and the instance choice read it.
  std::string layoutParams = "none";
  std::string layoutParamsFit;
  // HIPDNN_EP_WINOGRAD_NHWC_LOAD ("default": the load list of the parameter
  // set; 0: off; <channels>[:all], for measurements: a channel limit alone,
  // behind a producer that is not a Winograd conv, or with ":all" behind
  // any): the Winograd convs that load a channels-last input, as
  // hip-rocmlir-channels-last's winograd-load option ("off", "params",
  // "<channels>[:all]").
  std::string winogradLoad = "off";
  // HIPDNN_EP_WINOGRAD_LAYOUT_GATE (0 / 1): the Winograd-or-direct gate
  // reads the lists of the parameter set for the channels-last layout
  // instead of its channels-first list alone.
  bool winogradLayoutGate = false;
  // The layout and Winograd are both on: the parts above follow the
  // parameter set unless their variable is set.
  bool winogradLayout = false;
  // HIPDNN_EP_WINOGRAD_ODD_CLASS (0 / 1, default 0; a measurement override,
  // not part of the switch): a Winograd conv with an odd H or W whose input
  // and output stay channels-first runs the odd-class instance instead of
  // the general one (WinogradConvOp's odd_class).
  bool winogradOddClass = false;
  // HIPDNN_EP_ROCMLIR_CL_CARRIERS (a list of pad, resize, pool, view; "all";
  // 0): the ops that carry a channels-last tensor instead of ending the
  // chain; "view" is the absorbed nearest-upsample view of a reader.
  bool padCarrier = false;
  bool resizeCarrier = false;
  bool poolCarrier = false;
  bool commuteViews = false;
  // HIPDNN_EP_WINOGRAD_VIEW (a list of d2s, up2, linear; "all"; 0): the conv
  // inputs a Winograd kernel reads in place from the source of a view. d2s
  // (a DepthToSpace source stored channels-last) needs the layout; up2 (a
  // nearest 2x upsample) and linear (a resize that is not a repeat view
  // counts as a producer) do not. linear is not part of the switch: it has
  // no measurement yet.
  bool viewD2s = false;
  bool viewUp2 = false;
  bool viewLinear = false;
  // HIPDNN_EP_ROCMLIR_CONCAT_SPLIT (direct, all, 0): a conv that alone reads
  // a two-input channel concat runs as one conv per input; "direct" leaves
  // the convs the Winograd gate admits alone.
  std::string concatSplit;
  // HIPDNN_EP_ROCMLIR_CONV_FUSION (a list of add, sibling; "all"; 0): the
  // conv rewrites under the cost rule of the parameter set, which needs
  // fusion terms. add: the sum of two convs runs as one conv over the concat
  // of their inputs. sibling: a conv that several kernels read, or that a
  // concat copies, joins the merged group of the convs on its input.
  // With "force" in the list (a measurement override, not part of the
  // switch) they rewrite every site that qualifies by its form.
  bool convFusionAdd = false;
  bool convFusionSibling = false;
  bool convFusionForce = false;

  // hip-winograd-conv's view-read option.
  std::string viewReadKinds() const {
    std::string kinds;
    for (auto [on, name] : {std::pair<bool, const char *>{viewD2s, "d2s"},
                            {viewUp2, "up2"},
                            {viewLinear, "linear"}})
      if (on)
        kinds += (kinds.empty() ? "" : ",") + std::string(name);
    return kinds;
  }
  // The artifact target suffix: every part changes the module.
  std::string tag() const {
    std::string text;
    if (winogradStore)
      text += "+wnhwc";
    if (winogradOddClass)
      text += "+wodd";
    // The parameter set decides the gate and the load: its key and fit
    // name them. An override adds its own text.
    if (winogradLayout) {
      text += "+lp=" + layoutParams + "." + layoutParamsFit;
      if (!winogradLayoutGate)
        text += "+wgate=0";
      if (winogradLoad != "params") {
        std::string load = winogradLoad == "off" ? "0" : winogradLoad;
        std::replace(load.begin(), load.end(), ':', '.');
        text += "+wload=" + load;
      }
    }
    std::string carriers;
    for (auto [on, name] : {std::pair<bool, const char *>{padCarrier, "pad"},
                            {resizeCarrier, "resize"},
                            {poolCarrier, "pool"},
                            {commuteViews, "view"}})
      if (on)
        carriers += (carriers.empty() ? "" : ".") + std::string(name);
    if (!carriers.empty())
      text += "+clc=" + carriers;
    if (std::string kinds = viewReadKinds(); !kinds.empty()) {
      std::replace(kinds.begin(), kinds.end(), ',', '.');
      text += "+wview=" + kinds;
    }
    if (!concatSplit.empty())
      text += "+csplit=" + concatSplit;
    if (convFusionAdd || convFusionSibling)
      text += std::string("+cfuse=") + (convFusionAdd ? "a" : "") +
              (convFusionSibling ? "s" : "") + (convFusionForce ? "f" : "");
    return text;
  }
};

// The value of a list variable: whether `name` is in it ("1" and "all" name
// every kind).
bool listNames(llvm::StringRef list, llvm::StringRef name) {
  llvm::SmallVector<llvm::StringRef, 4> items;
  list.split(items, ',', -1, /*KeepEmpty=*/false);
  return llvm::any_of(items, [&](llvm::StringRef item) {
    item = item.trim();
    return item == "1" || item.equals_insensitive("all") ||
           item.equals_insensitive(name);
  });
}

bool isOffValue(llvm::StringRef value) {
  value = value.trim();
  return value.empty() || value == "0" || value.equals_insensitive("off") ||
         value.equals_insensitive("false") || value.equals_insensitive("no");
}

// \p layout: the channels-last layout is on. \p winograd: Winograd is on.
// \p params: the parameter set of the arch.
LayoutFeatures layoutFeatures(bool layout, bool winograd,
                              const mlir::hip::ConvLayoutParams &params) {
  LayoutFeatures features;
  std::string value;

  features.winogradStore = layout && winograd;
  if (hip_env_lookup("HIPDNN_EP_WINOGRAD_NHWC", value))
    features.winogradStore = layout && winograd && !isOffValue(value);

  features.winogradOddClass =
      winograd && hip_env_lookup("HIPDNN_EP_WINOGRAD_ODD_CLASS", value) &&
      !isOffValue(value);

  features.layoutParams = params.key;
  features.layoutParamsFit = params.fit;
  features.winogradLayout = layout && winograd;

  features.winogradLoad = features.winogradLayout ? "params" : "off";
  if (hip_env_lookup("HIPDNN_EP_WINOGRAD_NHWC_LOAD", value)) {
    auto [limit, producers] = llvm::StringRef(value).trim().split(':');
    limit = limit.trim();
    features.winogradLoad = "off";
    int64_t channels = 0;
    if (limit.equals_insensitive("default") || limit.equals_insensitive("on")) {
      if (features.winogradLayout)
        features.winogradLoad = "params";
    } else if (!limit.getAsInteger(10, channels) && channels > 0 &&
               features.winogradLayout) {
      features.winogradLoad = std::to_string(channels);
      if (producers.trim().equals_insensitive("all"))
        features.winogradLoad += ":all";
    }
  }

  features.winogradLayoutGate = features.winogradLayout;
  if (hip_env_lookup("HIPDNN_EP_WINOGRAD_LAYOUT_GATE", value))
    features.winogradLayoutGate = features.winogradLayout && !isOffValue(value);

  features.padCarrier = features.resizeCarrier = features.poolCarrier =
      features.commuteViews = layout;
  if (hip_env_lookup("HIPDNN_EP_ROCMLIR_CL_CARRIERS", value)) {
    features.padCarrier = layout && listNames(value, "pad");
    features.resizeCarrier = layout && listNames(value, "resize");
    features.poolCarrier = layout && listNames(value, "pool");
    features.commuteViews = layout && listNames(value, "view");
  }

  features.viewD2s = features.viewUp2 = layout && winograd;
  if (hip_env_lookup("HIPDNN_EP_WINOGRAD_VIEW", value)) {
    // The source of a d2s view read is stored channels-last.
    features.viewD2s =
        layout && winograd &&
        (listNames(value, "d2s") || listNames(value, "d2s_nhwc"));
    features.viewUp2 = winograd && listNames(value, "up2");
    features.viewLinear = winograd && listNames(value, "linear");
  }

  features.concatSplit = layout ? kConcatSplitDefault : "";
  if (hip_env_lookup("HIPDNN_EP_ROCMLIR_CONCAT_SPLIT", value)) {
    llvm::StringRef mode = llvm::StringRef(value).trim();
    features.concatSplit =
        isOffValue(mode) ? ""
        : mode.equals_insensitive("all") || mode.equals_insensitive("winograd")
            ? "all"
            : "direct";
  }

  features.convFusionAdd = features.convFusionSibling =
      layout && params.fusion.has_value();
  if (hip_env_lookup("HIPDNN_EP_ROCMLIR_CONV_FUSION", value)) {
    features.convFusionAdd = layout && params.fusion && listNames(value, "add");
    features.convFusionSibling =
        layout && params.fusion && listNames(value, "sibling");
    // "force" is not one of the kinds "all" names.
    llvm::SmallVector<llvm::StringRef, 4> items;
    llvm::StringRef(value).split(items, ',', -1, /*KeepEmpty=*/false);
    features.convFusionForce =
        (features.convFusionAdd || features.convFusionSibling) &&
        llvm::any_of(items, [](llvm::StringRef item) {
          return item.trim().equals_insensitive("force");
        });
  }
  return features;
}

bool winogradRequested(llvm::StringRef arch) {
  // Compare the processor only: ROCK_ARCH may carry target features
  // (gfx1151:xnack-).
  arch = arch.split(':').first;
  if (!mlir::hip::winogradKernelSupportsArch(arch))
    return false;
  if (hip_get_env("HIPDNN_EP_WINOGRAD").empty())
    return mlir::hip::findConvLayoutParams(arch).winogradDefaultOn;
  return hip_env_is_on("HIPDNN_EP_WINOGRAD");
}

#endif
} // namespace

RocMlirSettings
resolveRocMlirSettings(const std::optional<std::string> &rocmlirOption,
                       const std::optional<std::string> &autotuneOption) {
  // hip_get_env, not std::getenv: this code is linked into the static-CRT EP
  // DLL, which cannot see host-process env vars otherwise.
  RocMlirSettings settings;
  settings.enabled = hip_value_is_on(rocmlirOption ? *rocmlirOption
                                                   : hip_get_env(kRocMlirEnv));
  settings.autotuneFromOption = autotuneOption.has_value();
  settings.autotune =
      autotuneOption ? *autotuneOption : hip_get_env(kRocMlirAutotuneEnv);
  return settings;
}

std::string rocMlirArtifactTargetFor(const RocMlirSettings &settings,
                                     int64_t (*numCU)()) {
#ifdef ENABLE_ROCMLIRTRITON
  // Mirror the dispatch order in compileImpl: HIPDNN_EP_PIPELINE takes
  // precedence, so the rocMLIR arm (and its HSACO) is not reached under it.
  if (hip_get_env("HIPDNN_EP_PIPELINE").empty() &&
      rocMlirPipelineRequested(settings)) {
    std::string target = mlir::hip::resolveRocMlirArch();
    // Which perfConfig each kernel was tuned to is baked into the embedded
    // HSACO. Autotune runs unless HIP_ROCMLIR_SKIP_BENCHMARKING is set, so
    // the target string records the space. There is no +lut= suffix. An
    // artifact
    // built with another space must not be reused: the cache is keyed on the
    // graph alone.
    mlir::hip::AutotuneSpace space;
    const bool autotune =
        !target.empty() && mlir::hip::rocMlirAutotuneSpace(settings, space);
    if (autotune)
      target += std::string("+autotune=") + mlir::hip::autotuneSpaceName(space);
    // rock.num_cu changes tile grouping and which split-K variants exist, and
    // split-K variants enter only the full and exhaustive spaces, so an
    // artifact tuned for another CU count or split-K setting is not reused.
    if (int64_t cu = target.empty() ? 0 : numCU(); cu > 0)
      target += "+cu=" + std::to_string(cu);
    if (autotune && space != mlir::hip::AutotuneSpace::Quick &&
        mlir::hip::rocMlirSplitKTuningEnabled())
      target += "+splitk";
    // The same holds for the kernel plan: without standalone elementwise
    // kernels the leftover modules run as HIP ops, a different artifact.
    if (!target.empty() &&
        hip_env_is_on("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE"))
      target += "+no-standalone-ew";
    // And without attention kernels every hip.multi_head_attention runs on
    // the HIP runtime.
    // With them, HIPDNN_EP_ROCMLIR_FORCE_ATTENTION takes the kernels of the
    // attentions in pieces that the fusion would decline as unprofitable.
    // What it declines otherwise follows from the arch and the CU count
    // above.
    if (!target.empty() && hip_env_is_on("HIPDNN_EP_ROCMLIR_NO_ATTENTION"))
      target += "+no-attention";
    else if (!target.empty() &&
             hip_env_is_on("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION"))
      target += "+force-attention";
    // Winograd changes which convs run as rocMLIR kernels, so it is a
    // different artifact.
    if (!target.empty() && winogradRequested(mlir::hip::resolveRocMlirArch())) {
      target += "+winograd";
      // TEST ONLY: the per-shape gate override (WinogradConv.cpp) changes the
      // same choice, so each override text is its own artifact.
      std::string force = hip_get_env("HIPDNN_EP_WINOGRAD_FORCE");
      if (!force.empty())
        target += "+wforce:" + force;
    }
    // The channels-last layout changes kernel signatures and filters, so
    // each setting is its own artifact. Off adds nothing.
    if (!target.empty()) {
      const mlir::hip::RocMlirChannelsLastSetting channelsLast =
          channelsLastSetting(settings);
      if (channelsLast.minSpatial > 0) {
        target += std::string("+cl=") +
                  (!channelsLast.gated    ? "force"
                   : channelsLast.perEdge ? "edge"
                                          : "model") +
                  ":" + std::to_string(channelsLast.minSpatial);
        if (mlir::hip::parseRocMlirKyxcFilters(
                hip_get_env("HIPDNN_EP_ROCMLIR_KYXC"), channelsLast))
          target += "+kyxc";
      }
      // Its parts, and the ones that work without it.
      const std::string arch = mlir::hip::resolveRocMlirArch();
      target +=
          layoutFeatures(channelsLast.minSpatial > 0, winogradRequested(arch),
                         mlir::hip::findConvLayoutParams(arch))
              .tag();
    }
    return target;
  }
#else
  (void)settings;
  (void)numCU;
#endif
  return "";
}

std::string rocMlirArtifactTarget(const RocMlirSettings &settings) {
#ifdef ENABLE_ROCMLIRTRITON
  return rocMlirArtifactTargetFor(settings, &mlir::hip::resolveRocMlirNumCU);
#else
  return rocMlirArtifactTargetFor(settings, nullptr);
#endif
}

bool CompilerDriver::compile(llvm::StringRef input_mlir,
                             const std::string &output_path,
                             const mlir::hip::CompilationOptionsT &options,
                             std::string &error_message) {
  hip::compiler::registerAllPasses();
  // Run every statically-linked plugin's registration (idempotent across
  // compile() calls; no-op when none were selected). Plugin passes must land in
  // MLIR's pass registry BEFORE buildOnnxToHipPipeline / buildHipToLLVMPipeline
  // run, otherwise their slot lookups will silently miss.
  hip::compiler::dispatchPluginRegistrationsOnce();

  mlir::MLIRContext context;
  hip::compiler::loadAllDialects(context);
  mlir::registerLLVMDialectTranslation(context);

  COMPILER_DEBUG_LOG("[CompilerDriver::compile] Input size: "
                     << input_mlir.size() << " bytes\n");

  // Wrap input in a non-owning buffer (no copy) for MLIR's parser.
  auto memBuffer = llvm::MemoryBuffer::getMemBuffer(input_mlir, "", false);

  // SourceMgr provides source-location tracking for parser diagnostics.
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(memBuffer), llvm::SMLoc());

  auto t0 = timing_now();

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(sourceMgr, &context);

  if (hipdnn_ep_timing_enabled()) {
    llvm::errs() << "[CompilerDriver] MLIR parsing: "
                 << llvm::format("%.3f", elapsed_since(t0)) << "s\n";
  }

  if (!module) {
    error_message = "Failed to parse MLIR input";
    return false;
  }

  return compileImpl(*module, output_path, options, error_message);
}

bool CompilerDriver::compileFromModule(
    mlir::ModuleOp module, const std::string &output_path,
    const mlir::hip::CompilationOptionsT &options, std::string &error_message) {
  hip::compiler::registerAllPasses();
  hip::compiler::dispatchPluginRegistrationsOnce();
  return compileImpl(module, output_path, options, error_message);
}

bool CompilerDriver::validate(llvm::StringRef input_mlir,
                              std::string &error_message) {
  mlir::MLIRContext context;
  hip::compiler::loadAllDialects(context);

  auto memBuffer = llvm::MemoryBuffer::getMemBuffer(input_mlir, "", false);
  llvm::SourceMgr sourceMgr;
  sourceMgr.AddNewSourceBuffer(std::move(memBuffer), llvm::SMLoc());

  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceFile<mlir::ModuleOp>(sourceMgr, &context);

  if (!module) {
    error_message = "Failed to parse MLIR input";
    return false;
  }

  return true;
}

bool CompilerDriver::compileImpl(mlir::ModuleOp module,
                                 const std::string &output_path,
                                 const mlir::hip::CompilationOptionsT &options,
                                 std::string &error_message) {
  const bool timing = hipdnn_ep_timing_enabled();
  auto phaseStart = timing_now();
  auto totalStart = phaseStart;

  auto logPhase = [&](const char *name) {
    if (!timing)
      return;
    llvm::errs() << "[CompilerDriver] " << name << ": "
                 << llvm::format("%.3f", record_elapsed(phaseStart)) << "s\n";
  };

  if (timing)
    llvm::errs() << "[CompilerDriver] === Compilation phases ===\n";

  if (!runMLIRPasses(module, options, error_message))
    return false;
  logPhase("runMLIRPasses");

  llvm::LLVMContext llvmContext;
  auto llvmModule = translateToLLVMIR(module, llvmContext, error_message);
  if (!llvmModule)
    return false;
  logPhase("translateToLLVMIR");

  const bool native = (options.output_mode == mlir::hip::OutputMode::NATIVE);
  if (native && !hipdnn::nativeArtifactsEnabled()) {
    error_message = hipdnn::kNativeArtifactsDisabledMessage;
    return false;
  }

  // Native path merges runtime.bc at producer time so the .dll/.so is
  // self-contained (modulo dynamic imports). The bitcode path leaves
  // runtime.bc out and LlvmIrJit JIT-loads it separately in the EP, which
  // keeps the .bc artifact OS-portable.
  if (native) {
    if (!linkRuntime(llvmModule.get(), error_message))
      return false;
    logPhase("linkRuntime");
  }

  optimizeLLVMIR(llvmModule.get(), options.opt_level);
  logPhase("optimizeLLVMIR");

  if (!native) {
    if (!emitLlvmIr(llvmModule.get(), output_path, error_message))
      return false;
    logPhase("emitLlvmIr");
  } else {
    // output_path is the final .dll/.so (the EP passes an extension-less temp
    // path). Derive the intermediate object path next to it.
    std::string base_path = output_path;
    llvm::StringRef dll_ext = ".dll";
    if (llvm::StringRef(base_path).ends_with(dll_ext))
      base_path.resize(base_path.size() - dll_ext.size());
    std::string obj_path = base_path + ".obj";

    if (!compileToObject(llvmModule.get(), obj_path, error_message))
      return false;
    logPhase("compileToObject");

    // Symbols exported from the generated DLL:
    //   inference_init/compute/cleanup       — runtime entry points
    //   inference_get_metadata_json          — model metadata query
    //   test_hip_from_dll                    — diagnostic hook for hip-test
    //   hipdnn_ep_runtime_begin_compute      — per-Compute() cache invalidation
    //   hipdnn_ep_set_output_allocator       — EP installs the output allocator
    //                                          before inference_compute
    //   hipdnn_ep_runtime_flush_op_profile   — HIPDNN_EP_PERF per-op resolve +
    //                                          print hook (called by EP AFTER
    //                                          its wall_ms window closes so the
    //                                          resolve cost doesn't pollute
    //                                          TPS)
    //   hipdnn_ep_runtime_add_cpu_profile    — EP pushes its outer (whole-
    //                                          Compute) steady_clock total into
    //                                          the per-op table + trace for
    //                                          bubble detection (before flush).
    //                                          A perf-only hook, so its name is
    //                                          a plain literal here rather than
    //                                          an artifact_abi.h constant (same
    //                                          as test_hip_from_dll below).
    std::vector<std::string> export_symbols = {
        hipdnn::abi::kInferenceInit,
        hipdnn::abi::kInferenceCompute,
        hipdnn::abi::kInferenceCleanup,
        hipdnn::abi::kInferenceGetMetadataJson,
        "test_hip_from_dll",
        hipdnn::abi::kRuntimeBeginCompute,
        hipdnn::abi::kSetOutputAllocator,
        hipdnn::abi::kRuntimeFlushOpProfile,
        "hipdnn_ep_runtime_add_cpu_profile"};
    std::vector<std::string> libraries;
    std::vector<std::string> library_paths;
    discoverLibraries(libraries, library_paths);

    if (!linkToDLL(obj_path, output_path, libraries, library_paths,
                   export_symbols, error_message))
      return false;
    logPhase("linkToDLL");

    cleanupIntermediates(base_path);
  }

  if (timing) {
    llvm::errs() << "[CompilerDriver] total: "
                 << llvm::format("%.3f", elapsed_since(totalStart)) << "s\n";
  }
  return true;
}

bool CompilerDriver::runMLIRPasses(
    mlir::ModuleOp module, const mlir::hip::CompilationOptionsT &options,
    std::string &error_message) {
  mlir::PassManager pm(module.getContext());
  // Resolved once here and passed down, so the pipeline choice, the autotune
  // space and the LUT decision all see the same session values.
  const RocMlirSettings rocMlir = rocMlirSettingsFor(options);

  if (hipdnn_ep_timing_enabled())
    pm.enableTiming();

  if (options.verbose) {
    COMPILER_DEBUG_LOG("Running ONNX->HIP->LLVM->Interface passes\n");
  }

  // Pipeline composition override: a downstream may replace the built-in
  // ONNX->HIP->LLVM order via the HIPDNN_EP_PIPELINE env var. The value is
  // either a registered pipeline name or a textual `builtin.module(...)`
  // string; it composes from in-tree passes resolved out of MLIR's global
  // registry (populated by registerAllPasses() in compile()). A textual
  // pipeline of in-tree passes needs no shared MLIR. When the env var is unset
  // the built-in pipeline runs unchanged. The downstream then owns the
  // load-bearing ordering invariants and the required terminal stages; the
  // post-run check below hard-fails if the result lacks an inference_compute
  // entry point. See docs/design/plugin-interface.md, "Pipeline composition".
  //
  // hip_get_env (not std::getenv): this code may be linked into the static-CRT
  // EP DLL where std::getenv cannot see host-process env vars.
  std::string customPipeline = hip_get_env("HIPDNN_EP_PIPELINE");
  const bool overridePipeline = !customPipeline.empty();

  if (overridePipeline) {
    std::string parseErr;
    llvm::raw_string_ostream parseErrOS(parseErr);
    llvm::StringRef desc = llvm::StringRef(customPipeline).trim();
    // Strip a leading `builtin.module(...)` wrapper if present so the inner
    // list parses into the module-level PassManager; otherwise treat the value
    // as a registered pipeline name (or a bare inner list).
    mlir::LogicalResult parsed = mlir::failure();
    size_t paren = desc.find_first_of('(');
    if (paren != llvm::StringRef::npos &&
        desc.take_front(paren).rtrim() == "builtin.module" &&
        desc.consume_back(")")) {
      parsed =
          mlir::parsePassPipeline(desc.drop_front(paren + 1), pm, parseErrOS);
    } else {
      parsed = mlir::parsePassPipeline(desc, pm, parseErrOS);
    }
    if (mlir::failed(parsed)) {
      error_message = "HIPDNN_EP_PIPELINE: failed to parse pipeline '" +
                      customPipeline + "': " + parseErrOS.str();
      return false;
    }
    COMPILER_DEBUG_LOG("[CompilerDriver] HIPDNN_EP_PIPELINE set: built-in "
                       "pipeline overridden by a custom pipeline\n");
    // A custom pipeline replaces the built-in builders wholesale, and
    // requestPipelineSlot() injections only run inside those builders
    // (lib/Dialect/Hip/Transforms/Pipelines.cpp::addPluginPassesForSlot). So a
    // plugin's slot requests are NOT applied under an override. Warn once if
    // any are pending, so the interaction is not silent -- a custom pipeline
    // that wants a plugin pass must name it directly in HIPDNN_EP_PIPELINE.
    bool anySlotRequested = false;
    for (int slotIdx : llvm::seq_inclusive(
             0, static_cast<int>(
                    ::hip::compiler::PipelineSlot::AfterGenerateInterface))) {
      if (!::hip::compiler::pluginPassesForSlot(
               static_cast<::hip::compiler::PipelineSlot>(slotIdx))
               .empty()) {
        anySlotRequested = true;
        break;
      }
    }
    if (anySlotRequested) {
      llvm::errs()
          << "[plugin] WARNING: HIPDNN_EP_PIPELINE is set, so the "
             "built-in pipeline is bypassed and plugin requestPipelineSlot() "
             "injections do NOT run. Name the plugin pass directly in the "
             "HIPDNN_EP_PIPELINE string to run it under the override.\n";
    }
  } else if (rocMlirPipelineRequested(rocMlir)) {
#ifdef ENABLE_ROCMLIRTRITON
    // rocMLIR sits between the ONNX->HIP head and its tail: the rocMLIR fusion
    // needs tensor-level HIP IR, and each kernel's compiled binary has to be
    // embedded in its hip.rocmlir dispatch before the tail bufferizes that op
    // like any other DPS op. Embedding is not a pass, so the head runs here
    // on its own rather than through `pm`, which then carries the tail.
    //
    // Consequence worth knowing: HIPDNN_EP_IR_DUMP_PATH is attached to `pm`
    // below, so it captures the tail only. The head and the outlining are not
    // in that dump.
    mlir::hip::registerRocMlirDialects(*module.getContext());

    // HIPDNN_EP_ROCMLIR_DUMP_IR=hip|tosa: see RocMlirDump.
    const RocMlirDump dump = rocMlirDumpFromEnv();

    {
      mlir::PassManager headPm(module.getContext());
      mlir::hip::buildOnnxToHipPipelineHead(headPm);
      // rocMLIR convolutions run in proportion to their outputs, so here a
      // slice that steps over output positions also becomes the stride of
      // the convolution it reads (the shared head leaves the step).
      headPm.addNestedPass<mlir::func::FuncOp>(
          mlir::hip::createFoldSliceIntoConvPass());
      // rocMLIR has no transposed-convolution anchor, so split
      // conv_transpose into plain convolutions before anything tries to
      // outline a kernel around it.
      headPm.addNestedPass<mlir::func::FuncOp>(
          mlir::hip::createDecomposeConvTransposePass());
      headPm.addPass(mlir::createCanonicalizerPass());
      mlir::hip::FuseRocMlirAnchorPassOptions fuseOpts;
      fuseOpts.arch = mlir::hip::resolveRocMlirArch();
      std::vector<std::string> accelTypes = mlir::hip::getRocMlirGemmAccelTypes(
          *module.getContext(), fuseOpts.arch);
      fuseOpts.gemmGemmAccelTypes.assign(accelTypes.begin(), accelTypes.end());
      // HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE=1 runs every elementwise
      // module that no anchor takes as HIP ops, to compare the two paths.
      fuseOpts.standaloneElementwise =
          !hip_env_is_on("HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE");
      // HIPDNN_EP_ROCMLIR_NO_ATTENTION=1 keeps every hip.multi_head_attention
      // on the HIP runtime, to compare the two paths.
      fuseOpts.attention = !hip_env_is_on("HIPDNN_EP_ROCMLIR_NO_ATTENTION");
      // Every hip.multi_head_attention a kernel supports becomes one. Which
      // attentions in pieces become kernels is a choice by the target: the
      // compute units of the device and the last-level cache of the arch.
      // HIPDNN_EP_ROCMLIR_FORCE_ATTENTION=1 takes every attention in pieces
      // a kernel can take, to measure the choice.
      mlir::hip::FuseRocMlirAttentionPassOptions attentionOpts;
      attentionOpts.force = hip_env_is_on("HIPDNN_EP_ROCMLIR_FORCE_ATTENTION");
      attentionOpts.numCU = mlir::hip::resolveRocMlirNumCU();
      attentionOpts.cacheBytes =
          mlir::hip::getRocMlirLastLevelCacheBytes(fuseOpts.arch);
      // Autotuning skips the perfConfigs under which rocMLIR cannot pack an
      // i4 filter; the default perfConfig is one of them for f32.
      mlir::hip::AutotuneSpace int4Space;
      fuseOpts.int4Weights =
          mlir::hip::rocMlirAutotuneSpace(rocMlir, int4Space);
      if (mlir::failed(headPm.run(module))) {
        error_message = "ONNX->HIP passes before the rocMLIR fusion failed";
        return false;
      }
      dumpPreFusionIR(module, fuseOpts, attentionOpts);
      mlir::PassManager fusePm(module.getContext());
      // HIPDNN_EP_ROCMLIR_FUSION_REPORT=<file> appends one JSON line per
      // kernel, to compare the kernels of two fusion pipelines.
      // The gated fp16 3x3 convs run with the ahead-of-time Winograd
      // F(2x2, 3x3) kernels where the shape rule says they win
      // (HIPDNN_EP_WINOGRAD: unset = the arch's default, 0 = off); see
      // docs/design/winograd-conv.md. The shape rules are the clause lists
      // of the arch's parameter set.
      const bool winograd = winogradRequested(fuseOpts.arch);
      const mlir::hip::ConvLayoutParams &layoutParams =
          mlir::hip::findConvLayoutParams(fuseOpts.arch);
      const std::string fusionReportPath =
          hip_get_env("HIPDNN_EP_ROCMLIR_FUSION_REPORT");
      // HIPDNN_EP_ROCMLIR_CHANNELS_LAST (off unless set; see
      // parseRocMlirChannelsLastSetting) stores the tensors passed between
      // convolution kernels NHWC, for the element types the arch runs on
      // matrix cores. It is the one switch of the layout: its parts
      // (layoutFeatures) follow it. "auto" keeps a tensor NHWC only when its
      // producer and its readers then have tuned problem-cache rows; that
      // gate needs the tables the autotuner will read, so the gated layout
      // is off (NCHW) when there are none: no autotune, or a tuning type,
      // which does not read tables for hits.
      mlir::hip::RocMlirChannelsLastSetting channelsLast =
          channelsLastSetting(rocMlir);
      const LayoutFeatures features =
          layoutFeatures(channelsLast.minSpatial > 0, winograd, layoutParams);
      mlir::hip::RocMlirFusionExtraOptions extraOpts;
      extraOpts.winogradViewRead = features.viewReadKinds();
      extraOpts.winogradViewMinSpatial = channelsLast.minSpatial;
      extraOpts.concatSplit = features.concatSplit;
      extraOpts.convFusionAdd = features.convFusionAdd;
      extraOpts.convFusionSibling = features.convFusionSibling;
      extraOpts.convFusionForce = features.convFusionForce;
      extraOpts.layoutParams = features.layoutParams;
      extraOpts.winogradChannelsLastGate = features.winogradLayoutGate;
      extraOpts.verbose = hip_env_is_on("HIPDNN_EP_ROCMLIR_VERBOSE");
      // KYXC filters: the constant filter of each conv that reads an NHWC
      // tensor is passed OHWI, so rocMLIR loads it in the NHWC input's K order
      // (y, x, c). On with the layout (the gate keeps a reader's OIHW filter
      // when its KYXC key has no row); HIPDNN_EP_ROCMLIR_KYXC=0 turns it off.
      // The weights are ORT initializers still live during this compile.
      mlir::hip::RocMlirChannelsLastOptions layoutOptions;
      layoutOptions.kyxcFilters = mlir::hip::parseRocMlirKyxcFilters(
          hip_get_env("HIPDNN_EP_ROCMLIR_KYXC"), channelsLast);
      layoutOptions.memorySources = true;
      layoutOptions.accelTypes.assign(accelTypes.begin(), accelTypes.end());
      layoutOptions.winogradStore = features.winogradStore;
      layoutOptions.winogradLoad =
          mlir::hip::winogradLoadRule(layoutParams, features.winogradLoad);
      layoutOptions.winogradViewLoad = features.viewD2s;
      layoutOptions.padCarrier = features.padCarrier;
      layoutOptions.resizeCarrier = features.resizeCarrier;
      layoutOptions.commuteViews = features.commuteViews;
      layoutOptions.poolCarrier = features.poolCarrier;
      layoutOptions.verbose = extraOpts.verbose;
      if (channelsLast.gated && channelsLast.minSpatial > 0) {
        const std::string arch = fuseOpts.arch;
        const bool verbose = hip_env_is_on("HIPDNN_EP_ROCMLIR_VERBOSE");
        const mlir::hip::ProblemCacheRwSetting cacheSetting =
            mlir::hip::resolveProblemCacheRw(arch,
                                             mlir::hip::problemCacheRwEnv());
        std::function<bool(llvm::StringRef)> hasRow =
            mlir::hip::rocMlirProblemCacheRowLookup(arch, cacheSetting.path);
        mlir::hip::RocMlirChannelsLastGateResult gate;
        if (mlir::failed(mlir::hip::runRocMlirFusionWithChannelsLastGate(
                module, fuseOpts, fusionReportPath, winograd, attentionOpts,
                channelsLast.minSpatial, arch, mlir::hip::resolveRocMlirNumCU(),
                hasRow, verbose, channelsLast.perEdge, gate, layoutOptions,
                extraOpts))) {
          error_message = "rocMLIR fusion passes failed";
          return false;
        }
        const char *decision = gate.edgesKept == 0            ? "nchw"
                               : gate.edgesKept == gate.edges ? "nhwc"
                                                              : "mixed";
        if (verbose) {
          llvm::errs() << "[CompilerDriver] channels-last gate ("
                       << (channelsLast.perEdge ? "per edge" : "per model")
                       << "): " << decision << ", " << gate.edgesKept << " of "
                       << gate.edges << " edges NHWC, " << gate.changedKernels
                       << " kernels changed, " << gate.keysWithoutRows.size()
                       << " of " << gate.keysChecked << " keys without a row, "
                       << gate.rounds << " rounds ("
                       << llvm::format("%.1f", gate.gateMs) << " ms; finish "
                       << llvm::format("%.1f", gate.finishMs) << " ms, lookup "
                       << llvm::format("%.1f", gate.lookupMs) << " ms)\n";
          for (const mlir::hip::RocMlirChannelsLastKernelKey &lookup :
               gate.lookups)
            llvm::errs() << "[CompilerDriver]   "
                         << (lookup.hasRow ? "row:    " : "no row: ")
                         << lookup.kernel << ": " << lookup.key << "\n";
          for (const std::string &edge : gate.keptEdges)
            llvm::errs() << "[CompilerDriver]   NHWC edge: " << edge << "\n";
          for (const std::string &kernel : gate.kyxcKernels)
            llvm::errs() << "[CompilerDriver]   KYXC filter: " << kernel
                         << "\n";
          for (const std::string &kernel : gate.oihwFallbacks)
            llvm::errs() << "[CompilerDriver]   KYXC no row, OIHW filter: "
                         << kernel << "\n";
        }
        if (!fusionReportPath.empty()) {
          std::error_code error;
          std::unique_ptr<llvm::raw_fd_ostream> file;
          if (fusionReportPath != "-")
            file = std::make_unique<llvm::raw_fd_ostream>(
                fusionReportPath, error, llvm::sys::fs::OF_Append);
          if (!error)
            (file ? *file : llvm::errs())
                << llvm::json::Value(llvm::json::Object{
                       {"kind", "layout"},
                       {"name", "channels_last"},
                       {"mode", channelsLast.perEdge ? "edge" : "model"},
                       {"decision", decision},
                       {"edges", static_cast<int64_t>(gate.edges)},
                       {"kept", static_cast<int64_t>(gate.edgesKept)},
                       {"changed", static_cast<int64_t>(gate.changedKernels)},
                       {"checked", static_cast<int64_t>(gate.keysChecked)},
                       {"missing",
                        static_cast<int64_t>(gate.keysWithoutRows.size())},
                       {"rounds", static_cast<int64_t>(gate.rounds)},
                       {"gate_ms", gate.gateMs},
                       {"nhwc_edges", llvm::json::Array(gate.keptEdges)},
                       {"kyxc", layoutOptions.kyxcFilters},
                       {"kyxc_kernels", llvm::json::Array(gate.kyxcKernels)},
                       {"oihw_fallbacks",
                        llvm::json::Array(gate.oihwFallbacks)},
                       {"keys_without_rows",
                        llvm::json::Array(gate.keysWithoutRows)}})
                << "\n";
        }
        mlir::hip::addRocMlirFusionReportPass(fusePm, fusionReportPath);
      } else {
        mlir::hip::RocMlirChannelsLastPassOptions channelsLastPass;
        channelsLastPass.minSpatial = channelsLast.minSpatial;
        channelsLastPass.kyxc = layoutOptions.kyxcFilters;
        channelsLastPass.memorySources = true;
        channelsLastPass.accelTypes.assign(accelTypes.begin(),
                                           accelTypes.end());
        channelsLastPass.winogradStore = layoutOptions.winogradStore;
        channelsLastPass.padCarrier = layoutOptions.padCarrier;
        channelsLastPass.layoutParams = features.layoutParams;
        channelsLastPass.winogradLoad = features.winogradLoad;
        channelsLastPass.winogradViewLoad = layoutOptions.winogradViewLoad;
        channelsLastPass.resizeCarrier = layoutOptions.resizeCarrier;
        channelsLastPass.poolCarrier = layoutOptions.poolCarrier;
        channelsLastPass.commuteViews = layoutOptions.commuteViews;
        channelsLastPass.verbose = layoutOptions.verbose;
        mlir::hip::addRocMlirFusionPasses(fusePm, fuseOpts, fusionReportPath,
                                          winograd, attentionOpts,
                                          channelsLastPass, extraOpts);
      }
      if (mlir::failed(fusePm.run(module))) {
        error_message = "rocMLIR fusion passes failed";
        return false;
      }
      // The rule picks each conv's instance; the pick is part of the
      // artifact (its key carries +winograd).
      if (winograd)
        mlir::hip::assignWinogradConfigs(
            module, layoutParams, features.winogradOddClass,
            hip_env_is_on("HIPDNN_EP_ROCMLIR_VERBOSE") ? &llvm::errs()
                                                       : nullptr);
      // HIPDNN_EP_ROCMLIR_DUMP_IR=hip: the hip MLIR after the ONNX->HIP head
      // and the rocMLIR fusion, as --dump-hip writes it.
      if (dump.kind == RocMlirDump::Kind::Hip)
        dumpModuleText(module, "hip", dump.path);
      // HIPDNN_EP_ROCMLIR_DUMP_IR=tosa: the hip->tosa conversion of the whole
      // module, as --dump-tosa writes it. It clones the entire model, which
      // the compile path below never does, so it is debug-only cost.
      if (dump.kind == RocMlirDump::Kind::Tosa) {
        mlir::OwningOpRef<mlir::ModuleOp> tosaModule =
            mlir::hip::buildRocMlirTosaClone(module);
        if (tosaModule)
          dumpModuleText(*tosaModule, "tosa", dump.path);
        else
          llvm::errs() << "[CompilerDriver] hip->tosa conversion failed; no "
                          "TOSA dump written to "
                       << dump.path << "\n";
      }
    }

    mlir::hip::RocMlirEmbedOptions embedOpts;
    embedOpts.arch = mlir::hip::resolveRocMlirArch();
    embedOpts.numCU = mlir::hip::resolveRocMlirNumCU();
    if (hip_env_is_on("HIPDNN_EP_ROCMLIR_VERBOSE")) {
      embedOpts.log = &llvm::errs();
      embedOpts.logPrefix = "[CompilerDriver/rocmlir]";
    }
    embedOpts.strict = !hip_get_env("HIPDNN_EP_STRICT").empty();
    std::string fusionReport = hip_get_env("HIPDNN_EP_ROCMLIR_FUSION_REPORT");
    auto reportHipPath = [&](llvm::StringRef kernel, llvm::StringRef reason) {
      std::error_code error;
      std::unique_ptr<llvm::raw_fd_ostream> file;
      if (fusionReport != "-")
        file = std::make_unique<llvm::raw_fd_ostream>(fusionReport, error,
                                                      llvm::sys::fs::OF_Append);
      if (error)
        return;
      llvm::raw_ostream &os = file ? *file : llvm::errs();
      os << llvm::json::Value(llvm::json::Object{
                {"kind", "fallback"}, {"name", kernel}, {"reason", reason}})
         << "\n";
    };
    if (!fusionReport.empty())
      embedOpts.onHipPath = reportHipPath;

    // On unless HIP_ROCMLIR_SKIP_BENCHMARKING is set. Without a usable
    // device the embed would fall back to position 0 of the tuning space,
    // which rocMLIR picks for applicability rather than speed, so that case
    // fails the compile. Declared in this scope because embedOpts only holds
    // function_refs into it.
    std::optional<mlir::hip::RocMlirAutotuner> autotuner;
    mlir::hip::AutotuneSpace autotuneSpace;
    // HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW, on by default; see
    // hip/Compiler/RocMlir/RocMlirProblemCache.h.
    const mlir::hip::ProblemCacheRwSetting problemCacheSetting =
        mlir::hip::resolveProblemCacheRw(embedOpts.arch,
                                         mlir::hip::problemCacheRwEnv());
    const std::string &problemCacheRw = problemCacheSetting.path;
    bool updateProblemCache = !problemCacheRw.empty();
    // A value that is not an on or off word enables the cache, with a warning.
    if (!problemCacheSetting.warning.empty())
      llvm::errs() << "[CompilerDriver] " << problemCacheSetting.warning
                   << "\n";
    if (mlir::hip::rocMlirAutotuneSpace(rocMlir, autotuneSpace)) {
      mlir::hip::AutotuneOptions autotuneOpts;
      autotuneOpts.space = autotuneSpace;
      mlir::hip::rocMlirAutotuneBenchmarkFromEnv(autotuneOpts.benchmark);
      // HIPDNN_EP_ROCMLIR_NEAREST_CONFIG: borrow a neighbour's tile on a
      // problem-cache miss. Off unless set, so a table answers only for the
      // exact problems it holds.
      autotuneOpts.nearestConfig = mlir::hip::rocMlirNearestConfigFromEnv();
      autotuneOpts.log = embedOpts.log;
      autotuneOpts.logPrefix = "[CompilerDriver/rocmlir-autotune]";
      // HIPDNN_EP_ROCMLIR_VERBOSE also turns on the per-candidate lines, one
      // per config per kernel, which hip-rocmlir-compiler --verbose prints.
      autotuneOpts.verbose = embedOpts.log != nullptr;
      // HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW: the provider's counterpart of
      // hip-rocmlir-compiler --enable-problem-cache-rw. On unless set to 0,
      // false, off or no, with a generated per-arch file reused by every later
      // run. Any other value, an empty one included, leaves it on with a
      // warning. The switch does not take a file name. The file is
      // read as the external problem cache, and this compile's benchmarked
      // winners are merged back into it once the kernels are embedded. When
      // it is off problemCachePath stays empty. Lookup order: shipped LUT,
      // this session's winners, the file, then the search. When
      // rocmlir_autotune / HIPDNN_EP_ROCMLIR_AUTOTUNE names a space the
      // shipped LUT and the file are not read for hits: the search runs and
      // its winners overwrite the file's rows for those problems.
      if (!problemCacheRw.empty()) {
        autotuneOpts.problemCachePath = problemCacheRw;
        autotuneOpts.problemCacheRewrite = true;
      }
      autotuneOpts.tuningTypeProvided =
          mlir::hip::rocMlirTuningTypeProvided(rocMlir);
      autotuner.emplace(embedOpts.arch, autotuneOpts);
      // Refuse rather than fall back to the default perfConfig. By this point
      // rocMlirArtifactTarget(settings) has already stamped +autotune=<space>
      // into the metadata, so continuing would label an untuned artifact as
      // tuned -- and carrying it to a machine with a working runtime would then
      // pass the cache check and reuse position 0 for good. Unusable means no
      // HIP runtime or no visible device, which the autotuner has already
      // described on the log.
      if (!autotuner->isUsable()) {
        error_message = "rocMLIR autotune could not reach a HIP device; set "
                        "HIP_ROCMLIR_SKIP_BENCHMARKING=1 to compile with the "
                        "default perfConfig";
        return false;
      }
      // Before the compile, so a file the rewrite would refuse is found now.
      // As with every update failure here, it does not fail the compile: the
      // file is not used and not updated.
      std::string cacheError;
      if (!problemCacheRw.empty() &&
          !autotuner->checkProblemCacheFile(cacheError)) {
        llvm::errs() << "[CompilerDriver] "
                     << mlir::hip::problemCacheRwBadFileMessage(cacheError)
                     << "\n";
        updateProblemCache = false;
      }
      autotuner->installInto(embedOpts);
    }
    if (!autotuner && problemCacheSetting.requested && !problemCacheRw.empty())
      llvm::errs() << "[CompilerDriver] "
                   << mlir::hip::problemCacheRwAutotuneOffMessage(
                          problemCacheRw)
                   << "\n";

    const bool embedOk =
        mlir::hip::compileAndEmbedRocMlirKernels(module, embedOpts).succeeded();
    // HIPDNN_EP_ROCMLIR_VERBOSE: where the autotune time went, as
    // hip-rocmlir-compiler prints it at exit. Printed whether or not the embed
    // succeeded, since a slow failed compile is the one most worth reading.
    // Only the two times the autotuner measures are printed; the HIP-to-LLVM
    // lowering runs later in the tail and is not timed here.
    if (autotuner && embedOpts.log) {
      const mlir::hip::AutotunePhaseTimes &times = autotuner->phaseTimes();
      *embedOpts.log << "[CompilerDriver/rocmlir-autotune] perfConfig compile "
                        "wall: "
                     << llvm::format("%.1f", times.perfConfigCompileMs)
                     << " ms, benchmark: "
                     << llvm::format("%.1f", times.benchmarkMs) << " ms\n";
    }
    if (!embedOk) {
      error_message = "rocMLIR kernel compilation failed";
      return false;
    }

    // HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW (on by default): merge the winners
    // this compile benchmarked into the file, after a successful embed so a
    // failed compile adds nothing. The file is one table across compiles, so
    // unlike the dumps it is not numbered. A failure to update it is reported
    // and does not fail the compile, as with the dumps.
    if (autotuner && updateProblemCache && !autotuner->updateProblemCacheFile())
      llvm::errs() << "[CompilerDriver] "
                   << mlir::hip::problemCacheRwUpdateFailedMessage(
                          problemCacheRw)
                   << "\n";

    mlir::hip::OnnxToHipPipelineOptions tailOpts;
    tailOpts.externalizeMinNumElements =
        mlir::hip::kDefaultExternalizeMinNumElements;
    tailOpts.skipConstantData = options.skip_constant_data;
    tailOpts.qmoeExpertOffload = options.qmoe_expert_offload;
    mlir::hip::buildOnnxToHipPipelineTail(pm, tailOpts, fileSystem_);

    mlir::hip::HipToLLVMPipelineOptions rocMlirLlvmOpts;
    rocMlirLlvmOpts.constantsFile = options.constants_file;
    mlir::hip::buildHipToLLVMPipeline(pm, rocMlirLlvmOpts);

    COMPILER_DEBUG_LOG("[CompilerDriver] HIPDNN_EP_ROCMLIR set\n");
#endif
#ifdef HIPDNN_EP_BUILD_GGML
  } else if (module->hasAttr("ggml.schema")) {
    // A ggml graph (a ggml backend's split): the ggml-to-hip pipeline, for
    // the graphs of the schema the frontend emits.
    constexpr llvm::StringLiteral ggmlSchema = "hip-ggml-graph-v1";
    auto schema = module->getAttrOfType<mlir::StringAttr>("ggml.schema");
    if (!schema || schema.getValue() != ggmlSchema) {
      error_message = "the ggml-to-hip pipeline requires ggml.schema = \"" +
                      ggmlSchema.str() + "\"";
      return false;
    }
    mlir::hip::OnnxToHipPipelineOptions ggmlOpts;
    ggmlOpts.externalizeMinNumElements =
        mlir::hip::kDefaultExternalizeMinNumElements;
    ggmlOpts.skipConstantData = options.skip_constant_data;
    ggmlOpts.qmoeExpertOffload = options.qmoe_expert_offload;
    mlir::hip::buildGgmlToHipPipeline(pm, ggmlOpts, fileSystem_);

    mlir::hip::HipToLLVMPipelineOptions hipToLlvmOpts;
    hipToLlvmOpts.constantsFile = options.constants_file;
    mlir::hip::buildHipToLLVMPipeline(pm, hipToLlvmOpts);
#endif
  } else {
    mlir::hip::OnnxToHipPipelineOptions onnxToHipOpts;
    onnxToHipOpts.externalizeMinNumElements =
        mlir::hip::kDefaultExternalizeMinNumElements;
    onnxToHipOpts.skipConstantData = options.skip_constant_data;
    onnxToHipOpts.qmoeExpertOffload = options.qmoe_expert_offload;

    mlir::hip::buildOnnxToHipPipeline(pm, onnxToHipOpts, fileSystem_);

    mlir::hip::HipToLLVMPipelineOptions hipToLlvmOpts;
    hipToLlvmOpts.constantsFile = options.constants_file;
    mlir::hip::buildHipToLLVMPipeline(pm, hipToLlvmOpts);
  }

  std::unique_ptr<llvm::raw_fd_ostream> irDumpStream;
  // hip_get_env, not std::getenv: this code may be linked into the static-CRT
  // EP DLL where std::getenv cannot see host-process env vars.
  std::string dumpPath = hip_get_env("HIPDNN_EP_IR_DUMP_PATH");
  if (!dumpPath.empty()) {
    // ORT can invoke the EP compiler multiple times per session (shape sub-
    // graphs, prefill specialization, decode specialization). A single sink
    // file gets overwritten on each call, masking divergence between
    // invocations. Insert a process-wide monotonic counter so each compile
    // dumps to its own file. The counter is inserted BEFORE the extension so
    // editors / file viewers still recognize the result as MLIR:
    //   /tmp/ir.mlir -> /tmp/ir.0.mlir, /tmp/ir.1.mlir, ...
    //   /tmp/ir      -> /tmp/ir.0,      /tmp/ir.1,      ...    (extensionless)
    // When HIPDNN_EP_IR_DUMP_SINGLE=1 the legacy single-file behaviour is
    // restored (no counter, output overwritten across compiles).
    static std::atomic<unsigned> sCompileSeq{0};
    std::string finalPath = dumpPath;
    if (hip_get_env("HIPDNN_EP_IR_DUMP_SINGLE").empty()) {
      // llvm::sys::path::extension/stem are path-separator aware, so
      // dots inside parent directory names (e.g. ".cache/ir") don't get
      // mistaken for an extension.
      llvm::StringRef pathRef(dumpPath);
      llvm::StringRef ext = llvm::sys::path::extension(pathRef);
      llvm::StringRef stem = pathRef.drop_back(static_cast<size_t>(ext.size()));
      std::string counter = "." + std::to_string(sCompileSeq.fetch_add(1));
      finalPath = (llvm::Twine(stem) + counter + ext).str();
    }
    // HIPDNN_EP_IR_DUMP_AFTER_ONLY=1 suppresses the per-pass "before" dump.
    // Combined with printAfterOnlyOnChange=true (always on), this leaves a
    // dump that contains only the IR after passes that actually changed
    // something -- typically halves the file size on a full pipeline run
    // while keeping every meaningful transformation visible.
    bool afterOnly = !hip_get_env("HIPDNN_EP_IR_DUMP_AFTER_ONLY").empty();
    auto shouldPrintBefore = [afterOnly](mlir::Pass *, mlir::Operation *) {
      return !afterOnly;
    };
    auto shouldPrintAfter = [](mlir::Pass *, mlir::Operation *) {
      return true;
    };
    // HIPDNN_EP_IR_DUMP_TREE=1 splits the dump into one .mlir file per pass
    // under finalPath as a DIRECTORY (vs. a single concatenated file). Per-
    // pass files are typically <1 MB even on a full LLM pipeline -- editable
    // in any editor, unlike the multi-MB monolithic dump. Files are named
    // `<idx>_<pass-name>.mlir` under `<finalPath>/<op>_<symbol>/`. See MLIR's
    // PassManager::enableIRPrintingToFileTree for the tree layout.
    bool treeMode = !hip_get_env("HIPDNN_EP_IR_DUMP_TREE").empty();
    if (treeMode) {
      module.getContext()->disableMultithreading();
      pm.enableIRPrintingToFileTree(shouldPrintBefore, shouldPrintAfter,
                                    /*printModuleScope=*/true,
                                    /*printAfterOnlyOnChange=*/true,
                                    /*printAfterOnlyOnFailure=*/false,
                                    /*printTreeDir=*/finalPath);
    } else {
      std::error_code ec;
      irDumpStream = std::make_unique<llvm::raw_fd_ostream>(finalPath, ec);
      if (!ec) {
        module.getContext()->disableMultithreading();
        pm.enableIRPrinting(shouldPrintBefore, shouldPrintAfter,
                            /*printModuleScope=*/true,
                            /*printAfterOnlyOnChange=*/true,
                            /*printAfterOnlyOnFailure=*/false, *irDumpStream);
      } else {
        llvm::errs() << "[CompilerDriver] Failed to open IR dump file: "
                     << dumpPath << ": " << ec.message() << "\n";
      }
    }
  }

  if (mlir::failed(pm.run(module))) {
    error_message = "MLIR pass pipeline failed";
    if (options.verbose) {
      llvm::errs() << "\n=== Failed Module IR ===\n";
      module.print(llvm::errs());
      llvm::errs() << "\n========================\n";
    }
    // Strict mode (opt-in): when HIPDNN_EP_STRICT=1 is set, abort so the
    // cpptrace SIGABRT handler prints a backtrace pinpointing the failing
    // pass. Use this when verifying that a model is fully offloaded — any
    // graph MorphiZenEP claims but cannot compile is a regression, and
    // catching it as a crash beats silent CPU fallback masking the bug
    // (e.g. accuracy tests passing cosine=1.0 because they compare CPU vs
    // CPU). Default behaviour returns false so ORT's CPU fallback handles
    // the graph normally — required for multi-session pipelines where
    // MorphiZenEP is registered only for HipDataTransferImpl visibility
    // (e.g. multi-stage VLM pipelines where embedding / vision sub-sessions
    // are intentionally not claimed by the EP).
    if (!hip_get_env("HIPDNN_EP_STRICT").empty()) {
      llvm::errs() << "[CompilerDriver] aborting on pass failure "
                      "(HIPDNN_EP_STRICT=1).\n";
      std::abort();
    }
    return false;
  }

  // Guardrail for the HIPDNN_EP_PIPELINE override: a custom pipeline that drops
  // generate-interface (or otherwise fails to emit the C-ABI entry point)
  // produces a module the rest of the EP cannot consume. Fail loudly here
  // rather than later with a cryptic missing-symbol error at link/load. Only
  // checked in override mode; the built-in pipeline always emits it.
  if (overridePipeline &&
      !module.lookupSymbol(hipdnn::abi::kInferenceCompute)) {
    error_message =
        std::string("HIPDNN_EP_PIPELINE: the custom pipeline did not produce "
                    "an '") +
        hipdnn::abi::kInferenceCompute +
        "' entry point (did it omit generate-interface?)";
    return false;
  }

  if (options.verbose)
    COMPILER_DEBUG_LOG("MLIR passes completed\n\n");

  return true;
}

std::unique_ptr<llvm::Module>
CompilerDriver::translateToLLVMIR(mlir::ModuleOp module,
                                  llvm::LLVMContext &llvmContext,
                                  std::string &error_message) {
  hipdnn::LLVMBackend backend;
  auto llvmModule = backend.translateMLIRtoLLVMIR(module, llvmContext);

  if (!llvmModule) {
    error_message = "Failed to translate MLIR to LLVM IR";
  }

  return llvmModule;
}

void CompilerDriver::optimizeLLVMIR(llvm::Module *llvmModule, int optLevel) {
  hipdnn::LLVMBackend backend;
  backend.optimizeLLVMIR(llvmModule, optLevel);
}

bool CompilerDriver::emitLlvmIr(llvm::Module *llvmModule,
                                const std::string &outputPath,
                                std::string &error_message) {
  hipdnn::LLVMBackend backend;
  if (!backend.emitLlvmIr(llvmModule, outputPath)) {
    error_message = "Failed to emit LLVM bitcode";
    return false;
  }
  return true;
}

// ---- Native backend helpers ------------------------------------------------

bool CompilerDriver::linkRuntime(llvm::Module *llvmModule,
                                 std::string &error_message) {
  hipdnn::LLVMBackend backend;
  if (!backend.linkRuntimeModule(llvmModule)) {
    error_message = "Failed to link runtime module";
    return false;
  }
  return true;
}

bool CompilerDriver::compileToObject(llvm::Module *llvmModule,
                                     const std::string &outputPath,
                                     std::string &error_message) {
  hipdnn::LLVMBackend backend;
  if (!backend.compileToObjectFile(llvmModule, outputPath)) {
    error_message = "Failed to compile to object file";
    return false;
  }
  return true;
}

bool CompilerDriver::linkToDLL(const std::string &objPath,
                               const std::string &dllPath,
                               const std::vector<std::string> &libraries,
                               const std::vector<std::string> &library_paths,
                               const std::vector<std::string> &export_symbols,
                               std::string &error_message) {
#if !HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS
  (void)objPath;
  (void)dllPath;
  (void)libraries;
  (void)library_paths;
  (void)export_symbols;
  error_message = hipdnn::kNativeArtifactsDisabledMessage;
  return false;
#else
  hipdnn::DLLLinker linker;
  if (!linker.linkDLL(objPath, dllPath, libraries, library_paths,
                      export_symbols)) {
    error_message = "Failed to link DLL";
    return false;
  }
  return true;
#endif
}

void CompilerDriver::discoverInTreeLibraries(
    std::vector<std::string> &libraries,
    std::vector<std::string> &library_paths) {
  // Current-stream accessor (lib/Runtime/tls_stream.cpp). runtime.bc references
  // hipdnn_ep_get/set_current_stream but no longer defines them (the storage is
  // native, kept out of the JIT'd bitcode), so every native model DLL must link
  // its own copy. Independent of THEROCK_DIST.
#if defined(HIPDNN_EP_TLS_LIB_DIR) && defined(HIPDNN_EP_TLS_LIB_NAME)
  library_paths.push_back(HIPDNN_EP_TLS_LIB_DIR);
  libraries.push_back(HIPDNN_EP_TLS_LIB_NAME);
  COMPILER_DEBUG_LOG("  Current-stream accessor lib: "
                     << HIPDNN_EP_TLS_LIB_NAME << " from "
                     << HIPDNN_EP_TLS_LIB_DIR << "\n");
#endif

  // hip_get_env, not std::getenv: this code runs inside the static-CRT EP DLL
  // when invoked from the EP. std::getenv there has its own (empty) CRT env
  // table and silently returned NULL, leaving library_paths empty — lld then
  // failed with "could not open 'amdhip64.lib'" and the EP fell back to CPU.
  std::string dist = hip_get_env("THEROCK_DIST");
  if (dist.empty())
    return;

  std::string lib_dir = dist + "/lib";
  library_paths.push_back(lib_dir);
  COMPILER_DEBUG_LOG("THEROCK_DIST detected: " << dist << "\n");
  COMPILER_DEBUG_LOG("  Adding library path: " << lib_dir << "\n");

  if (!llvm::sys::fs::exists(lib_dir + "/amdhip64.lib") &&
      llvm::sys::fs::exists(lib_dir + "/amdhip64_7.lib")) {
    libraries.push_back("amdhip64_7");
  } else {
    libraries.push_back("amdhip64");
  }

  // Skip -lhipblaslt when the vendor BLAS backend is disabled; the runtime's
  // vendor wrappers are then error-returning stubs that reference no hipBLASLt
  // symbols, so a model links without this library.
#ifndef HIPDNN_EP_DISABLE_VENDOR_BLAS
  // hipblaslt ships as .lib (Windows), .dll.a (cross-compiled), or
  // .so (native Linux). Bare name "hipblaslt" lets the linker resolve via
  // -L<lib_dir> to libhipblaslt.so on Linux.
  std::string hipblaslt_lib = lib_dir + "/hipblaslt.lib";
  std::string hipblaslt_dll_a = lib_dir + "/libhipblaslt.dll.a";
  std::string hipblaslt_so = lib_dir + "/libhipblaslt.so";
  if (llvm::sys::fs::exists(hipblaslt_lib))
    libraries.push_back("hipblaslt");
  else if (llvm::sys::fs::exists(hipblaslt_dll_a))
    libraries.push_back(hipblaslt_dll_a);
  else if (llvm::sys::fs::exists(hipblaslt_so))
    libraries.push_back("hipblaslt");
  else
    COMPILER_DEBUG_LOG("  WARNING: hipblaslt import library not found\n");
#endif // HIPDNN_EP_DISABLE_VENDOR_BLAS

  // Custom kernels: per-arch shared library (custom_kernels_<arch>.{dll,so}).
  // The native model DLL imports the hip_* launcher symbols from it; the EP
  // installs the matching arch variant side-by-side. The launcher symbols are
  // identical across arches (only the embedded fatbin differs), so the import
  // binds to the arch the build/EP ships.
  //
  // Library directory:   env HIP_CUSTOM_KERNELS_DIR  -> CMake HIPDNN_CK_LIB_DIR
  // Arch:                env HIP_CUSTOM_KERNELS_ARCH  -> CMake
  // HIPDNN_CK_DEFAULT_ARCH
  {
    std::string ck_dir = hip_get_env("HIP_CUSTOM_KERNELS_DIR");
#ifdef HIPDNN_CK_LIB_DIR
    if (ck_dir.empty())
      ck_dir = HIPDNN_CK_LIB_DIR;
#endif
    if (!ck_dir.empty())
      library_paths.push_back(ck_dir);

    std::string ck_arch = hip_get_env("HIP_CUSTOM_KERNELS_ARCH");
#ifdef HIPDNN_CK_DEFAULT_ARCH
    if (ck_arch.empty())
      ck_arch = HIPDNN_CK_DEFAULT_ARCH;
#endif
    if (ck_arch.empty())
      ck_arch = "gfx1151"; // last-resort default (matches LlvmIrJit)

    libraries.push_back("custom_kernels_" + ck_arch);
    COMPILER_DEBUG_LOG("  Custom kernels (per-arch shared): custom_kernels_"
                       << ck_arch << " from "
                       << (ck_dir.empty() ? "<search path>" : ck_dir) << "\n");
  }
}

void CompilerDriver::discoverLibraries(
    std::vector<std::string> &libraries,
    std::vector<std::string> &library_paths) {
  // Phase 1: in-tree library discovery driven by THEROCK_DIST.
  // No-op without THEROCK_DIST, which lets a CPU-only smoke test
  // load a vendor plugin and still produce a model.dll, as long
  // as the plugin contributes everything the model module needs.
  discoverInTreeLibraries(libraries, library_paths);

  // Phase 2: plugin-contributed libraries.
  //
  // Appended *after* the in-tree libraries so an in-tree library is searched
  // first when both define the same symbol. Vendors who need to override an
  // in-tree symbol should use the bitcode mechanism (`addRuntimeBitcode`),
  // which is wired with `Linker::Flags::OverrideFromSrc` for that purpose.
  // The `pluginLibraries()` doc comment in
  // include/hip/Compiler/PluginRegistry.h documents this contract.
  for (const auto &path : ::hip::compiler::pluginLibraryPaths()) {
    library_paths.emplace_back(path);
    COMPILER_DEBUG_LOG("  Plugin library path: " << path << "\n");
  }
  for (const auto &lib : ::hip::compiler::pluginLibraries()) {
    libraries.emplace_back(lib);
    COMPILER_DEBUG_LOG("  Plugin library: " << lib << "\n");
  }

  for (const auto &lib : libraries) {
    COMPILER_DEBUG_LOG("  Linking library: " << lib << "\n");
  }
}

void CompilerDriver::cleanupIntermediates(const std::string &basePath) {
  std::string ll_path = basePath + ".ll";
  std::string obj_path = basePath + ".obj";

  if (fileExists(ll_path))
    llvm::sys::fs::remove(ll_path);
  if (fileExists(obj_path))
    llvm::sys::fs::remove(obj_path);
}

} // namespace hip::compiler
