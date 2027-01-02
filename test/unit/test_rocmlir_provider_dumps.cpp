/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// HIPDNN_EP_ROCMLIR_DUMP_IR=hip|tosa through CompilerDriver::compile, without
// a GPU: ROCK_ARCH names the target and HIP_ROCMLIR_SKIP_BENCHMARKING compiles
// every kernel with its default perfConfig. The dump goes to the current
// directory as <kind>.<N>.mlir, so the test runs inside its own directory. The
// driver is called several times in this one process because the dump counter
// is process-wide; a separate hip-compiler run per case would restart it at 0
// and could not see two compiles tell their files apart.
//
//   - a compile without the variable writes nothing and leaves the counter
//     alone, so the first dump is number 0;
//   - an unknown value is reported, writes nothing and takes no number;
//   - `hip` and `tosa` match case-insensitively and write only their own kind;
//   - repeated compiles write new files, numbered across both kinds, and leave
//     the earlier ones in place;
//   - the f32 head limit of the arch reaches the attention fusion;
//   - a dump that cannot be written is reported and does not fail the
//     compile, and its number is not reused.
//
// HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW needs a device to read or update its
// generated file, so that is covered by test-nearest-conv-tune (the merge)
// and the numeric tests. Here it is covered only for the no-device case: an
// explicit on is ignored, with a message, when autotune is skipped; a value
// that is not an on or off word warns and leaves the cache on; and a value is
// never used as a file name.

#include "compilation_options_generated.h"
#include "hip/Compiler/CompilerDriver.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>

#ifdef _WIN32
#include <io.h>
#include <stdlib.h>
#define HIP_DUP _dup
#define HIP_DUP2 _dup2
#define HIP_CLOSE _close
#define HIP_FILENO _fileno
#else
#include <unistd.h>
#define HIP_DUP dup
#define HIP_DUP2 dup2
#define HIP_CLOSE close
#define HIP_FILENO fileno
#endif

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool cond, llvm::StringRef what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

void setEnv(const char *name, const std::string &value) {
#ifdef _WIN32
  _putenv_s(name, value.c_str());
#else
  setenv(name, value.c_str(), 1);
#endif
}

void unsetEnv(const char *name) {
#ifdef _WIN32
  _putenv_s(name, "");
#else
  unsetenv(name);
#endif
}

constexpr const char *kDumpVar = "HIPDNN_EP_ROCMLIR_DUMP_IR";

// Everything written to stderr while alive. The driver reports through
// llvm::errs(), which is unbuffered and goes straight to file descriptor 2.
class StderrCapture {
public:
  explicit StderrCapture(const fs::path &file) : file_(file) {
    std::fflush(stderr);
    saved_ = HIP_DUP(HIP_FILENO(stderr));
    std::FILE *f = std::fopen(file_.string().c_str(), "w");
    if (f) {
      HIP_DUP2(HIP_FILENO(f), HIP_FILENO(stderr));
      std::fclose(f);
    }
  }
  std::string finish() {
    if (saved_ >= 0) {
      std::fflush(stderr);
      HIP_DUP2(saved_, HIP_FILENO(stderr));
      HIP_CLOSE(saved_);
      saved_ = -1;
    }
    std::ifstream in(file_);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
  }
  ~StderrCapture() { finish(); }

private:
  fs::path file_;
  int saved_ = -1;
};

// A 1x3x8x8 -> 1x16x8x8 convolution: one rocMLIR kernel.
constexpr const char *kConvModel = R"mlir(
module {
  func.func @main_graph(%arg0: tensor<1x3x8x8xf32> {onnx.name = "input_0"}) -> (tensor<1x16x8x8xf32> {onnx.name = "output_0"}) {
    %weights = "onnx.Constant"() {value = dense<1.000000e-02> : tensor<16x3x3x3xf32>} : () -> tensor<16x3x3x3xf32>
    %bias = "onnx.Constant"() {value = dense<0.000000e+00> : tensor<16xf32>} : () -> tensor<16xf32>
    %0 = "onnx.Conv"(%arg0, %weights, %bias) {
      auto_pad = "NOTSET",
      dilations = [1, 1],
      group = 1 : si64,
      kernel_shape = [3, 3],
      pads = [1, 1, 1, 1],
      strides = [1, 1],
      onnx_node_name = "Conv_0"
    } : (tensor<1x3x8x8xf32>, tensor<16x3x3x3xf32>, tensor<16xf32>) -> tensor<1x16x8x8xf32>
    "onnx.Return"(%0) : (tensor<1x16x8x8xf32>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
)mlir";

// Two 1x1 convolutions; the filter of the second names a memory address, as in
// a module the EP wrote. Read from text, the address means nothing.
constexpr const char *kStaleAddressModel = R"mlir(
module {
  func.func @main_graph(%arg0: tensor<1x16x16x16xf16> {onnx.name = "input_0"}) -> (tensor<1x32x16x16xf16> {onnx.name = "output_0"}) {
    %w0 = "onnx.Constant"() {value = dense<1.000000e-02> : tensor<32x16x1x1xf16>} : () -> tensor<32x16x1x1xf16>
    %w1 = hip.constant {memory_address = 4096 : i64, size = 2048 : i64} : tensor<32x32x1x1xf16>
    %none = "onnx.NoValue"() {value} : () -> none
    %0 = "onnx.Conv"(%arg0, %w0, %none) {
      auto_pad = "NOTSET", dilations = [1, 1], group = 1 : si64,
      kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]
    } : (tensor<1x16x16x16xf16>, tensor<32x16x1x1xf16>, none) -> tensor<1x32x16x16xf16>
    %1 = "onnx.Conv"(%0, %w1, %none) {
      auto_pad = "NOTSET", dilations = [1, 1], group = 1 : si64,
      kernel_shape = [1, 1], pads = [0, 0, 0, 0], strides = [1, 1]
    } : (tensor<1x32x16x16xf16>, tensor<32x32x1x1xf16>, none) -> tensor<1x32x16x16xf16>
    "onnx.Return"(%1) : (tensor<1x32x16x16xf16>) -> ()
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}
)mlir";

struct CompileResult {
  bool ok = false;
  std::string error;
  std::string log; // stderr of the compile
  bool outputWritten = false;
};

CompileResult compileOnce(const fs::path &scratch,
                          const char *model = kConvModel) {
  static int run = 0;
  const fs::path out = scratch / ("model." + std::to_string(run) + ".bc");
  StderrCapture capture(scratch / ("stderr." + std::to_string(run) + ".txt"));
  ++run;

  mlir::hip::CompilationOptionsT options;
  options.output_mode = mlir::hip::OutputMode::LLVM_IR;
  hip::compiler::CompilerDriver driver;
  CompileResult result;
  result.ok = driver.compile(model, out.string(), options, result.error);
  result.log = capture.finish();
  result.outputWritten = fs::exists(out);
  return result;
}

// The numbers N of the files <dir>/<stem>.N<ext>.
std::set<unsigned> numbersOf(const fs::path &dir, const std::string &stem,
                             const std::string &ext) {
  std::set<unsigned> numbers;
  std::error_code ec;
  if (!fs::is_directory(dir, ec))
    return numbers;
  const std::string prefix = stem + ".";
  for (const fs::directory_entry &entry : fs::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file(ec))
      continue;
    const std::string name = entry.path().filename().string();
    if (name.size() <= prefix.size() + ext.size() ||
        name.compare(0, prefix.size(), prefix) != 0 ||
        name.compare(name.size() - ext.size(), ext.size(), ext) != 0)
      continue;
    const std::string mid =
        name.substr(prefix.size(), name.size() - prefix.size() - ext.size());
    if (mid.empty() || mid.find_first_not_of("0123456789") != std::string::npos)
      continue;
    numbers.insert(static_cast<unsigned>(std::stoul(mid)));
  }
  return numbers;
}

bool contains(const std::string &text, const std::string &needle) {
  return text.find(needle) != std::string::npos;
}

std::string slurp(const fs::path &file) {
  std::ifstream in(file);
  return std::string(std::istreambuf_iterator<char>(in),
                     std::istreambuf_iterator<char>());
}

} // namespace

int main() {
  const fs::path root =
      fs::temp_directory_path() /
      ("hip-rocmlir-provider-dumps-" +
       std::to_string(
           std::chrono::steady_clock::now().time_since_epoch().count()));
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  const fs::path dumps = root / "dumps";
  const fs::path scratch = root / "scratch";
  fs::create_directories(dumps, ec);
  fs::create_directories(scratch, ec);

  // The dump lands in the current directory.
  const fs::path originalCwd = fs::current_path(ec);
  fs::current_path(dumps, ec);
  if (ec) {
    llvm::errs() << "cannot enter " << dumps.string() << ": " << ec.message()
                 << "\n";
    return 1;
  }

  // GPU-free: a fixed target, and default perfConfigs instead of autotuning.
  setEnv("HIPDNN_EP_ROCMLIR", "1");
  setEnv("ROCK_ARCH", "gfx1151");
  setEnv("HIP_ROCMLIR_SKIP_BENCHMARKING", "1");
  unsetEnv(kDumpVar);

  const auto hipNumbers = [&] { return numbersOf(dumps, "hip", ".mlir"); };
  const auto tosaNumbers = [&] { return numbersOf(dumps, "tosa", ".mlir"); };
  const auto dumpFile = [&](const std::string &kind, unsigned n) {
    return dumps / (kind + "." + std::to_string(n) + ".mlir");
  };

  // No variable: no files, and no number taken.
  CompileResult plain = compileOnce(scratch);
  if (!plain.ok) {
    llvm::errs() << "baseline compile failed: " << plain.error << "\n";
    return 1;
  }
  check(plain.outputWritten, "baseline: the compile writes its output");
  check(hipNumbers().empty() && tosaNumbers().empty(),
        "no variable: nothing is dumped");
  check(!contains(plain.log, "[CompilerDriver] wrote") &&
            !contains(plain.log, "HIPDNN_EP_ROCMLIR_DUMP_IR"),
        "no variable: the driver reports no dump");

  // An unknown value: reported, nothing written, no number taken.
  setEnv(kDumpVar, "bogus");
  CompileResult bogus = compileOnce(scratch);
  check(bogus.ok && bogus.outputWritten,
        "unknown value: the compile still succeeds and writes its output");
  check(contains(bogus.log, "HIPDNN_EP_ROCMLIR_DUMP_IR") &&
            contains(bogus.log, "'hip' or 'tosa'"),
        "unknown value: the driver says what is accepted");
  check(hipNumbers().empty() && tosaNumbers().empty(),
        "unknown value: nothing is dumped");

  // `hip` writes only the hip dump, number 0: neither dump-free compiles nor
  // the unknown value took a number.
  setEnv(kDumpVar, "hip");
  CompileResult hip0 = compileOnce(scratch);
  check(hip0.ok, "hip: the compile succeeds");
  check(hipNumbers() == std::set<unsigned>{0} && tosaNumbers().empty(),
        "hip: writes hip.0.mlir and no tosa file, so the first dump is 0");
  check(contains(hip0.log, "wrote hip MLIR to hip.0.mlir"),
        "hip: the driver reports the file it wrote");
  const std::string hipText = slurp(dumpFile("hip", 0));
  check(contains(hipText, "hip.rocmlir") || contains(hipText, "hip.conv"),
        "hip: the dump holds the post-fusion hip IR");

  // `TOSA` in capitals writes only the tosa dump; the counter is shared.
  setEnv(kDumpVar, "TOSA");
  CompileResult tosa1 = compileOnce(scratch);
  check(tosa1.ok, "TOSA: the compile succeeds");
  check(tosaNumbers() == std::set<unsigned>{1} && hipNumbers().size() == 1,
        "TOSA: writes tosa.1.mlir and no new hip file");
  check(contains(slurp(dumpFile("tosa", 1)), "tosa."),
        "TOSA: the dump holds tosa ops");

  // Mixed case, then repeated: new numbers, earlier files kept.
  setEnv(kDumpVar, "Hip");
  CompileResult hip2 = compileOnce(scratch);
  setEnv(kDumpVar, "hip");
  CompileResult hip3 = compileOnce(scratch);
  check(hip2.ok && hip3.ok, "repeated compiles succeed");
  check(hipNumbers() == std::set<unsigned>{0, 2, 3} &&
            tosaNumbers() == std::set<unsigned>{1},
        "Hip and repeated compiles write new numbers, keeping earlier files");
  check(contains(hip3.log, "hip.3.mlir") && !contains(hip3.log, "hip.2.mlir"),
        "a later compile does not report an earlier file");

  // A dump that cannot be written is reported and nothing else is lost. A
  // directory sits where the next hip file would go, so it cannot be opened.
  fs::create_directories(dumpFile("hip", 4), ec);
  CompileResult hipFails = compileOnce(scratch);
  check(
      hipFails.ok && hipFails.outputWritten,
      "unwritable hip dump: the compile still succeeds and writes its output");
  check(contains(hipFails.log, "cannot open") &&
            contains(hipFails.log, "hip MLIR"),
        "unwritable hip dump: the failure is reported");
  check(!contains(hipFails.log, "wrote hip MLIR"),
        "unwritable hip dump: nothing claims to have been written");

  setEnv(kDumpVar, "tosa");
  fs::create_directories(dumpFile("tosa", 5), ec);
  CompileResult tosaFails = compileOnce(scratch);
  check(
      tosaFails.ok && tosaFails.outputWritten,
      "unwritable tosa dump: the compile still succeeds and writes its output");
  check(contains(tosaFails.log, "cannot open") &&
            contains(tosaFails.log, "tosa MLIR") &&
            !contains(tosaFails.log, "wrote tosa MLIR"),
        "unwritable tosa dump: the failure is reported");

  // A failed dump does not release its number: the next one is 6.
  setEnv(kDumpVar, "hip");
  CompileResult after = compileOnce(scratch);
  check(after.ok && hipNumbers() == std::set<unsigned>{0, 2, 3, 6},
        "a dump after failed ones gets a number not used before");

  // HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW without a device: autotune is skipped,
  // so the generated file is neither read nor created, the driver says so, and
  // the compile succeeds. The switch only turns the cache on or off and never
  // names the file: 0, false, off and no turn it off, and any other value, an
  // empty one included, leaves it on with a warning. Its read and update paths
  // need a device and are covered by test-nearest-conv-tune (the merge) and
  // the numeric tests.
  unsetEnv(kDumpVar);
  setEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW", "1");
  CompileResult rw = compileOnce(scratch);
  check(rw.ok && rw.outputWritten,
        "problem cache rw, autotune skipped: the compile succeeds");
  check(contains(rw.log, "problem cache ignored: autotune is off") &&
            contains(rw.log, "rocmlir_problem_cache_"),
        "problem cache rw, autotune skipped: the driver says the generated "
        "file is ignored");
  check(!contains(rw.log, "not a recognized value"),
        "problem cache rw, an on word: no warning");
  setEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW", "cache.json");
  CompileResult rwOdd = compileOnce(scratch);
  check(rwOdd.ok && rwOdd.outputWritten &&
            contains(rwOdd.log, "not a recognized value") &&
            contains(rwOdd.log, "cache.json"),
        "problem cache rw, unrecognized value: warned, and the compile "
        "succeeds");
  check(contains(rwOdd.log, "rocmlir_problem_cache_") &&
            !fs::exists("cache.json"),
        "problem cache rw, unrecognized value: still the generated file, not "
        "a file named by the value");
#ifndef _WIN32
  // _putenv_s with an empty string removes the variable on Windows.
  setEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW", "");
  CompileResult rwEmpty = compileOnce(scratch);
  check(rwEmpty.ok && contains(rwEmpty.log, "not a recognized value") &&
            contains(rwEmpty.log, "rocmlir_problem_cache_"),
        "problem cache rw, empty value: warned, and the cache stays on");
#endif
  setEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW", "OFF");
  CompileResult rwDisabled = compileOnce(scratch);
  check(rwDisabled.ok && !contains(rwDisabled.log, "PROBLEM_CACHE_RW") &&
            !contains(rwDisabled.log, "problem cache"),
        "problem cache rw, off word: the driver says nothing about it");
  unsetEnv("HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW");
  CompileResult rwOff = compileOnce(scratch);
  check(rwOff.ok && !contains(rwOff.log, "problem cache"),
        "problem cache rw unset: the driver says nothing about it");

  // The driver passes the f32 head limit of the arch to the fusion: of the two
  // attentions of the model, a kernel takes the one at the limit only.
  const fs::path report = scratch / "fusion.jsonl";
  setEnv("HIPDNN_EP_ROCMLIR_FUSION_REPORT", report.string());
  CompileResult heads =
      compileOnce(scratch, slurp(ATTENTION_HEAD_LIMIT_MODEL).c_str());
  unsetEnv("HIPDNN_EP_ROCMLIR_FUSION_REPORT");
  check(heads.ok, "attention head limit: the compile succeeds");
  const std::string records = slurp(report);
  check(contains(records, "\"max_f32_head\":128"),
        "attention head limit: the report names the limit of gfx1151");
  check(contains(records, "\"decision\":\"taken\",\"groups\":1,\"head\":128") &&
            contains(records,
                     "\"decision\":\"declined\",\"groups\":1,\"head\":129"),
        "attention head limit: a head of 128 is taken and one of 129 is not");

  // No FileSystem is injected here, so the driver must not read a memory
  // address: with the channels-last layout on, the KYXC copy of the filter
  // would. The compile ends with the diagnostic of the externalization, as
  // with the layout off, and not with a crash.
  unsetEnv(kDumpVar);
  setEnv("HIPDNN_EP_WINOGRAD", "0");
  for (const char *layout : {"0", "1"}) {
    setEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST", layout);
    CompileResult stale = compileOnce(scratch, kStaleAddressModel);
    check(
        !stale.ok && contains(stale.log, "memory-address sources require"),
        std::string("a memory address in text is refused, not read, layout ") +
            layout);
  }
  unsetEnv("HIPDNN_EP_ROCMLIR_CHANNELS_LAST");
  unsetEnv("HIPDNN_EP_WINOGRAD");

  unsetEnv("HIP_ROCMLIR_SKIP_BENCHMARKING");
  unsetEnv("ROCK_ARCH");
  unsetEnv("HIPDNN_EP_ROCMLIR");
  fs::current_path(originalCwd, ec);
  fs::remove_all(root, ec);

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "rocmlir provider dumps passed\n";
  return 0;
}
