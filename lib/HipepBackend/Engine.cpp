/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// On MSVC the HIP host API must precede the LLVM headers: one of them pulls in
// <intrin.h>, which breaks HIP's vector types (as in LlvmIrJit.cpp).
#include <hip/hip_runtime_api.h>

#include "Engine.h"

#include "BlasWarmup.h"

#include "Graph.h"
#include "Ops.h"

#include "LlvmIrJit.h"
#include "custom_op_mlir.hpp"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Frontend/Ggml/Error.h"
#include "hip/Frontend/Ggml/SplitCompiler.h"
#include "hip/Support/DiskFileSystem.h"
#include "hip/artifact_abi.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/xxhash.h"

#include <iterator>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace hipep_backend {
namespace {

namespace fs = std::filesystem;
using capture::SplitDescription;
using mlir_compilation::output_allocator_t;
using mlir_compilation::span_t;
using mlir_compilation::tensor_t;
using mlir_compilation::customop::LlvmIrJit;
namespace abi = hipdnn::abi;

std::string environment(const char *name, const std::string &fallback) {
  const char *value = std::getenv(name);
  return value && *value ? value : fallback;
}

bool logging() {
  static const bool log = environment("HIPEP_BACKEND_LOG", "0") != "0";
  return log;
}

/// Whether each compile also keeps what only a person reads (SplitCompiler.h).
bool dumping() {
  static const bool dump = environment("HIPEP_BACKEND_DUMP", "0") != "0";
  return dump;
}

/// This library's file.
const std::string &libraryPath() {
  static const std::string path = [] {
#ifdef _WIN32
    HMODULE module = nullptr;
    wchar_t name[MAX_PATH] = {};
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&libraryPath), &module) ||
        GetModuleFileNameW(module, name, MAX_PATH) == 0)
      return std::string();
    return fs::absolute(fs::path(name)).string();
#else
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void *>(&libraryPath), &info) == 0 ||
        !info.dli_fname)
      return std::string();
    return fs::absolute(info.dli_fname).string();
#endif
  }();
  return path;
}

/// Makes `device` the calling thread's current HIP device while it lives,
/// then restores the previous one. The compiler asks the current device what
/// it can compile for, so asking and compiling must happen on the Engine's
/// device, whichever one the caller's thread has current. Throws when HIP
/// cannot read or change the current device: asking another device would
/// answer for the wrong GPU.
class CurrentDevice {
public:
  explicit CurrentDevice(int device) {
    if (hipGetDevice(&previous_) != hipSuccess)
      throw std::runtime_error("cannot read the current HIP device");
    if (previous_ == device)
      return;
    if (hipSetDevice(device) != hipSuccess)
      throw std::runtime_error("cannot make HIP device " +
                               std::to_string(device) + " current");
    restore_ = true;
  }
  ~CurrentDevice() {
    if (restore_)
      (void)hipSetDevice(previous_);
  }
  CurrentDevice(const CurrentDevice &) = delete;
  CurrentDevice &operator=(const CurrentDevice &) = delete;

private:
  int previous_ = 0;
  bool restore_ = false;
};

/// What `device` compiles for: its processor and compute units, and the
/// encodings the compiler backends lower there (`packed`, joined). Compiled
/// images are for one processor and compute-unit count, so boards that lower
/// the same encodings must not share them. On one processor, HIP's
/// multiprocessor count follows the physical CU count.
std::string deviceIdentity(int device, const std::string &packed) {
  hipDeviceProp_t properties{};
  if (hipGetDeviceProperties(&properties, device) != hipSuccess)
    throw std::runtime_error("cannot read the properties of HIP device " +
                             std::to_string(device));
  return std::string(properties.gcnArchName) + "/" +
         std::to_string(properties.multiProcessorCount) + ":" + packed;
}

/// Which compiler a cached result or refusal is of: a library built since is
/// asked again. The compiler backends' identity and the device's
/// (deviceIdentity) are part of it, so a cached result never outlives either
/// or moves to another board. Each identity has a directory of its own
/// (pruneBuilds).
std::string compilerIdentity(const std::string &device) {
  std::error_code ec;
  const fs::path path(libraryPath());
  const auto size = fs::file_size(path, ec);
  const auto time = fs::last_write_time(path, ec).time_since_epoch().count();
  return path.string() + ":" + std::to_string(size) + ":" +
         std::to_string(time) + ":" + mlir::hip::getCompilerBackendIdentity() +
         ":" + device;
}

/// The builds of the library whose code a board's directory keeps: this one
/// and the ones used last before it (another llama.cpp build of the machine
/// may still run).
constexpr size_t kKeptBuilds = 3;

/// Marks `current`, this library's directory in `board`, used now, and
/// removes from `board` what no kept build uses: the directories of the
/// builds used longest ago, and entries of a library that kept its code
/// beside them rather than in a build's directory. Code of a removed build
/// still running keeps its mapped files; should that build run again, it
/// compiles again.
void pruneBuilds(const fs::path &board, const fs::path &current) {
  std::error_code ec;
  fs::last_write_time(current, fs::file_time_type::clock::now(), ec);
  std::vector<std::pair<fs::file_time_type, fs::path>> builds;
  std::vector<fs::path> stale;
  for (const fs::directory_entry &e : fs::directory_iterator(board, ec)) {
    if (e.path() == current)
      continue;
    std::error_code timeError;
    const fs::file_time_type used = fs::last_write_time(e.path(), timeError);
    if (e.path().filename().string().rfind("build-", 0) == 0 && !timeError)
      builds.emplace_back(used, e.path());
    else
      stale.push_back(e.path());
  }
  std::sort(builds.begin(), builds.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });
  for (size_t i = kKeptBuilds - 1; i < builds.size(); ++i)
    stale.push_back(builds[i].second);
  for (const fs::path &path : stale)
    fs::remove_all(path, ec);
}

/// A suffix no other file or directory in flight has, in this process or
/// another: two Engines of one process may compile or write the same entry
/// at once (identical boards share a cache directory).
std::string uniqueSuffix() {
  static std::atomic<uint64_t> next{0};
  return std::to_string(getpid()) + "." + std::to_string(next++);
}

/// The document on one line, its objects' keys sorted.
std::string printJson(const llvm::json::Value &document) {
  return llvm::formatv("{0}", document).str();
}

/// `text` at `path`, written aside and renamed over it: a reader sees the
/// old file or the new one.
void writeText(const fs::path &path, const std::string &text) {
  const fs::path temporary = path.string() + ".tmp." + uniqueSuffix();
  {
    std::ofstream out(temporary);
    out << text;
  }
  std::error_code ignored;
  fs::rename(temporary, path, ignored);
}

/// The bytes a tensor of these sizes spans (ggml_nbytes).
size_t bytesOf(const SplitDescription::Tensor &t) {
  const hip::ggml::TypeLayout layout =
      hip::ggml::typeLayout(t.type).value_or(hip::ggml::TypeLayout{0, 1});
  const size_t block = static_cast<size_t>(layout.blockElements);
  size_t bytes = block == 1 ? static_cast<size_t>(layout.typeSize)
                            : static_cast<size_t>(t.ne[0]) * t.nb[0] /
                                  std::max<size_t>(block, 1);
  for (int d = block == 1 ? 0 : 1; d < 4; ++d)
    bytes += static_cast<size_t>(t.ne[d] - 1) * t.nb[d];
  for (int d = 0; d < 4; ++d)
    if (t.ne[d] == 0)
      return 0;
  return bytes;
}

} // namespace

/// One split's code: the JIT-loaded artifact, its state, and which described
/// tensor each of its inputs and outputs is.
struct Compiled {
  std::unique_ptr<LlvmIrJit> jit;
  /// What it reads its constants through (constants.bin beside the code).
  std::unique_ptr<mlir::hip::DiskFileSystem> files;
  void *state = nullptr;
  int (*compute)(void *, span_t *) = nullptr;
  int (*cleanup)(void *) = nullptr;
  void (*beginCompute)(void *) = nullptr;
  void (*setOutputAllocator)(void *, const output_allocator_t *) = nullptr;
  /// Optional runtime hooks of asynchronous runs: completion left to the
  /// caller, and the code's stream.
  int (*deferCompletion)(void *) = nullptr;
  int (*finishCompletion)(void *) = nullptr;
  void *(*getStream)(void *) = nullptr;
  /// Asynchronous runs (on a caller's stream): the code's stream waits for
  /// `before`, recorded on the caller's, and the caller's for `after`.
  mutable hipEvent_t before = nullptr;
  mutable hipEvent_t after = nullptr;
  mutable const hipep_backend_code *inFlight = nullptr;
  void finishRun() const {
    if (!inFlight)
      return;
    int status = finishCompletion(state);
    if (status && !inFlight->asyncError)
      inFlight->asyncError = status;
    inFlight = nullptr;
  }
  /// The inputs' shapes (-1 where the code is symbolic) and element sizes,
  /// from the artifact's metadata.
  std::vector<std::vector<int64_t>> inputShapes;
  std::vector<int64_t> inputElementSizes;
  /// Per input, per output: the described tensor it is.
  std::vector<int32_t> inputs;
  std::vector<int32_t> outputs;
  /// `outputs`, sorted.
  std::vector<int32_t> sortedOutputs;
  /// Per output: the input of the state it updates in place (the code writes
  /// the rows it changes into the input's memory and copies nothing when
  /// the output is handed that memory), or -1.
  std::vector<int> donatedFrom;
  /// Which descriptions it runs.
  std::shared_ptr<const capture::SplitShapes> shapes;
  /// The symbols it was compiled with (SymbolSpec JSON on one line), "" for
  /// none.
  std::string symbols;
  /// One run at a time: an artifact's state is its own.
  mutable std::mutex runMutex;
  /// Where an output is written first when ggml put it over one of the
  /// split's inputs (ggml-alloc reuses an input's memory after its last
  /// reader; the code may write the output before it has read the input).
  struct Staging {
    void *data = nullptr;
    size_t bytes = 0;
  };
  mutable std::vector<Staging> staging;
  /// Zeros: the rows of a padded input (Graph::padded).
  mutable Staging zeros;
  /// What the last run handed the code (Engine::planRun), and the tensors'
  /// memory it was worked out for.
  struct RunPlan {
    bool valid = false;
    const hipep_backend_code *handle = nullptr;
    std::vector<void *> data;
    std::vector<std::vector<int64_t>> shapes;
    std::vector<tensor_t> inputs;
    std::vector<size_t> bytes;
    std::vector<void *> targets;
    std::vector<size_t> staged;
  };
  mutable RunPlan plan;

  Compiled() = default;
  Compiled(const Compiled &) = delete;
  Compiled &operator=(const Compiled &) = delete;
  ~Compiled() {
    // Runs the caller did not wait for finish before their state goes.
    if (inFlight && state && getStream)
      (void)hipStreamSynchronize(static_cast<hipStream_t>(getStream(state)));
    if (before)
      (void)hipEventDestroy(before);
    if (after)
      (void)hipEventDestroy(after);
    if (state && cleanup)
      cleanup(state);
    for (Staging &buffer : staging)
      if (buffer.data)
        (void)hipFree(buffer.data);
    if (zeros.data)
      (void)hipFree(zeros.data);
  }
};

/// Whether `code` runs `description`: its sizes, and every node it hands out
/// (dynamic-shape code may hand out more: what any split it was compiled for
/// did).
static bool canRun(const Compiled &code, const SplitDescription &description) {
  if (!code.shapes || !code.shapes->fits(description))
    return false;
  for (size_t i = 0; i < description.tensors.size(); ++i)
    if (description.tensors[i].output &&
        !std::binary_search(code.sortedOutputs.begin(),
                            code.sortedOutputs.end(), static_cast<int32_t>(i)))
      return false;
  return true;
}

struct Engine::SignatureEntry {
  enum class State { Unknown, Compiling, Ready, Failed } state = State::Unknown;
  std::shared_ptr<Compiled> code;
  std::string error;
};

struct Engine::DynamicCode {
  /// Its codes, one for each assignment of symbols its splits were compiled
  /// with (a prompt and a step of several sequences may be one graph whose
  /// extents follow from different symbols), each its latest generation's.
  struct Variant {
    std::shared_ptr<Compiled> code;
    std::string symbols;
    std::string directory;
  };
  std::vector<Variant> variants;
  /// The latest generation in the cache.
  long generation = 0;
  /// The symbols its code could not be compiled with: not tried again. The
  /// compiler refused those of `refused` (the cache keeps them); those of
  /// `failed` were not made or loaded in this process.
  std::set<std::string> refused;
  std::set<std::string> failed;
  /// Why a split of it could be compiled neither with dynamic shapes nor
  /// with its own static shapes, "" otherwise: its splits of other sizes are
  /// not compiled either (what failed is the structure, which they share -
  /// or, in this process, the disk or the device).
  std::string failure;

  /// The code that runs `description`, or null.
  std::shared_ptr<Compiled> codeFor(const SplitDescription &description) const {
    for (const Variant &v : variants)
      if (v.code && canRun(*v.code, description))
        return v.code;
    return nullptr;
  }
  Variant *variantFor(const std::string &symbols) {
    for (Variant &v : variants)
      if (v.symbols == symbols)
        return &v;
    return nullptr;
  }
};

namespace {

/// How many of a structure's static sizes are loaded with its dynamic-shape
/// code: HIPEP_BACKEND_PRELOAD_SIZES, a count (default 8); 0 turns the
/// preload and its record off, anything else is 0 with a warning.
size_t preloadSizes() {
  static const size_t sizes = [] {
    const std::string value = environment("HIPEP_BACKEND_PRELOAD_SIZES", "8");
    errno = 0;
    char *end = nullptr;
    const unsigned long long parsed = std::strtoull(value.c_str(), &end, 10);
    if (value.empty() || errno != 0 || *end != 0 || value[0] == '-' ||
        parsed > 1024) {
      std::fprintf(stderr,
                   "hipep_backend: HIPEP_BACKEND_PRELOAD_SIZES='%s' is not a "
                   "count up to 1024; no preload\n",
                   value.c_str());
      return size_t{0};
    }
    return static_cast<size_t>(parsed);
  }();
  return sizes;
}

/// Whether `line` is a split signature (hex digits), so a damaged list never
/// names a path.
bool isSignature(const std::string &line) {
  return !line.empty() && line.size() <= 64 &&
         line.find_first_not_of("0123456789abcdef") == std::string::npos;
}

/// The static sizes recorded for dynamic signature `name`, oldest first,
/// each once (its latest place).
std::vector<std::string> staticSizes(const fs::path &cache,
                                     const std::string &name) {
  std::vector<std::string> sizes;
  if (std::ifstream list(cache / ("d" + name + ".static")); list)
    for (std::string line; std::getline(list, line);)
      if (isSignature(line)) {
        sizes.erase(std::remove(sizes.begin(), sizes.end(), line), sizes.end());
        sizes.push_back(line);
      }
  return sizes;
}

/// Records `signature` as the latest static size of `name`, keeping the
/// latest 64 (written aside, then renamed over the list).
void recordStaticSize(const fs::path &cache, const std::string &name,
                      const std::string &signature) {
  constexpr size_t kKept = 64;
  if (!isSignature(signature))
    return;
  std::vector<std::string> sizes = staticSizes(cache, name);
  sizes.erase(std::remove(sizes.begin(), sizes.end(), signature), sizes.end());
  sizes.push_back(signature);
  if (sizes.size() > kKept)
    sizes.erase(sizes.begin(), sizes.end() - kKept);
  const fs::path list = cache / ("d" + name + ".static");
  // A name of this write's own: two Engines of one process may record sizes
  // for the same name at once.
  const fs::path aside = fs::path(list.string() + ".tmp." + uniqueSuffix());
  {
    std::ofstream out(aside, std::ios::trunc);
    for (const std::string &size : sizes)
      out << size << "\n";
    out.close();
    if (out.fail()) {
      std::error_code ignored;
      fs::remove(aside, ignored);
      return;
    }
  }
  std::error_code ignored;
  fs::rename(aside, list, ignored);
  if (ignored)
    fs::remove(aside, ignored);
}

} // namespace

Engine::Engine(int device, const char *cacheDir) : device_(device) {
  const char *home = std::getenv("HOME");
  cacheDir_ =
      cacheDir && *cacheDir
          ? cacheDir
          : environment("HIPEP_BACKEND_CACHE",
                        std::string(home ? home : "/tmp") + "/.cache/hipep");
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || device < 0 ||
      device >= devices)
    throw std::runtime_error("no HIP device " + std::to_string(device));
  // Before a find or compile can start a warm-up's thread, whether or not
  // hipep_backend_prepare was called.
  loadRuntimeLibraries();
  std::vector<std::string> encodings;
  {
    CurrentDevice current(device_);
    encodings = mlir::hip::getPackedMatmulEncodings();
  }
  packedEncodings_.insert(encodings.begin(), encodings.end());
  // Engines on different boards share a cache root but never a directory:
  // each board's compiled code goes under a hash of what it compiles for,
  // and in it, each build of the library's under a hash of the compiler's
  // identity - what an older library compiled is never looked at.
  const std::string boardIdentity =
      deviceIdentity(device_, llvm::join(encodings, ","));
  const auto hashed = [](const std::string &identity) {
    return llvm::utohexstr(llvm::xxh3_64bits(identity), /*LowerCase=*/true,
                           /*Width=*/16);
  };
  const fs::path board =
      fs::path(cacheDir_) / ("device-" + hashed(boardIdentity));
  const fs::path build =
      board / ("build-" + hashed(compilerIdentity(boardIdentity)));
  cacheDir_ = build.string();
  std::error_code ec;
  fs::create_directories(build, ec);
  pruneBuilds(board, build);
}

Engine::~Engine() {
  stop();
  waitForWarmups();
  if (logging() || compiles_ > 0)
    std::fprintf(
        stderr,
        "hipep_backend: %lld compiles (%lld refused, %lld failed) in %.1f s\n",
        static_cast<long long>(compiles_), static_cast<long long>(refusals_),
        static_cast<long long>(failures_), compileSeconds_);
}

void Engine::stop() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  wake_.notify_all();
  if (thread_.joinable())
    thread_.join();
}

std::shared_ptr<Engine::SignatureEntry>
Engine::signatureEntryOf(const std::string &signature) {
  std::shared_ptr<SignatureEntry> entry;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    std::shared_ptr<SignatureEntry> &slot = signatureEntries_[signature];
    if (slot)
      return slot;
    slot = std::make_shared<SignatureEntry>();
    entry = slot;
  }
  // Compiled in an earlier run: from the cache, at once.
  const fs::path directory = fs::path(cacheDir_) / signature;
  std::string error;
  std::shared_ptr<Compiled> code;
  if (fs::exists(directory / "model.bc")) {
    code = load(directory.string(), error);
    // Damaged (a compile cut short): compiled again.
    if (!code) {
      if (logging())
        std::fprintf(stderr,
                     "hipep_backend: split %s in the cache is stale: %s\n",
                     signature.substr(0, 12).c_str(), error.c_str());
      std::error_code ignored;
      fs::remove_all(directory, ignored);
    }
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (code) {
    entry->code = code;
    entry->state = SignatureEntry::State::Ready;
  } else if (fs::exists(fs::path(cacheDir_) / (signature + ".failed"))) {
    entry->state = SignatureEntry::State::Failed;
    entry->error = "refused in an earlier run";
  }
  return entry;
}

std::shared_ptr<Engine::DynamicCode>
Engine::dynamicCodeOf(const std::string &name) {
  std::shared_ptr<DynamicCode> dynamic;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    std::shared_ptr<DynamicCode> &slot = dynamicCodes_[name];
    if (slot)
      return slot;
    slot = std::make_shared<DynamicCode>();
    dynamic = slot;
  }
  const fs::path cache(cacheDir_);
  // Its codes: d<dynamic signature>-<generation>, the latest of each
  // symbols'.
  std::map<long, fs::path> generations;
  const std::string prefix = "d" + name + "-";
  std::error_code ec;
  for (const fs::directory_entry &e : fs::directory_iterator(cache, ec)) {
    const std::string file = e.path().filename().string();
    if (file.compare(0, prefix.size(), prefix) != 0 ||
        file.find_first_not_of("0123456789", prefix.size()) !=
            std::string::npos ||
        !fs::exists(e.path() / "model.bc"))
      continue;
    generations.emplace(std::stol(file.substr(prefix.size())), e.path());
  }
  std::vector<DynamicCode::Variant> variants;
  for (auto it = generations.rbegin(); it != generations.rend(); ++it) {
    std::error_code ignored;
    std::string error;
    std::shared_ptr<Compiled> code = load(it->second.string(), error);
    if (!code) {
      if (logging())
        std::fprintf(
            stderr,
            "hipep_backend: dynamic-shape code %s in the cache is stale: %s\n",
            name.substr(0, 12).c_str(), error.c_str());
      fs::remove_all(it->second, ignored);
      continue;
    }
    if (std::any_of(variants.begin(), variants.end(),
                    [&](const DynamicCode::Variant &v) {
                      return v.symbols == code->symbols;
                    })) {
      // Covered by a later generation of these symbols (one a process could
      // not remove when it replaced it): unloaded before its files go.
      code = nullptr;
      fs::remove_all(it->second, ignored);
      continue;
    }
    variants.push_back({code, code->symbols, it->second.filename().string()});
  }
  // The static-shape codes splits of it were compiled to, at sizes no code
  // of its fitted (an encoder's other image sizes): the latest few loaded
  // now, with it - when a reserved graph is prepared, not when a split of
  // that size first runs.
  if (const size_t most = preloadSizes(); most > 0) {
    const std::vector<std::string> sizes = staticSizes(cache, name);
    size_t loaded = 0;
    for (auto it = sizes.rbegin(); it != sizes.rend() && loaded < most; ++it) {
      std::error_code missing;
      if (!fs::exists(cache / *it / "model.bc", missing) || missing)
        continue;
      std::shared_ptr<SignatureEntry> entry = signatureEntryOf(*it);
      std::lock_guard<std::mutex> lock(mutex_);
      if (entry->code)
        ++loaded;
    }
  }
  // The symbols the compiler refused: one line each.
  std::set<std::string> refused;
  if (std::ifstream list(cache / ("d" + name + ".refused")); list)
    for (std::string line; std::getline(list, line);)
      if (!line.empty())
        refused.insert(line);
  std::string failure;
  if (std::ifstream failed(cache / ("d" + name + ".failed")); failed)
    if (!std::getline(failed, failure) || failure.empty())
      failure = "refused in an earlier run";
  std::lock_guard<std::mutex> lock(mutex_);
  dynamic->failure = failure;
  dynamic->variants = std::move(variants);
  dynamic->generation = generations.empty() ? 0L : generations.rbegin()->first;
  dynamic->refused.insert(refused.begin(), refused.end());
  return dynamic;
}

hipep_backend_code *Engine::readyLocked(SignatureEntry &entry,
                                        DynamicCode &dynamic,
                                        const std::string &signature,
                                        const Graph &graph) {
  const SplitDescription &description = graph.description;
  if (entry.state != SignatureEntry::State::Ready)
    if (std::shared_ptr<Compiled> code = dynamic.codeFor(description)) {
      entry.code = code;
      entry.state = SignatureEntry::State::Ready;
    }
  if (entry.state != SignatureEntry::State::Ready)
    return nullptr;
  std::unique_ptr<hipep_backend_code> &handle =
      codes_[signature + graph.variant];
  if (!handle || handle->compiled != entry.code) {
    auto newHandle = std::make_unique<hipep_backend_code>();
    newHandle->engine = this;
    newHandle->compiled = entry.code;
    newHandle->description = description;
    newHandle->description.originals.clear();
    newHandle->signature = signature;
    newHandle->padded = graph.padded;
    // A handle given out stays valid: the old one is kept beside.
    if (handle)
      codes_.emplace(signature + graph.variant + "@" +
                         std::to_string(codes_.size()),
                     std::move(handle));
    handle = std::move(newHandle);
  }
  if (!warmUpStarted_)
    unrun_.push_back(handle.get());
  return handle.get();
}

hipep_backend_status Engine::statusLocked(SignatureEntry &entry,
                                          const DynamicCode &dynamic,
                                          std::string &error) {
  if (entry.state == SignatureEntry::State::Failed) {
    error = entry.error;
    return HIPEP_BACKEND_STATUS_REFUSED;
  }
  if (entry.state == SignatureEntry::State::Compiling) {
    error = "being compiled";
    return HIPEP_BACKEND_STATUS_COMPILING;
  }
  if (!dynamic.failure.empty()) {
    entry.state = SignatureEntry::State::Failed;
    entry.error =
        "a split of its structure was not compiled: " + dynamic.failure;
    error = entry.error;
    return HIPEP_BACKEND_STATUS_REFUSED;
  }
  if (environment("HIPEP_BACKEND_COMPILE", "1") == "0") {
    error = "compiling is off (HIPEP_BACKEND_COMPILE=0)";
    return HIPEP_BACKEND_STATUS_REFUSED;
  }
  error = "not compiled";
  return HIPEP_BACKEND_STATUS_NOT_COMPILED;
}

hipep_backend_code *Engine::find(const hipep_backend_split_desc &desc,
                                 hipep_backend_status &status,
                                 std::string &error) {
  std::unique_ptr<Graph> graph;
  try {
    graph = std::make_unique<Graph>(desc);
  } catch (const std::exception &e) {
    status = HIPEP_BACKEND_STATUS_INVALID;
    error = e.what();
    return nullptr;
  }
  const std::string signature = capture::signature(graph->description);
  // Before the split first runs, its code found ready (loaded) or not.
  warmEncoderProducts(device_, graph->description);
  std::shared_ptr<SignatureEntry> entry = signatureEntryOf(signature);
  std::shared_ptr<DynamicCode> dynamic =
      dynamicCodeOf(capture::dynamicSignature(graph->description));
  std::lock_guard<std::mutex> lock(mutex_);
  if (hipep_backend_code *code =
          readyLocked(*entry, *dynamic, signature, *graph)) {
    status = HIPEP_BACKEND_STATUS_READY;
    return code;
  }
  status = statusLocked(*entry, *dynamic, error);
  return nullptr;
}

hipep_backend_code *Engine::compile(const hipep_backend_split_desc &desc,
                                    bool wait, hipep_backend_status &status,
                                    std::string &error) {
  std::unique_ptr<Graph> graph;
  try {
    graph = std::make_unique<Graph>(desc);
  } catch (const std::exception &e) {
    status = HIPEP_BACKEND_STATUS_INVALID;
    error = e.what();
    return nullptr;
  }
  const std::string signature = capture::signature(graph->description);
  const std::string dynamicSignature =
      capture::dynamicSignature(graph->description);
  warmEncoderProducts(device_, graph->description);
  std::shared_ptr<SignatureEntry> entry = signatureEntryOf(signature);
  std::shared_ptr<DynamicCode> dynamic = dynamicCodeOf(dynamicSignature);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (hipep_backend_code *code =
            readyLocked(*entry, *dynamic, signature, *graph)) {
      status = HIPEP_BACKEND_STATUS_READY;
      return code;
    }
    status = statusLocked(*entry, *dynamic, error);
    if (status != HIPEP_BACKEND_STATUS_NOT_COMPILED)
      return nullptr;
    // Compiled with the symbols the compiler derives from it - dynamic-shape
    // code, or static-shape code of its own -, unless dynamic-shape code
    // compiled meanwhile fits it.
    entry->state = SignatureEntry::State::Compiling;
  }
  Job job;
  job.key = "d" + dynamicSignature;
  job.dynamicSignature = dynamicSignature;
  job.dynamic = true;
  job.desc = std::make_shared<DescriptionCopy>(desc);
  job.requestedSignature = signature;
  if (!wait) {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = false;
    queue_.push_back(std::move(job));
    if (!thread_.joinable())
      thread_ = std::thread([this] { worker(); });
    wake_.notify_one();
    status = HIPEP_BACKEND_STATUS_COMPILING;
    error = "being compiled";
    return nullptr;
  }
  process(std::move(job));
  std::lock_guard<std::mutex> lock(mutex_);
  if (hipep_backend_code *code =
          readyLocked(*entry, *dynamic, signature, *graph)) {
    status = HIPEP_BACKEND_STATUS_READY;
    return code;
  }
  status = statusLocked(*entry, *dynamic, error);
  return nullptr;
}

void Engine::process(Job job) {
  std::string error;
  bool refused = false;
  std::unique_ptr<capture::SplitCapture> captured;
  const capture::SymbolSpec staticSymbols;
  std::unique_ptr<Graph> graph;
  try {
    graph = std::make_unique<Graph>(job.desc->get());
  } catch (const std::exception &e) {
    error = e.what();
  }
  if (graph) {
    // Dynamic-shape code compiled since it was asked for may run it.
    std::shared_ptr<SignatureEntry> entry =
        signatureEntryOf(job.requestedSignature);
    std::shared_ptr<DynamicCode> dynamic = dynamicCodeOf(job.key.substr(1));
    std::lock_guard<std::mutex> lock(mutex_);
    entry->state = SignatureEntry::State::Unknown;
    if (readyLocked(*entry, *dynamic, job.requestedSignature, *graph))
      return;
    entry->state = SignatureEntry::State::Compiling;
  }
  try {
    if (!graph) {
    } else if (job.dynamic) {
      // The symbols derived from this split: dynamic-shape code of them,
      // unless there are none, they were refused, or the dynamic-shape code
      // of them does not fit it - then static-shape code of its own.
      std::shared_ptr<DynamicCode> dynamic = dynamicCodeOf(job.key.substr(1));
      const std::vector<bool> originalExported = graph->split.exported;
      captured = capture::captureSplit(graph->split, graph->tensors, nullptr);
      job.symbols = captured->symbols.empty()
                        ? ""
                        : printJson(capture::toJson(captured->symbols));
      bool staticShapes = false;
      std::string staticReason;
      std::shared_ptr<Compiled> previous;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const DynamicCode::Variant *existing = dynamic->variantFor(job.symbols);
        previous = existing ? existing->code : nullptr;
        std::string fitError;
        staticReason =
            job.symbols.empty()
                ? "no symbols derived" + (captured->symbolsError.empty()
                                              ? std::string()
                                              : ": " + captured->symbolsError)
            : dynamic->refused.count(job.symbols) != 0
                ? "its dynamic-shape code refused these symbols"
            : dynamic->failed.count(job.symbols) != 0
                ? "its dynamic-shape code of these symbols failed here"
            : previous && previous->shapes &&
                    !previous->shapes->fits(graph->description, &fitError)
                ? "its dynamic-shape code has these symbols and does not "
                  "fit it: " +
                      fitError
                : "";
        staticShapes = !staticReason.empty();
        if (!staticShapes)
          job.directory = job.key + "-" + std::to_string(++dynamic->generation);
      }
      if (!staticShapes && previous) {
        // The nodes its code of these symbols handed out are handed out too:
        // the new code runs the splits the old one ran.
        std::unordered_map<const hip::ggml::Tensor *, size_t> nodeIndex;
        for (size_t j = 0; j < graph->split.nodes.size(); ++j)
          nodeIndex.emplace(graph->split.nodes[j], j);
        for (int32_t i : previous->sortedOutputs)
          if (static_cast<size_t>(i) < graph->description.originals.size())
            if (auto found = nodeIndex.find(
                    graph->description.originals[static_cast<size_t>(i)]);
                found != nodeIndex.end())
              graph->split.exported[found->second] = true;
        const capture::SymbolSpec spec = captured->symbols;
        captured = capture::captureSplit(graph->split, graph->tensors, &spec);
      }
      if (staticShapes) {
        if (logging())
          std::fprintf(
              stderr,
              "hipep_backend: split %s compiled with static shapes: %s\n",
              job.requestedSignature.substr(0, 12).c_str(),
              staticReason.c_str());
        graph->split.exported = originalExported;
        captured =
            capture::captureSplit(graph->split, graph->tensors, &staticSymbols);
        job.key = job.requestedSignature;
        job.dynamic = false;
        job.symbols.clear();
        job.directory = job.requestedSignature;
      }
    } else {
      captured =
          capture::captureSplit(graph->split, graph->tensors, &staticSymbols);
    }
  } catch (const hip::ggml::Error &e) {
    refused = true;
    error = std::string("capture failed: ") + e.what();
  } catch (const std::exception &e) {
    error = std::string("capture failed: ") + e.what();
  }
  if (!captured) {
    job.key = job.requestedSignature;
    job.dynamic = false;
    finish(job, nullptr, error, refused);
    return;
  }
  std::shared_ptr<Compiled> code = build(job, *captured, error, refused);
  finish(job, code, error, refused);
  if (!job.dynamic)
    return;
  // The new dynamic-shape code is derived from this split; should it be
  // refused, or its guard still not fit the split, the split is compiled with
  // static shapes.
  if (code && canRun(*code, graph->description))
    return;
  if (logging()) {
    std::string fitError;
    if (code && code->shapes)
      code->shapes->fits(graph->description, &fitError);
    std::fprintf(stderr,
                 "hipep_backend: split %s compiled with static shapes: its "
                 "dynamic-shape code %s\n",
                 job.requestedSignature.substr(0, 12).c_str(),
                 code      ? ("does not fit it: " + fitError).c_str()
                 : refused ? "was refused"
                           : "failed");
  }
  job.key = job.directory = job.requestedSignature;
  job.dynamic = false;
  job.symbols.clear();
  refused = false;
  {
    // finish() made the split that asked unknown again: it is being compiled.
    std::shared_ptr<SignatureEntry> entry = signatureEntryOf(job.key);
    std::lock_guard<std::mutex> lock(mutex_);
    if (entry->state == SignatureEntry::State::Unknown)
      entry->state = SignatureEntry::State::Compiling;
  }
  try {
    captured = nullptr;
    graph = std::make_unique<Graph>(job.desc->get());
    captured =
        capture::captureSplit(graph->split, graph->tensors, &staticSymbols);
    code = build(job, *captured, error, refused);
  } catch (const hip::ggml::Error &e) {
    code = nullptr;
    refused = true;
    error = std::string("capture failed: ") + e.what();
  } catch (const std::exception &e) {
    code = nullptr;
    error = std::string("capture failed: ") + e.what();
  }
  finish(job, code, error, refused);
}

void Engine::finish(const Job &job, std::shared_ptr<Compiled> code,
                    const std::string &error, bool refused) {
  const fs::path cache(cacheDir_);
  if (job.dynamic) {
    const std::string name = job.key.substr(1);
    std::shared_ptr<DynamicCode> dynamic = dynamicCodeOf(name);
    std::string refusedSymbols;
    std::string replaced;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (code) {
        // The code of these symbols: in place of the earlier generation's,
        // which it covers, beside the others'.
        if (DynamicCode::Variant *existing = dynamic->variantFor(job.symbols)) {
          replaced = existing->directory;
          *existing = {code, job.symbols, job.directory};
        } else {
          dynamic->variants.push_back({code, job.symbols, job.directory});
        }
      }
      // The split that asked: run by this code if it fits, else asked again.
      if (auto requested = signatureEntries_.find(job.requestedSignature);
          requested != signatureEntries_.end() &&
          requested->second->state == SignatureEntry::State::Compiling)
        requested->second->state = SignatureEntry::State::Unknown;
    }
    if (code) {
      // Code of the replaced generation still running here, or in another
      // process, keeps its mapped files.
      std::error_code ec;
      if (!replaced.empty())
        fs::remove_all(cache / replaced, ec);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      (refused ? dynamic->refused : dynamic->failed).insert(job.symbols);
      for (const std::string &r : dynamic->refused)
        refusedSymbols += r + "\n";
    }
    if (refused)
      writeText(cache / (job.key + ".refused"), refusedSymbols);
    if (logging())
      std::fprintf(stderr, "hipep_backend: dynamic-shape code %s %s: %s\n",
                   name.substr(0, 12).c_str(), refused ? "refused" : "failed",
                   error.c_str());
    return;
  }
  std::shared_ptr<SignatureEntry> entry = signatureEntryOf(job.key);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    entry->code = code;
    entry->state =
        code ? SignatureEntry::State::Ready : SignatureEntry::State::Failed;
    entry->error = error;
  }
  // A size of a structure its dynamic-shape code did not fit: loaded with
  // that code from now on (dynamicCodeOf).
  if (code && !job.dynamicSignature.empty() && preloadSizes() > 0)
    recordStaticSize(cache, job.dynamicSignature, job.key);
  if (!code) {
    if (refused)
      std::ofstream(cache / (job.key + ".failed")) << error << "\n";
    // Its dynamic-shape code failed it first: the structure has no code.
    if (!job.dynamicSignature.empty()) {
      std::shared_ptr<DynamicCode> dynamic =
          dynamicCodeOf(job.dynamicSignature);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        dynamic->failure = error;
      }
      if (refused)
        std::ofstream(cache / ("d" + job.dynamicSignature + ".failed"))
            << error << "\n";
    }
    if (logging())
      std::fprintf(stderr, "hipep_backend: split %s %s: %s\n",
                   job.key.substr(0, 12).c_str(),
                   refused ? "refused" : "failed", error.c_str());
  }
}

void Engine::worker() {
  while (true) {
    Job job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (stopping_) {
        queue_.clear();
        return;
      }
      job = std::move(queue_.front());
      queue_.pop_front();
    }
    process(std::move(job));
  }
}

std::shared_ptr<Compiled> Engine::build(const Job &job,
                                        const capture::SplitCapture &captured,
                                        std::string &error, bool &refused) {
  refused = false;
  const fs::path cache(cacheDir_);
  const fs::path directory = cache / job.directory;
  const fs::path work = cache / (job.directory + ".work." + uniqueSuffix());
  std::error_code ec;
  fs::remove_all(work, ec);
  fs::create_directories(work, ec);
  if (ec) {
    error = "cannot make " + work.string() + ": " + ec.message();
    return nullptr;
  }
  const auto start = std::chrono::steady_clock::now();
  // The split's code, LLVM bitcode.
  bool ok = true;
  try {
    CurrentDevice current(device_);
    capture::compileSplit(captured, work.string(), dumping(), cacheDir_);
  } catch (const hip::ggml::Error &e) {
    ok = false;
    refused = true;
    error = std::string("compile failed: ") + e.what();
  } catch (const std::exception &e) {
    ok = false;
    error = std::string("compile failed: ") + e.what();
  }
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    ++compiles_;
    compileSeconds_ += seconds;
    if (refused)
      ++refusals_;
    else if (!ok)
      ++failures_;
  }
  if (!ok) {
    // Why is the caller's to keep (`<signature>.failed`, when refused).
    // Dumping, what the compile was given stays for a look.
    if (dumping())
      fs::rename(work,
                 cache / (job.directory + ".refused-dump." + uniqueSuffix()),
                 ec);
    else
      fs::remove_all(work, ec);
    return nullptr;
  }
  fs::rename(work, directory, ec);
  if (ec) {
    // Another process compiled it first: take its.
    fs::remove_all(work, ec);
  }
  if (logging())
    std::fprintf(stderr, "hipep_backend: %s %s compiled in %.1f s\n",
                 job.dynamic ? "dynamic-shape code" : "split",
                 job.key.substr(job.dynamic ? 1 : 0, 12).c_str(), seconds);
  return load(directory.string(), error);
}

namespace {

class RuntimePreparation {
public:
  static RuntimePreparation &get() {
    static RuntimePreparation preparation;
    return preparation;
  }

  void start() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (started_ || done_)
      return;
    if (!librariesLoaded_) {
      std::fprintf(stderr, "hipep_backend: the runtime's libraries could not "
                           "be loaded\n");
      done_ = true;
      return;
    }
    std::fprintf(
        stderr, "hipep_backend: compiling the runtime in the background ...\n");
    started_ = true;
    thread_ = std::thread([this] {
      const auto start = std::chrono::steady_clock::now();
      const bool ready = LlvmIrJit::prepareSharedRuntime();
      const double seconds = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
      std::fprintf(stderr,
                   ready ? "hipep_backend: the runtime compiled in %.1f s\n"
                         : "hipep_backend: the runtime could not be compiled "
                           "(%.1f s)\n",
                   seconds);
      std::lock_guard<std::mutex> lock(mutex_);
      done_ = true;
      finished_.notify_all();
    });
  }

  void wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!started_ || done_)
      return;
    const auto start = std::chrono::steady_clock::now();
    finished_.wait(lock, [this] { return done_; });
    std::fprintf(
        stderr,
        "hipep_backend: the first code waited %.1f s for the "
        "runtime\n",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count());
  }

  /// Waits for the compile, if under way.
  void join() {
    std::thread thread;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      thread = std::move(thread_);
    }
    if (thread.joinable())
      thread.join();
  }

  ~RuntimePreparation() {
    // Before LLVM's own statics go: a process that exits while it compiles
    // waits for it.
    join();
  }

private:
  // Its libraries as it is made, on the thread that asks: their loading runs
  // constructors that call HIP, which must not race the compile's HIP calls
  // under the loader's lock. And what is made later is destroyed first at
  // exit: the wait for the compile comes before LLVM closes the libraries
  // (its handles are a static their loading makes), which the compile looks
  // its symbols up in.
  RuntimePreparation()
      : librariesLoaded_(LlvmIrJit::loadSharedRuntimeLibraries()) {}

  const bool librariesLoaded_;
  std::mutex mutex_;
  std::condition_variable finished_;
  std::thread thread_;
  bool started_ = false;
  bool done_ = false;
};

/// Waits for the runtime's compile as its thread ends.
struct RuntimeWaitAtExit {
  ~RuntimeWaitAtExit() { RuntimePreparation::get().join(); }
};

} // namespace

void prepareRuntime() {
  RuntimePreparation::get().start();
  // A process that exits while the runtime compiles: exit() runs its
  // thread's thread-locals' destructors before any static's, and this one
  // waits for the compile - which also uses statics LLVM makes as it goes
  // (SelectionDAG's value types), made after RuntimePreparation and so
  // destroyed before it.
  static thread_local RuntimeWaitAtExit wait;
  (void)wait;
}

void waitForRuntime() { RuntimePreparation::get().wait(); }

void loadRuntimeLibraries() { (void)RuntimePreparation::get(); }

std::shared_ptr<Compiled> Engine::load(const std::string &directory,
                                       std::string &error) {
  const fs::path dir(directory);
  std::vector<uint8_t> bitcode;
  {
    std::ifstream in(dir / "model.bc", std::ios::binary);
    bitcode.assign(std::istreambuf_iterator<char>(in),
                   std::istreambuf_iterator<char>());
  }
  if (bitcode.empty()) {
    error = "cannot read model.bc";
    return nullptr;
  }
  if (hipSetDevice(device_) != hipSuccess) {
    error = "cannot select HIP device " + std::to_string(device_);
    return nullptr;
  }
  auto code = std::make_shared<Compiled>();
  // In-process, as the execution provider loads its models, the kernel
  // libraries found beside this library - but the runtime's bitcode compiled
  // once for every split's code, not once each.
  waitForRuntime();
  code->jit = LlvmIrJit::createSharingRuntime(bitcode, "split");
  if (!code->jit) {
    error = "the code cannot be JIT-loaded";
    return nullptr;
  }
  auto init = code->jit->get_method<int, void **, void *, const void *>(
      abi::kInferenceInit);
  auto metadataJson =
      code->jit->get_method<const char *>(abi::kInferenceGetMetadataJson);
  code->compute =
      code->jit->get_method<int, void *, span_t *>(abi::kInferenceCompute);
  code->cleanup = code->jit->get_method<int, void *>(abi::kInferenceCleanup);
  code->beginCompute =
      code->jit->get_method<void, void *>(abi::kRuntimeBeginCompute);
  code->setOutputAllocator =
      code->jit->get_method<void, void *, const output_allocator_t *>(
          abi::kSetOutputAllocator);
  code->deferCompletion =
      code->jit->get_method<int, void *>(abi::kStateDeferCompletion);
  code->finishCompletion =
      code->jit->get_method<int, void *>(abi::kStateFinishCompletion);
  code->getStream = code->jit->get_method<void *, void *>(abi::kStateGetStream);
  if (!init || !metadataJson || !code->compute || !code->cleanup ||
      !code->setOutputAllocator) {
    error = "the code lacks an artifact entry point";
    return nullptr;
  }
  code->files =
      std::make_unique<mlir::hip::DiskFileSystem>(dir.string().c_str());
  if (int status = init(&code->state, code->files.get(), nullptr);
      status != 0) {
    code->state = nullptr;
    error = "inference_init failed: " + std::to_string(status);
    return nullptr;
  }

  llvm::Expected<llvm::json::Value> metadataDocument =
      llvm::json::parse(metadataJson());
  if (!metadataDocument) {
    error = "the artifact's metadata: " +
            llvm::toString(metadataDocument.takeError());
    return nullptr;
  }
  const llvm::json::Object *metadata = metadataDocument->getAsObject();
  // What running it takes of the split, which the code carries
  // (SplitCompiler.h).
  const auto *infoText = static_cast<const char *>(
      code->jit->lookup_raw(capture::kSplitInfoSymbol));
  llvm::Expected<llvm::json::Value> infoDocument =
      infoText ? llvm::json::parse(infoText)
               : llvm::Expected<llvm::json::Value>(nullptr);
  if (!infoDocument) {
    error = "the code's split information: " +
            llvm::toString(infoDocument.takeError());
    return nullptr;
  }
  const llvm::json::Object *info = infoDocument->getAsObject();
  const llvm::json::Object *bindings =
      info != nullptr ? info->getObject("bindings") : nullptr;
  if (metadata == nullptr || bindings == nullptr) {
    error = "the code carries no metadata or no split information";
    return nullptr;
  }
  const llvm::json::Array empty;
  const auto arrayOr = [&](const llvm::json::Object &o, llvm::StringRef key) {
    const llvm::json::Array *array = o.getArray(key);
    return array != nullptr ? array : &empty;
  };
  for (const llvm::json::Value &value : *arrayOr(*metadata, "inputs")) {
    std::vector<int64_t> shape;
    int64_t elementSize = 4;
    if (const llvm::json::Object *t = value.getAsObject()) {
      for (const llvm::json::Value &e : *arrayOr(*t, "shape"))
        shape.push_back(e.getAsInteger().value_or(0));
      elementSize = t->getInteger("element_size").value_or(4);
    }
    code->inputShapes.push_back(std::move(shape));
    code->inputElementSizes.push_back(elementSize);
  }
  for (const llvm::json::Value &i : *arrayOr(*bindings, "inputs"))
    code->inputs.push_back(static_cast<int32_t>(i.getAsInteger().value_or(-1)));
  for (const llvm::json::Value &i : *arrayOr(*bindings, "outputs"))
    code->outputs.push_back(
        static_cast<int32_t>(i.getAsInteger().value_or(-1)));
  code->sortedOutputs = code->outputs;
  std::sort(code->sortedOutputs.begin(), code->sortedOutputs.end());
  const size_t outputs = arrayOr(*metadata, "outputs")->size();
  if (code->inputs.size() != code->inputShapes.size() ||
      code->outputs.size() != outputs) {
    error = "the code's inputs and outputs are not the split's tensors";
    return nullptr;
  }
  code->donatedFrom.assign(code->outputs.size(), -1);
  for (const llvm::json::Value &value : *arrayOr(*bindings, "donated")) {
    const llvm::json::Array *pair = value.getAsArray();
    if (pair == nullptr || pair->size() != 2)
      continue;
    const int64_t output = (*pair)[0].getAsInteger().value_or(-1);
    if (output >= 0 && static_cast<size_t>(output) < code->donatedFrom.size())
      code->donatedFrom[output] =
          static_cast<int>((*pair)[1].getAsInteger().value_or(-1));
  }
  if (const llvm::json::Value *shapes = info->get("shapes")) {
    try {
      code->shapes = std::make_shared<capture::SplitShapes>(*shapes);
    } catch (const std::exception &e) {
      error = std::string("the code's shapes: ") + e.what();
      return nullptr;
    }
  }
  if (const llvm::json::Value *symbols = info->get("symbols");
      symbols != nullptr && symbols->getAsObject() != nullptr)
    code->symbols = printJson(*symbols);
  return code;
}

namespace {

/// Hands each output the memory the caller gave its tensor (the artifact's
/// output allocator).
struct TensorOutputs {
  const std::vector<size_t> &bytes;
  const std::vector<void *> &targets;
  std::string mismatch;

  static void *allocate(void *self, int64_t outputIndex, const int64_t *shape,
                        int64_t rank, int64_t elementSize) {
    auto &outputs = *static_cast<TensorOutputs *>(self);
    const auto index = static_cast<size_t>(outputIndex);
    if (outputIndex < 0 || index >= outputs.bytes.size())
      return nullptr;
    size_t bytes = static_cast<size_t>(elementSize);
    for (int64_t i = 0; i < rank; ++i)
      bytes *= static_cast<size_t>(shape[i]);
    if (bytes != outputs.bytes[index] || outputs.targets[index] == nullptr) {
      outputs.mismatch = "output " + std::to_string(index) + ": " +
                         std::to_string(bytes) + " bytes newHandle, " +
                         std::to_string(outputs.bytes[index]) + " allocated";
      return nullptr;
    }
    return outputs.targets[index];
  }
};

/// `data`, of at least `bytes` (and 256), all zero.
bool ensureZeroed(void *&data, size_t &capacity, size_t bytes) {
  if (capacity >= bytes)
    return true;
  if (data)
    (void)hipFree(data);
  data = nullptr;
  capacity = 0;
  bytes = std::max<size_t>(bytes, 256);
  if (hipMalloc(&data, bytes) != hipSuccess) {
    data = nullptr;
    return false;
  }
  capacity = bytes;
  return hipMemset(data, 0, bytes) == hipSuccess;
}

bool overlaps(const void *a, size_t aBytes, const void *b, size_t bBytes) {
  const auto *x = static_cast<const char *>(a);
  const auto *y = static_cast<const char *>(b);
  return x < y + bBytes && y < x + aBytes;
}

} // namespace

bool Engine::planRun(const hipep_backend_code &handle, void *const *data,
                     std::string &error) {
  const Compiled &code = *handle.compiled;
  Compiled::RunPlan &plan = code.plan;
  const SplitDescription &description = handle.description;
  const auto tensor = [&](int32_t index) -> const SplitDescription::Tensor & {
    return description.tensors.at(static_cast<size_t>(index));
  };
  const auto isPadded = [&](int32_t index) {
    return std::binary_search(handle.padded.begin(), handle.padded.end(),
                              index);
  };
  plan.valid = false;
  std::vector<std::vector<int64_t>> &shapes = plan.shapes;
  std::vector<tensor_t> &inputs = plan.inputs;
  shapes.assign(code.inputs.size(), {});
  inputs.assign(code.inputs.size(), tensor_t{});
  // Padded inputs read one buffer of zeros, as large as the largest of
  // them.
  size_t zeroBytes = 0;
  std::vector<size_t> zeroInputs;
  for (size_t i = 0; i < code.inputs.size(); ++i) {
    shapes[i] = code.inputShapes[i];
    const size_t rank = shapes[i].size();
    inputs[i].element_size = static_cast<size_t>(code.inputElementSizes[i]);
    inputs[i].memory_type = mlir_compilation::TENSOR_MEMORY_GPU;
    const SplitDescription::Tensor &described = tensor(code.inputs[i]);
    // A symbolic code's dynamic extents are the tensor's.
    for (size_t d = 0; d < rank; ++d)
      if (shapes[i][d] < 0)
        shapes[i][d] = rank - 1 - d < 4 ? described.ne[rank - 1 - d] : 1;
    inputs[i].data = data[code.inputs[i]];
    if (isPadded(code.inputs[i])) {
      // A row of zeros (index 0 of a gathering).
      zeroBytes = std::max(zeroBytes, bytesOf(described));
      zeroInputs.push_back(i);
    }
    inputs[i].shape = shapes[i].data();
    inputs[i].rank = shapes[i].size();
  }
  if (!zeroInputs.empty()) {
    if (!ensureZeroed(code.zeros.data, code.zeros.bytes, zeroBytes)) {
      error = "cannot allocate " + std::to_string(zeroBytes) + " bytes";
      return false;
    }
    for (size_t i : zeroInputs)
      inputs[i].data = code.zeros.data;
  }
  std::vector<size_t> &bytes = plan.bytes;
  std::vector<void *> &targets = plan.targets;
  std::vector<size_t> &staged = plan.staged;
  bytes.clear();
  targets.clear();
  staged.clear();
  code.staging.resize(code.outputs.size());
  for (size_t o = 0; o < code.outputs.size(); ++o) {
    void *target = data[code.outputs[o]];
    size_t size = bytesOf(tensor(code.outputs[o]));
    // A state leaves as all of it, also where the write it is named by wrote
    // part of it (rows written by parts, which the code writes as one, or a
    // copy into some of a recurrent state's slots): as its storage, an input
    // of the code the write views.
    if (const int32_t state = tensor(code.outputs[o]).viewSrc;
        (tensor(code.outputs[o]).op == "SET_ROWS" ||
         tensor(code.outputs[o]).op == "CPY") &&
        state >= 0 &&
        std::find(code.inputs.begin(), code.inputs.end(), state) !=
            code.inputs.end()) {
      target = data[state];
      size = bytesOf(tensor(state));
    }
    bytes.push_back(size);
    Compiled::Staging &buffer = code.staging[o];
    const auto stage = [&]() {
      if (buffer.bytes >= size)
        return true;
      if (buffer.data)
        (void)hipFree(buffer.data);
      buffer = {};
      if (hipMalloc(&buffer.data, size) != hipSuccess) {
        buffer.data = nullptr;
        error = "cannot allocate " + std::to_string(size) + " bytes";
        return false;
      }
      buffer.bytes = size;
      return true;
    };
    // A node dynamic-shape code hands out but this split does not, or one of
    // no elements: ggml may have put another tensor over it. Written aside.
    if (!tensor(code.outputs[o]).output || isPadded(code.outputs[o])) {
      if (!stage())
        return false;
      targets.push_back(buffer.data);
      continue;
    }
    if (const int from = code.donatedFrom[o]; from >= 0) {
      // A cache's rows written through a view of all of it.
      if (target == data[code.inputs[from]] &&
          size == bytesOf(tensor(code.inputs[from]))) {
        targets.push_back(target);
        continue;
      }
    }
    bool aliased = false;
    for (size_t i = 0; i < inputs.size() && !aliased; ++i)
      aliased =
          code.inputs[i] >= 0 && overlaps(target, size, inputs[i].data,
                                          bytesOf(tensor(code.inputs[i])));
    if (!aliased) {
      targets.push_back(target);
      continue;
    }
    if (!stage())
      return false;
    targets.push_back(buffer.data);
    staged.push_back(o);
  }
  plan.handle = &handle;
  plan.data.assign(data, data + description.tensors.size());
  plan.valid = true;
  return true;
}

bool Engine::synchronize(const hipep_backend_code &handle, std::string &error) {
  const Compiled &code = *handle.compiled;
  std::lock_guard<std::mutex> lock(code.runMutex);
  if (hipSetDevice(device_) != hipSuccess) {
    error = "cannot select HIP device " + std::to_string(device_);
    return false;
  }
  if (code.inFlight == &handle)
    code.finishRun();
  if (!handle.asyncError)
    return true;
  error = "asynchronous inference failed: " + std::to_string(handle.asyncError);
  handle.asyncError = 0;
  return false;
}

bool Engine::run(const hipep_backend_code &handle, void *const *data,
                 void *stream, std::string &error) {
  if (!runOnce(handle, data, stream, error))
    return false;
  // After the run, its code's lock let go: a split warmed up may share it.
  if (!warmUpStarted_.exchange(true))
    warmUp(handle, data);
  return true;
}

bool Engine::runOnce(const hipep_backend_code &handle, void *const *data,
                     void *stream, std::string &error) {
  const Compiled &code = *handle.compiled;
  std::lock_guard<std::mutex> lock(code.runMutex);
  if (hipSetDevice(device_) != hipSuccess) {
    error = "cannot select HIP device " + std::to_string(device_);
    return false;
  }
  handle.ran = true;
  // The host's side of a run (the shapes it hands the code, its staging) is
  // the code's one: a run waits for the code's last before it. Done already
  // whenever the caller has waited for its stream since.
  code.finishRun();
  // A decode step runs the code over the tensors where the last one had
  // them: what it hands the code is worked out again only when one moved.
  Compiled::RunPlan &plan = code.plan;
  const size_t tensorCount = handle.description.tensors.size();
  if (!plan.valid || plan.handle != &handle ||
      plan.data.size() != tensorCount ||
      !std::equal(plan.data.begin(), plan.data.end(), data)) {
    if (!planRun(handle, data, error))
      return false;
  }
  // On a caller's stream the run is ordered after its work and its later
  // work after the run, by events: nothing waits on the host.
  const bool async = stream != nullptr;
  if (async) {
    if (!code.deferCompletion || !code.finishCompletion || !code.getStream ||
        (!code.before &&
         hipEventCreateWithFlags(&code.before, hipEventDisableTiming) !=
             hipSuccess) ||
        (!code.after &&
         hipEventCreateWithFlags(&code.after, hipEventDisableTiming) !=
             hipSuccess)) {
      error = "cannot run the code asynchronously";
      return false;
    }
  }
  const auto codeStream = static_cast<hipStream_t>(
      code.getStream ? code.getStream(code.state) : nullptr);
  if (async && (hipEventRecord(code.before, static_cast<hipStream_t>(stream)) !=
                    hipSuccess ||
                hipStreamWaitEvent(codeStream, code.before, 0) != hipSuccess)) {
    error = "cannot order the run after the caller's stream";
    return false;
  }
  if (async && code.deferCompletion(code.state) != 0) {
    error = "cannot defer completion";
    return false;
  }
  const auto drainFailure = [&]() {
    if (async)
      (void)code.finishCompletion(code.state);
    else
      (void)hipStreamSynchronize(codeStream);
    return false;
  };
  std::vector<tensor_t> &inputs = plan.inputs;
  const std::vector<size_t> &bytes = plan.bytes;
  const std::vector<void *> &targets = plan.targets;
  const std::vector<size_t> &staged = plan.staged;
  TensorOutputs tensorOutputs{bytes, targets, {}};
  const output_allocator_t allocator{&tensorOutputs, &TensorOutputs::allocate};
  code.setOutputAllocator(code.state, &allocator);
  if (code.beginCompute)
    code.beginCompute(code.state);
  span_t span{inputs.data(), inputs.size()};
  const int status = code.compute(code.state, &span);
  code.setOutputAllocator(code.state, nullptr);
  // An output the code could not be handed was not written, whatever the
  // code returned.
  if (status != 0 || !tensorOutputs.mismatch.empty()) {
    error =
        "inference_compute failed: " + std::to_string(status) +
        (tensorOutputs.mismatch.empty() ? ""
                                        : " (" + tensorOutputs.mismatch + ")");
    return drainFailure();
  }
  // inference_compute returns with its stream synchronized, unless the code
  // leaves completion to its caller: then the copies follow on its stream.
  for (size_t o : staged)
    if (hipMemcpyAsync(data[code.outputs[o]], targets[o], bytes[o],
                       hipMemcpyDeviceToDevice, codeStream) != hipSuccess) {
      error = "cannot copy output " + std::to_string(o);
      return drainFailure();
    }
  if (async) {
    if (hipEventRecord(code.after, codeStream) != hipSuccess ||
        hipStreamWaitEvent(static_cast<hipStream_t>(stream), code.after, 0) !=
            hipSuccess) {
      error = "cannot order the caller's stream after the run";
      return drainFailure();
    }
    code.inFlight = &handle;
  } else if (hipStreamSynchronize(codeStream) != hipSuccess) {
    // The caller's next work may be on a stream that does not wait for this
    // one: the run is done when it is.
    error = "the run's copies did not finish";
    return false;
  }
  return true;
}

namespace {

/// The most a warm-up's buffer takes: a code whose tensors but the weights
/// need more is not warmed.
constexpr size_t kMaxWarmUpBytes = size_t{1} << 30;

/// Where the regions of a warm-up's buffer start: a multiple of this.
constexpr size_t kWarmUpAlign = 256;

/// The ggml types of an attention mask, and the bits of -inf in each.
constexpr int32_t kGgmlF32 = 0, kGgmlF16 = 1;
constexpr uint32_t kNegativeInfinityF32 = 0xff800000u;
constexpr uint16_t kNegativeInfinityF16 = 0xfc00u;

/// The leaves `description`'s attentions read their masks from (through
/// views and copies): of a warm-up's zeros, a mask would let every query see
/// every slot of the cache - a whole context's attention for each.
std::set<int32_t> maskLeaves(const SplitDescription &description) {
  const std::vector<SplitDescription::Tensor> &tensors = description.tensors;
  constexpr int kMaskSource = 3; // FLASH_ATTN_EXT: q, k, v, mask, sinks
  std::set<int32_t> leaves;
  for (const SplitDescription::Tensor &tensor : tensors) {
    if (tensor.op != "FLASH_ATTN_EXT")
      continue;
    int32_t index = tensor.src[kMaskSource];
    while (index >= 0) {
      const SplitDescription::Tensor &source =
          tensors.at(static_cast<size_t>(index));
      if (source.viewSrc >= 0) {
        index = source.viewSrc;
      } else if (source.op == "CPY" || source.op == "CONT") {
        index = source.src[0];
      } else {
        if (source.op == "NONE" && !source.weight &&
            (source.type == kGgmlF32 || source.type == kGgmlF16))
          leaves.insert(index);
        break;
      }
    }
  }
  return leaves;
}

/// A weight the first run read: its tensor there, and where it was.
struct WarmUpWeight {
  const SplitDescription::Tensor *tensor = nullptr;
  void *data = nullptr;
};

/// Whether `weight`, read by the first run, is `tensor`: one context serves
/// every model on a device, and their weights' names repeat (blk.0...).
bool sameWeight(const WarmUpWeight &weight,
                const SplitDescription::Tensor &tensor) {
  return weight.tensor->type == tensor.type &&
         std::equal(std::begin(tensor.ne), std::end(tensor.ne),
                    std::begin(weight.tensor->ne)) &&
         std::equal(std::begin(tensor.nb), std::end(tensor.nb),
                    std::begin(weight.tensor->nb));
}

/// Where a warm-up of a code finds its split's tensors, and what it fills
/// in first.
struct WarmUpLayout {
  std::vector<void *> data;
  /// The buffer the tensors but the weights are in: the caches and states
  /// the split updates in place at its start, each over the others (their
  /// values garbled, nothing more); then each other leaf it reads at a place
  /// of its own (indices, positions: no write may turn them into ones out of
  /// range); then the nodes it computes, each over the others (an output over
  /// an input would be written aside, into a buffer its code then keeps);
  /// the masks last.
  size_t bytes = 0;
  /// The masks: where each is, and its tensor.
  std::vector<std::pair<size_t, int32_t>> masks;
};

/// The layout of a warm-up of `description`'s code: a weight (or a view of
/// one) where `weights` has it, any other tensor in `buffer` (with `buffer`
/// null, only the sizes) as WarmUpLayout says, at its view's offset. Nothing
/// when a weight is not in `weights`, or is there of another type or shape.
std::optional<WarmUpLayout>
warmUpLayout(const SplitDescription &description,
             const std::map<std::string, WarmUpWeight> &weights, char *buffer) {
  const std::vector<SplitDescription::Tensor> &tensors = description.tensors;
  const std::set<int32_t> masks = maskLeaves(description);
  const auto aligned = [](size_t bytes) {
    return (bytes + kWarmUpAlign - 1) / kWarmUpAlign * kWarmUpAlign;
  };
  const auto tensorAt = [&](int32_t index) -> const SplitDescription::Tensor & {
    return tensors.at(static_cast<size_t>(index));
  };
  // ggml's view of a view is one of the first tensor, at the sum offset.
  const auto rootOf = [&](size_t index) {
    return tensors[index].viewSrc >= 0 ? tensors[index].viewSrc
                                       : static_cast<int32_t>(index);
  };
  const auto endOf = [&](size_t index) {
    return (tensors[index].viewSrc >= 0 ? tensors[index].viewOffs : 0) +
           bytesOf(tensors[index]);
  };
  // How far each root is read, and the caches' and the nodes' extents.
  std::map<int32_t, size_t> inputEnds;
  size_t cacheBytes = 0, nodeBytes = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    const int32_t root = rootOf(i);
    const SplitDescription::Tensor &rootTensor = tensorAt(root);
    if (rootTensor.weight || masks.count(root))
      continue;
    if (rootTensor.op != "NONE")
      nodeBytes = std::max(nodeBytes, endOf(i));
    else if (rootTensor.cache)
      cacheBytes = std::max(cacheBytes, endOf(i));
    else
      inputEnds[root] = std::max(inputEnds[root], endOf(i));
  }
  std::map<int32_t, size_t> starts;
  size_t end = cacheBytes;
  for (const auto &[root, bytes] : inputEnds) {
    starts[root] = aligned(end);
    end = starts[root] + bytes;
  }
  const size_t nodeStart = aligned(end);
  WarmUpLayout layout;
  layout.bytes = nodeStart + nodeBytes;
  for (int32_t mask : masks) {
    starts[mask] = aligned(layout.bytes);
    layout.masks.emplace_back(starts[mask], mask);
    layout.bytes = starts[mask] + bytesOf(tensorAt(mask));
  }
  layout.data.assign(tensors.size(), nullptr);
  for (size_t i = 0; i < tensors.size(); ++i) {
    const int32_t root = rootOf(i);
    const SplitDescription::Tensor &rootTensor = tensorAt(root);
    const size_t offset = tensors[i].viewSrc >= 0 ? tensors[i].viewOffs : 0;
    if (rootTensor.weight) {
      auto found = weights.find(rootTensor.name);
      if (found == weights.end() || !sameWeight(found->second, rootTensor))
        return std::nullopt;
      layout.data[i] = static_cast<char *>(found->second.data) + offset;
      continue;
    }
    auto own = starts.find(root);
    const size_t start = own != starts.end()       ? own->second
                         : rootTensor.op != "NONE" ? nodeStart
                                                   : 0;
    layout.data[i] = buffer ? buffer + start + offset : nullptr;
  }
  return layout;
}

/// `layout`'s buffer as a warm-up reads it: zeros (indices and positions in
/// range), and masks that let each query see the first slot alone, as a
/// fresh sequence's first token's.
bool fillWarmUp(const SplitDescription &description, const WarmUpLayout &layout,
                char *buffer) {
  if (hipMemset(buffer, 0, layout.bytes) != hipSuccess)
    return false;
  for (const auto &[offset, index] : layout.masks) {
    const SplitDescription::Tensor &mask =
        description.tensors.at(static_cast<size_t>(index));
    const size_t rows =
        static_cast<size_t>(mask.ne[1] * mask.ne[2] * mask.ne[3]);
    const size_t elements = static_cast<size_t>(mask.ne[0]) * rows;
    // Rows one after another (a leaf is dense): the first slot of each
    // seen, the others hidden.
    if (mask.nb[2] != mask.nb[1] * static_cast<size_t>(mask.ne[1]) ||
        mask.nb[3] != mask.nb[2] * static_cast<size_t>(mask.ne[2]))
      continue;
    void *start = buffer + offset;
    const hipError_t hidden =
        mask.type == kGgmlF32
            ? hipMemsetD32(reinterpret_cast<hipDeviceptr_t>(start),
                           static_cast<int>(kNegativeInfinityF32), elements)
            : hipMemsetD16(reinterpret_cast<hipDeviceptr_t>(start),
                           kNegativeInfinityF16, elements);
    if (hidden != hipSuccess ||
        hipMemset2D(start, mask.nb[1], 0, mask.nb[0], rows) != hipSuccess)
      return false;
  }
  return true;
}

} // namespace

void Engine::warmUp(const hipep_backend_code &first, void *const *data) {
  if (environment("HIPEP_BACKEND_WARMUP", "1") == "0")
    return;
  std::vector<const hipep_backend_code *> handles;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    handles.swap(unrun_);
  }
  // The weights the first run read, and where, by name.
  std::map<std::string, WarmUpWeight> weights;
  const std::vector<SplitDescription::Tensor> &read = first.description.tensors;
  for (size_t i = 0; i < read.size(); ++i)
    if (read[i].weight && read[i].viewSrc < 0)
      weights.emplace(read[i].name, WarmUpWeight{&read[i], data[i]});
  // Each split not run yet whose weights (the same tensors) the first run
  // read.
  std::set<const hipep_backend_code *> seen;
  std::vector<const hipep_backend_code *> warmed;
  size_t bufferBytes = 256, unread = 0, large = 0;
  for (const hipep_backend_code *handle : handles) {
    if (handle->ran || !seen.insert(handle).second)
      continue;
    std::optional<WarmUpLayout> layout =
        warmUpLayout(handle->description, weights, nullptr);
    if (!layout) {
      ++unread;
      continue;
    }
    if (layout->bytes > kMaxWarmUpBytes) {
      ++large;
      continue;
    }
    warmed.push_back(handle);
    bufferBytes = std::max(bufferBytes, layout->bytes);
  }
  if (logging() && (unread || large))
    std::fprintf(stderr,
                 "hipep_backend: not warmed up: %zu codes reading weights the "
                 "first run did not, %zu needing more than %zu MiB\n",
                 unread, large, kMaxWarmUpBytes >> 20);
  if (warmed.empty())
    return;
  const auto start = std::chrono::steady_clock::now();
  char *buffer = nullptr;
  if (hipMalloc(reinterpret_cast<void **>(&buffer), bufferBytes) !=
      hipSuccess) {
    (void)hipGetLastError();
    return;
  }
  size_t done = 0;
  for (const hipep_backend_code *handle : warmed) {
    WarmUpLayout layout = *warmUpLayout(handle->description, weights, buffer);
    std::string error;
    if (!fillWarmUp(handle->description, layout, buffer) ||
        !runOnce(*handle, layout.data.data(), nullptr, error)) {
      (void)hipGetLastError();
      if (logging())
        std::fprintf(stderr, "hipep_backend: warming up a code failed: %s\n",
                     error.c_str());
    } else {
      ++done;
    }
    // Its next run works out where the caller's tensors are.
    std::lock_guard<std::mutex> lock(handle->compiled->runMutex);
    handle->compiled->plan.valid = false;
  }
  (void)hipFree(buffer);
  if (logging())
    std::fprintf(
        stderr, "hipep_backend: %zu codes warmed up in %.1f s\n", done,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count());
}

bool Engine::supports(const hipep_backend_split_desc &desc) const {
  // The encodings were asked on device_ once; nothing here asks the device.
  return hipep_backend::supports(desc, packedEncodings_);
}

} // namespace hipep_backend
