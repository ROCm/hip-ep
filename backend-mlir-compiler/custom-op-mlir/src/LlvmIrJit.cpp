/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "LlvmIrJit.h"
#include "HipDevice.h"

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SmallString.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h>
#include <llvm/ExecutionEngine/JITSymbol.h>
#include <llvm/ExecutionEngine/Orc/AbsoluteSymbols.h>
#include <llvm/ExecutionEngine/Orc/CompileUtils.h>
#include <llvm/ExecutionEngine/Orc/ExecutionUtils.h>
#include <llvm/ExecutionEngine/Orc/LLJIT.h>
#include <llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h>
#include <llvm/ExecutionEngine/Orc/ThreadSafeModule.h>
#include <llvm/ExecutionEngine/SectionMemoryManager.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Path.h>
#include <llvm/Support/TargetSelect.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Support/thread.h>
#include <llvm/TargetParser/Triple.h>
#include <llvm/Transforms/Utils/SplitModule.h>

// Plugin-registry accessors (pluginBitcodeBuffers / pluginLibraries /
// pluginLibraryPaths). Provided by LibHipCompiler, which every host linking
// this lib also links (see this dir's CMakeLists).
#include "hip/Compiler/PluginRegistry.h"
#include "hip/env.h" // shared cross-platform env reader (single Win32 call)

#include <glog/logging.h>

// Per-OS runtime bitcode embedded as bytes; emitted by
// backend-mlir-compiler/custom-op-mlir/CMakeLists.txt from runtime.bc.
extern "C" const unsigned char runtime_bc_data[];
extern "C" const std::size_t runtime_bc_data_size;

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <filesystem>
#else
#include <dlfcn.h>
#endif

namespace mlir_compilation::customop {

namespace {

void ensureLLVMNativeTargetInitialized() {
  static std::once_flag once;
  std::call_once(once, []() {
    llvm::InitializeNativeTarget();
    llvm::InitializeNativeTargetAsmPrinter();
    llvm::InitializeNativeTargetAsmParser();
  });
}

constexpr unsigned kCodegenStackBytes = 64u * 1024 * 1024;

// Runs `fn` on a thread with kCodegenStackBytes of stack, waits for it, and
// returns its result. `fn` must not depend on the caller's thread-local state.
template <typename Fn> std::invoke_result_t<Fn &> runOnLargeStack(Fn &&fn) {
  std::optional<std::invoke_result_t<Fn &>> result;
  llvm::thread worker(std::optional<unsigned>(kCodegenStackBytes),
                      [&] { result.emplace(fn()); });
  worker.join();
  return std::move(*result);
}

// Runs another compiler on a large stack. Wrapping the compiler rather than
// the symbol lookups covers every path that triggers ORC's lazy codegen, and
// moves only codegen off the calling thread: JIT'd constructors and HIP calls
// stay on it, with its thread-local state.
class LargeStackCompiler final : public llvm::orc::IRCompileLayer::IRCompiler {
public:
  explicit LargeStackCompiler(std::unique_ptr<IRCompiler> compiler)
      : IRCompiler(compiler->getManglingOptions()),
        compiler_(std::move(compiler)) {}

  llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
  operator()(llvm::Module &module) override {
    return runOnLargeStack([&] { return (*compiler_)(module); });
  }

private:
  std::unique_ptr<IRCompiler> compiler_;
};

// Build the LLJITBuilder for this host.
//
// Modules are compiled by LLJIT's default compiler, on a large stack.
//
// On Windows this replaces LLJIT's default object linking layer with one whose
// memory manager reserves a single contiguous allocation per object. Without
// it, JITting a model kills the host process at random with
//
//   LLVM ERROR: IMAGE_REL_AMD64_ADDR32NB relocation requires an ordered
//               section layout
//
// Why: LLJIT picks the linker by triple (LLJITBuilderState::
// prepareForConstruction); for x86_64 the rule is
// `UseJITLink = !TT.isOSBinFormatCOFF()`, so Linux/ELF gets JITLink and
// Windows/COFF gets RuntimeDyld. MSVC-style x86_64 COFF always carries
// .pdata/.xdata SEH unwind tables whose entries are image-relative, fixed up
// with IMAGE_REL_AMD64_ADDR32NB. RuntimeDyldCOFFX86_64 resolves those against a
// *faked* __ImageBase -- the lowest section load address, cached on first use
// -- and calls report_fatal_error whenever a target lands below that base or
// more than 4 GB above it. Its own comment says the memory manager is expected
// to guarantee CodeSection < ReadOnlySection < ReadWriteSection.
//
// LLJIT's default manager is `SectionMemoryManager()`, which does not: it
// serves code / rodata / rwdata from independent VirtualAlloc slabs and
// promises neither ordering nor proximity. Whether a process survives is down
// to where ASLR put those slabs, so failures are intermittent and get likelier
// the more modules a session JITs and the more fragmented its address space
// becomes -- worst on large LLMs and on hosts that build many sessions in one
// process.
//
// The fix is SectionMemoryManager's second constructor argument. With
// ReserveAlloc = true, needsToReserveAllocationSpace() returns true,
// RuntimeDyld pre-computes the totals and calls reserveAllocationSpace, and the
// manager takes ONE mapped block and carves code, then rodata, then rwdata out
// of it in that order -- exactly the precondition RuntimeDyldCOFFX86_64
// documents. Since LLJIT builds a fresh manager per object, every RuntimeDyld
// instance then sees a contiguous, correctly ordered image whose base really is
// its lowest section.
//
// Not switching to JITLink instead: its COFF backend adds __ImageBase as a weak
// *external* symbol (COFFLinkGraphBuilder::addImageBaseSymbol) and expects the
// client to define it. Nothing in a plain LLJIT does, so it resolves to 0, the
// Pointer32NB -> Pointer32 lowering subtracts nothing, and every link fails --
// deterministically, which is worse than the status quo. Upstream's own
// COFF_addr32nb_reloc.test spells out the requirement: JITLink needs both
// `-abs __ImageBase=<addr>` and a slab reserved at that same address, i.e. a
// custom JITLinkMemoryManager, or the full COFFPlatform and the ORC runtime.
// Not worth it when one bool restores the guarantee RuntimeDyld asks for.
//
// Set HIPDNN_EP_JIT_UNRESERVED=1 to fall back to the stock LLJIT layer.

#ifdef _WIN32
// A functor rather than a lambda because LLJITBuilderState::
// ObjectLinkingLayerCreator changed arity: through LLVM 22 it is
// `(ExecutionSession &)`, from LLVM 23 it is
// `(ExecutionSession &, jitlink::JITLinkMemoryManager &)` -- the extra argument
// being of no use to an RTDyld-based layer. Supplying both call operators binds
// to either std::function without a version macro; the static_asserts below
// keep that property from rotting.
struct ReservingObjectLayerCreator {
  using Result = llvm::Expected<std::unique_ptr<llvm::orc::ObjectLayer>>;

  Result operator()(llvm::orc::ExecutionSession &es) const { return make(es); }

  Result operator()(llvm::orc::ExecutionSession &es,
                    llvm::jitlink::JITLinkMemoryManager &) const {
    return make(es);
  }

private:
  static Result make(llvm::orc::ExecutionSession &es) {
    auto get_mem_mgr = [](const llvm::MemoryBuffer &) {
      return std::make_unique<llvm::SectionMemoryManager>(
          /*MM=*/nullptr, /*ReserveAlloc=*/true);
    };
    auto layer = std::make_unique<llvm::orc::RTDyldObjectLinkingLayer>(
        es, std::move(get_mem_mgr));
    // Both are what LLJIT::createObjectLinkingLayer sets for COFF; setting a
    // creator bypasses that code, so repeat them here.
    layer->setOverrideObjectFlagsWithResponsibilityFlags(true);
    layer->setAutoClaimResponsibilityForObjectSymbols(true);
    return std::unique_ptr<llvm::orc::ObjectLayer>(std::move(layer));
  }
};

static_assert(std::is_invocable_r_v<ReservingObjectLayerCreator::Result,
                                    ReservingObjectLayerCreator,
                                    llvm::orc::ExecutionSession &>,
              "ObjectLinkingLayerCreator arity for LLVM <= 22");
static_assert(
    std::is_invocable_r_v<
        ReservingObjectLayerCreator::Result, ReservingObjectLayerCreator,
        llvm::orc::ExecutionSession &, llvm::jitlink::JITLinkMemoryManager &>,
    "ObjectLinkingLayerCreator arity for LLVM >= 23");
#endif

llvm::orc::LLJITBuilder makeLLJITBuilder() {
  llvm::orc::LLJITBuilder builder;

  builder.setCompileFunctionCreator(
      [](llvm::orc::JITTargetMachineBuilder jtmb)
          -> llvm::Expected<
              std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>> {
        auto tm = jtmb.createTargetMachine();
        if (!tm)
          return tm.takeError();
        return std::make_unique<LargeStackCompiler>(
            std::make_unique<llvm::orc::TMOwningSimpleCompiler>(
                std::move(*tm)));
      });

#ifdef _WIN32
  if (hipdnn_ep::env_enabled("HIPDNN_EP_JIT_UNRESERVED")) {
    LOG(WARNING) << "LlvmIrJit: HIPDNN_EP_JIT_UNRESERVED=1 -- using the stock "
                    "LLJIT memory manager; IMAGE_REL_AMD64_ADDR32NB aborts are "
                    "possible.";
    return builder;
  }

  builder.setObjectLinkingLayerCreator(ReservingObjectLayerCreator{});
#else
  // JITLink maps each linked object on its own, so an object's code can land
  // more than 2 GB from a symbol another object defines -- LLJIT's
  // __dso_handle, which runtime.bc's static constructors take the address
  // of. With the small code model that reference is a 32-bit PC-relative
  // fixup, and linking fails ("out of range of Delta32 fixup") once a process
  // has mapped enough: many JIT instances, or a large model's memory. The
  // large code model addresses data with 64-bit absolutes, at any distance.
  if (auto jtmb = llvm::orc::JITTargetMachineBuilder::detectHost()) {
    jtmb->setCodeModel(llvm::CodeModel::Large);
    builder.setJITTargetMachineBuilder(std::move(*jtmb));
  } else {
    llvm::consumeError(jtmb.takeError());
  }
#endif

  return builder;
}

#ifdef _WIN32

// Windows-only: the bitcode references MSVC allocator helpers and the
// std::type_info vtable that no DLL exports (the latter via std::bad_alloc
// unwind metadata, even under -fno-rtti). Define them as absolute symbols
// pointing inside this DLL. Linux resolves these from libstdc++ via the
// process search generator, so the shim is a no-op there.
llvm::Error installPlatformSymbolShims(llvm::orc::LLJIT &jit) {
  llvm::orc::SymbolMap absolute_syms;
  auto add = [&](llvm::StringRef name, void *addr) {
    absolute_syms[jit.getExecutionSession().intern(name)] =
        llvm::orc::ExecutorSymbolDef(
            llvm::orc::ExecutorAddr(reinterpret_cast<uintptr_t>(addr)),
            llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute);
  };

  void *op_new_sz =
      reinterpret_cast<void *>(static_cast<void *(*)(size_t)>(::operator new));
  void *op_delete = reinterpret_cast<void *>(
      static_cast<void (*)(void *) noexcept>(::operator delete));
  void *op_delete_sz = reinterpret_cast<void *>(
      static_cast<void (*)(void *, size_t) noexcept>(::operator delete));
  add("??2@YAPEAX_K@Z", op_new_sz);     // operator new(size_t)
  add("??3@YAXPEAX@Z", op_delete);      // operator delete(void*)
  add("??3@YAXPEAX_K@Z", op_delete_sz); // operator delete(void*, size_t)

  // Read the `std::type_info` vtable pointer out of a live polymorphic
  // instance; `typeid(int)` shares the vtable with every other
  // `type_info` in the same image (MSVC ABI).
  const std::type_info &ti = typeid(int);
  void *type_info_vtbl =
      *reinterpret_cast<void *const *>(static_cast<const void *>(&ti));
  add("??_7type_info@@6B@", type_info_vtbl);

  return jit.getMainJITDylib().define(
      llvm::orc::absoluteSymbols(std::move(absolute_syms)));
}

#else // !_WIN32

inline llvm::Error installPlatformSymbolShims(llvm::orc::LLJIT & /*jit*/) {
  return llvm::Error::success();
}

#endif // _WIN32

// Runtime facilities that require host-native state or dynamic loading are
// defined outside runtime.bc (lib/Runtime/tls_stream.cpp, roctx_shim.cpp and
// residency_budget.cpp). Register them as absolute symbols: this guarantees
// resolution without export-table/process-generator quirks, and the references
// force their archive objects into the host image (EP DLL / hip-test /
// hip-inspect).
extern "C" void *hipdnn_ep_get_current_stream(void);
extern "C" void hipdnn_ep_set_current_stream(void *stream);
extern "C" int hipdnn_ep_roctx_range_push(const char *name);
extern "C" void hipdnn_ep_roctx_range_pop(void);
extern "C" int hipdnn_ep_roctx_enabled(void);
extern "C" void hipdnn_ep_roctx_mark(const char *name);
extern "C" void hipdnn_ep_residency_budget_init(size_t budget_bytes);
extern "C" int hipdnn_ep_residency_budget_reserve(size_t bytes);
extern "C" void hipdnn_ep_residency_budget_release(size_t bytes);
extern "C" void hipdnn_ep_residency_budget_stats(size_t *budget,
                                                 size_t *reserved, size_t *peak,
                                                 size_t *rejects);
extern "C" void hipdnn_ep_qmoe_cache_register(void *owner, int device,
                                              size_t (*release)(void *,
                                                                size_t));
extern "C" void hipdnn_ep_qmoe_cache_unregister(void *owner);
extern "C" void hipdnn_ep_qmoe_cache_set_busy(void *owner, int busy);
extern "C" size_t hipdnn_ep_qmoe_cache_release_one(int device, void *preferred,
                                                   size_t bytes);

llvm::Error installRuntimeNativeShims(llvm::orc::LLJIT &jit) {
  llvm::orc::SymbolMap syms;
  auto add = [&](llvm::StringRef name, void *addr) {
    syms[jit.getExecutionSession().intern(name)] = llvm::orc::ExecutorSymbolDef(
        llvm::orc::ExecutorAddr(reinterpret_cast<uintptr_t>(addr)),
        llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute);
  };
  add("hipdnn_ep_get_current_stream",
      reinterpret_cast<void *>(&hipdnn_ep_get_current_stream));
  add("hipdnn_ep_set_current_stream",
      reinterpret_cast<void *>(&hipdnn_ep_set_current_stream));
  add("hipdnn_ep_roctx_range_push",
      reinterpret_cast<void *>(&hipdnn_ep_roctx_range_push));
  add("hipdnn_ep_roctx_range_pop",
      reinterpret_cast<void *>(&hipdnn_ep_roctx_range_pop));
  add("hipdnn_ep_roctx_enabled",
      reinterpret_cast<void *>(&hipdnn_ep_roctx_enabled));
  add("hipdnn_ep_roctx_mark", reinterpret_cast<void *>(&hipdnn_ep_roctx_mark));
  add("hipdnn_ep_residency_budget_init",
      reinterpret_cast<void *>(&hipdnn_ep_residency_budget_init));
  add("hipdnn_ep_residency_budget_reserve",
      reinterpret_cast<void *>(&hipdnn_ep_residency_budget_reserve));
  add("hipdnn_ep_residency_budget_release",
      reinterpret_cast<void *>(&hipdnn_ep_residency_budget_release));
  add("hipdnn_ep_residency_budget_stats",
      reinterpret_cast<void *>(&hipdnn_ep_residency_budget_stats));
  add("hipdnn_ep_qmoe_cache_register",
      reinterpret_cast<void *>(&hipdnn_ep_qmoe_cache_register));
  add("hipdnn_ep_qmoe_cache_unregister",
      reinterpret_cast<void *>(&hipdnn_ep_qmoe_cache_unregister));
  add("hipdnn_ep_qmoe_cache_set_busy",
      reinterpret_cast<void *>(&hipdnn_ep_qmoe_cache_set_busy));
  add("hipdnn_ep_qmoe_cache_release_one",
      reinterpret_cast<void *>(&hipdnn_ep_qmoe_cache_release_one));
  return jit.getMainJITDylib().define(
      llvm::orc::absoluteSymbols(std::move(syms)));
}

// Per-JIT atexit interposer. Static dtors registered from runtime.bc's
// @llvm.global_ctors must run before ~LlvmIrJit unmaps the JIT slab; routing
// __cxa_atexit/atexit here captures them per-JIT instead of letting them
// dangle in libc/ucrt (Linux faults in __run_exit_handlers otherwise).
struct AtexitEntry {
  void *fn;
  void *arg;
  bool has_arg; // true: __cxa_atexit shape; false: atexit shape
};

thread_local std::vector<AtexitEntry> *tls_current_atexit_list = nullptr;

extern "C" int bitcodeJitCxaAtexit(void (*fn)(void *), void *arg,
                                   void * /*dso*/) noexcept {
  if (tls_current_atexit_list && fn) {
    tls_current_atexit_list->push_back(
        {reinterpret_cast<void *>(fn), arg, /*has_arg=*/true});
  }
  return 0;
}

extern "C" int bitcodeJitAtexit(void (*fn)(void)) noexcept {
  if (tls_current_atexit_list && fn) {
    tls_current_atexit_list->push_back(
        {reinterpret_cast<void *>(fn), nullptr, /*has_arg=*/false});
  }
  return 0;
}

void defineShimOrSkip(llvm::orc::LLJIT &jit, llvm::StringRef name, void *addr) {
  llvm::orc::SymbolMap one;
  one[jit.getExecutionSession().intern(name)] = llvm::orc::ExecutorSymbolDef(
      llvm::orc::ExecutorAddr(reinterpret_cast<uintptr_t>(addr)),
      llvm::JITSymbolFlags::Exported | llvm::JITSymbolFlags::Absolute);
  auto err =
      jit.getMainJITDylib().define(llvm::orc::absoluteSymbols(std::move(one)));
  if (!err)
    return;
  // LLJIT's platform pre-defines `atexit`; skip on duplicate and let
  // its `runDestructors()` run that list during `deinitialize()`. The
  // duplicate Error type isn't stable across LLVM versions, hence the
  // string match.
  std::string msg = llvm::toString(std::move(err));
  if (msg.find("duplicate definition") == std::string::npos) {
    LOG(WARNING) << "LlvmIrJit::installAtexitShims: define " << name.str()
                 << " failed: " << msg;
  }
}

void installAtexitShims(llvm::orc::LLJIT &jit) {
  defineShimOrSkip(jit, "atexit", reinterpret_cast<void *>(&bitcodeJitAtexit));
  defineShimOrSkip(jit, "__cxa_atexit",
                   reinterpret_cast<void *>(&bitcodeJitCxaAtexit));
}

// Absolute directory of the EP DLL/SO that owns this code. Per-arch kernel
// libs install side-by-side with it, so anchoring dlopen here avoids relying
// on the loader's search path. Empty string on failure.
std::string thisModuleDirectory() {
#ifdef _WIN32
  HMODULE mod = nullptr;
  if (!::GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&installAtexitShims),
                            &mod)) {
    return {};
  }
  // LLVM's Windows library loader expects UTF-8. Do not lose non-ASCII
  // characters in a user's venv path or truncate it at MAX_PATH.
  std::vector<wchar_t> buf(32768);
  DWORD n = ::GetModuleFileNameW(mod, buf.data(),
                                 static_cast<DWORD>(buf.size()));
  if (n == 0 || n >= buf.size())
    return {};
  return std::filesystem::path(std::wstring(buf.data(), n))
      .parent_path()
      .u8string();
#else
  ::Dl_info info{};
  if (!::dladdr(reinterpret_cast<void *>(&installAtexitShims), &info) ||
      !info.dli_fname) {
    return {};
  }
  std::string path = info.dli_fname;
  auto slash = path.find_last_of('/');
  return (slash == std::string::npos) ? std::string{} : path.substr(0, slash);
#endif
}

#ifdef HIPDNN_EP_LINK_HIP_HOST
std::string genericTargetFor(llvm::StringRef arch) {
  return llvm::StringSwitch<std::string>(arch)
      .Cases({"gfx900", "gfx902", "gfx904", "gfx906", "gfx909", "gfx90c"},
             "gfx9-generic")
      .Cases({"gfx942", "gfx950"}, "gfx9-4-generic")
      .Cases({"gfx1010", "gfx1011", "gfx1012", "gfx1013"}, "gfx10-1-generic")
      .Cases({"gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035",
              "gfx1036"},
             "gfx10-3-generic")
      .Cases({"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151",
              "gfx1152", "gfx1153"},
             "gfx11-generic")
      .Cases({"gfx1170", "gfx1171", "gfx1172"}, "gfx11-7-generic")
      .Cases({"gfx1200", "gfx1201"}, "gfx12-generic")
      .Default("");
}
#endif // HIPDNN_EP_LINK_HIP_HOST

// Resolve a plugin's addLibrary() argument to a file on disk. Accepts a path
// that already exists as-is, or a bare name resolved against the plugin's
// addLibraryPath() dirs using the platform's library naming (mirroring what the
// native lld-link path resolves). Empty string when nothing matches.
std::string resolvePluginLibrary(llvm::StringRef nameOrPath,
                                 llvm::ArrayRef<std::string> searchPaths) {
  if (llvm::sys::fs::exists(nameOrPath))
    return nameOrPath.str();

  std::string name = nameOrPath.str();
  std::vector<std::string> candidates;
#ifdef _WIN32
  candidates = {name + ".dll", name + ".lib"};
#else
  candidates = {"lib" + name + ".so", "lib" + name + ".a"};
#endif
  for (const std::string &dir : searchPaths) {
    for (const std::string &cand : candidates) {
      llvm::SmallString<256> full(dir);
      llvm::sys::path::append(full, cand);
      if (llvm::sys::fs::exists(full))
        return std::string(full.data(), full.size());
    }
  }
  return {};
}

// A shared library is loaded into the JIT via DynamicLibrarySearchGenerator; a
// static archive via StaticLibraryDefinitionGenerator. Dispatch on extension.
bool isSharedLibraryFile(llvm::StringRef path) {
#ifdef _WIN32
  return path.ends_with_insensitive(".dll");
#else
  return path.ends_with(".so") || path.contains(".so.");
#endif
}

#ifdef _WIN32
// Load a packaged DLL with its own directory in the dependency search scope.
// LLVM's ordinary Load() does not supply these flags; Python's
// os.add_dll_directory alone is insufficient for that native loading path.
llvm::Expected<std::unique_ptr<llvm::orc::DynamicLibrarySearchGenerator>>
loadBundledLibrary(const std::string &path, char global_prefix) {
  const auto wide_path = std::filesystem::u8path(path);
  HMODULE module = ::LoadLibraryExW(
      wide_path.c_str(), nullptr,
      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
  if (!module) {
    const DWORD code = ::GetLastError();
    return llvm::make_error<llvm::StringError>(
        "LoadLibraryExW(" + path + ") failed (Win32 error " +
            std::to_string(code) + ")",
        llvm::inconvertibleErrorCode());
  }

  // Register this already mapped absolute path with ORC. LLVM owns the
  // permanent loader reference; balance our temporary preload reference.
  auto gen = llvm::orc::DynamicLibrarySearchGenerator::Load(
      path.c_str(), global_prefix);
  ::FreeLibrary(module);
  return gen;
}
#endif

// Install symbol search generators on the JIT's main JITDylib, in priority
// order: per-OS ROCm libs, the per-arch kernel DLL/SO, plugin-contributed
// libraries, then the process image.
// The kernel DLL is added before the process generator so its hip_* launchers
// win over any look-alike symbol in another loaded module. Returns false only
// when a mandatory load fails.
bool installSearchGenerators(llvm::orc::LLJIT &jit) {
  auto &jd = jit.getMainJITDylib();
  const char global_prefix = jit.getDataLayout().getGlobalPrefix();

#ifdef _WIN32
  // Experimental local memory profiling. The sidecar intercepts four HIP
  // allocation APIs; absent this explicit environment variable, no change.
  if (const char *counter = std::getenv("HIP_EP_PROFILE_ALLOCATOR_DLL")) {
    auto gen =
        llvm::orc::DynamicLibrarySearchGenerator::Load(counter, global_prefix);
    if (!gen) {
      LOG(ERROR) << "Allocation profiler load failed: "
                 << llvm::toString(gen.takeError());
      return false;
    }
    jd.addGenerator(std::move(*gen));
  }
#endif

  std::string last_load_error;
  auto loadFirst = [&](llvm::ArrayRef<const char *> names) {
    for (const char *lib : names) {
      auto gen =
          llvm::orc::DynamicLibrarySearchGenerator::Load(lib, global_prefix);
      if (!gen) {
        last_load_error = llvm::toString(gen.takeError());
        continue;
      }
      jd.addGenerator(std::move(*gen));
      return true;
    }
    return false;
  };

  // ROCm libs the runtime calls into (the EP only imports amdhip64 directly).
  // A missing lib is tolerated: a model that never touches it still JITs.
  const std::vector<std::vector<const char *>> rocm_libs = {
#ifdef _WIN32
      {"hipblaslt.dll", "libhipblaslt.dll"},
#else
      {"libhipblaslt.so"},
#endif
  };
  for (const std::vector<const char *> &names : rocm_libs) {
#ifdef _WIN32
    // The installed wheel ships hipBLASLt (and Origami/TensileLite)
    // alongside hipgpu.dll. Prefer that matched set to any SDK on PATH.
    // hip-test and other split SDK builds can still use the legacy search
    // when neither DLL is present next to the executable.
    const std::string module_dir = thisModuleDirectory();
    bool bundled = false;
    bool loaded = false;
    std::string errors;
    if (!module_dir.empty()) {
      for (const char *name : names) {
        llvm::SmallString<256> candidate(module_dir);
        llvm::sys::path::append(candidate, name);
        if (!llvm::sys::fs::exists(candidate))
          continue;
        bundled = true;
        const std::string path(candidate.data(), candidate.size());
        auto gen = loadBundledLibrary(path, global_prefix);
        if (!gen) {
          if (!errors.empty())
            errors += "; ";
          errors += path + ": " + llvm::toString(gen.takeError());
          continue;
        }
        jd.addGenerator(std::move(*gen));
        loaded = true;
        if (hipdnn_ep::env_enabled("HIPDNN_EP_DEBUG"))
          LOG(INFO) << "LlvmIrJit: using bundled ROCm library " << path;
        break;
      }
    }
    if (loaded)
      continue;
    if (bundled) {
      // A broken wheel must not silently bind to an incompatible SDK.
      LOG(ERROR) << "LlvmIrJit: bundled ROCm library load failed: " << errors;
      return false;
    }
#endif
    if (loadFirst(names))
      continue;
    std::string tried;
    for (const char *lib : names) {
      if (!tried.empty())
        tried += ", ";
      tried += lib;
    }
    if (hipdnn_ep::env_enabled("HIPDNN_EP_DEBUG")) {
      LOG(WARNING) << "LlvmIrJit: Load(" << tried
                   << ") failed: " << last_load_error
                   << "; models needing it will fail at lookup.";
    }
  }

#ifdef HIPDNN_EP_LOAD_KERNEL_DLLS
  {
    const std::string arch = selectedHipDeviceArch();
    std::string tried;
    bool loaded = false;
    for (const std::string &kernel_lib : customKernelLibraryCandidates(arch)) {
      auto gen = llvm::orc::DynamicLibrarySearchGenerator::Load(
          kernel_lib.c_str(), global_prefix);
      if (!gen) {
        if (!tried.empty()) {
          tried += ", ";
        }
        tried += llvm::sys::path::filename(kernel_lib).str() + " (" +
                 llvm::toString(gen.takeError()) + ")";
        continue;
      }
      jd.addGenerator(std::move(*gen));
      loaded = true;
      break;
    }
    if (!loaded) {
      LOG(ERROR) << "LlvmIrJit: no custom kernel library loadable for arch="
                 << arch << " in " << thisModuleDirectory() << "; tried "
                 << tried;
      return false;
    }
  }
#endif // HIPDNN_EP_LOAD_KERNEL_DLLS

  // Plugin-contributed libraries (addLibrary / addLibraryPath): load each so a
  // plugin's kernel/host symbols resolve, the same way the in-tree
  // custom_kernels dylib is loaded above -- a shared lib via
  // DynamicLibrarySearchGenerator, a static archive via
  // StaticLibraryDefinitionGenerator. Added before the process generator so a
  // plugin symbol is preferred over a coincidental process-image look-alike.
  // No-op when no plugin contributed a library.
  {
    // SmallVector<std::string> binds to the ArrayRef parameter directly.
    auto searchPaths = ::hip::compiler::pluginLibraryPaths();
    for (llvm::StringRef lib : ::hip::compiler::pluginLibraries()) {
      std::string file = resolvePluginLibrary(lib, searchPaths);
      if (file.empty()) {
        LOG(WARNING) << "LlvmIrJit: plugin library '" << lib.str()
                     << "' not found on its search paths; symbols it provides "
                        "will fail at lookup.";
        continue;
      }
      if (isSharedLibraryFile(file)) {
        auto gen = llvm::orc::DynamicLibrarySearchGenerator::Load(
            file.c_str(), global_prefix);
        if (!gen) {
          LOG(ERROR) << "LlvmIrJit: plugin library Load(" << file
                     << ") failed: " << llvm::toString(gen.takeError());
          return false;
        }
        jd.addGenerator(std::move(*gen));
      } else {
        auto gen = llvm::orc::StaticLibraryDefinitionGenerator::Load(
            jit.getObjLinkingLayer(), file.c_str());
        if (!gen) {
          LOG(ERROR) << "LlvmIrJit: plugin static library Load(" << file
                     << ") failed: " << llvm::toString(gen.takeError());
          return false;
        }
        jd.addGenerator(std::move(*gen));
      }
    }
  }

#ifdef _WIN32
  // Pin the C runtime to the shared UCRT before the process generator (ORC
  // tries generators in add-order). Binds the runtime's stdio family to the
  // same UCRT that owns the stderr/_iob FILE; otherwise the process search
  // picks legacy msvcrt.dll's fputs over a ucrtbase FILE -> heap corruption
  // under perf=1. Match this build's CRT: debug (/MTd, /MDd; _DEBUG) ships
  // ucrtbased.dll, release ships ucrtbase.dll. operator new/delete and
  // type_info stay pinned to the EP DLL via the absolute shims (which outrank
  // generators), so the C++ heap is untouched.
#ifdef _DEBUG
  constexpr const char *kUcrtDll = "ucrtbased.dll";
#else
  constexpr const char *kUcrtDll = "ucrtbase.dll";
#endif
  if (auto ucrt = llvm::orc::DynamicLibrarySearchGenerator::Load(
          kUcrtDll, global_prefix)) {
    jd.addGenerator(std::move(*ucrt));
  } else {
    LOG(INFO) << "LlvmIrJit: Load(" << kUcrtDll
              << ") failed: " << llvm::toString(ucrt.takeError())
              << "; stdio may bind to a foreign CRT under perf=1.";
  }
#endif // _WIN32

  // Process image: EP DLL, amdhip64, the libs above, the CRT, ORT, ...
  auto gen = llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(
      global_prefix);
  if (!gen) {
    LOG(ERROR) << "LlvmIrJit: process search generator failed: "
               << llvm::toString(gen.takeError());
    return false;
  }
  jd.addGenerator(std::move(*gen));
  return true;
}

// The JIT createSharingRuntime's modules share: runtime.bc and plugin bitcode
// in its main JITDylib, initialized once. Never destroyed - the runtime's
// static state outlives every module - and used under its mutex.
struct SharedRuntimeJit {
  std::unique_ptr<llvm::orc::LLJIT> jit;
  std::vector<AtexitEntry> atexit_dtors;
  std::mutex mutex;
  unsigned next_dylib = 0;
};

// Parses a .bc blob into `ctx` and stamps the JIT's host triple/datalayout
// onto it. The per-model module is emitted with both stripped (see
// LLVMBackend::emitLlvmIr); without the stamp IRCompileLayer rejects it.
std::unique_ptr<llvm::Module> parseAndStamp(llvm::orc::LLJIT &jit,
                                            llvm::LLVMContext &ctx,
                                            llvm::StringRef bytes,
                                            const std::string &name) {
  auto buf = llvm::MemoryBuffer::getMemBufferCopy(bytes, name);
  auto mod_or_err = llvm::parseBitcodeFile(buf->getMemBufferRef(), ctx);
  if (!mod_or_err) {
    LOG(ERROR) << "LlvmIrJit: parse " << name
               << " failed: " << llvm::toString(mod_or_err.takeError());
    return nullptr;
  }
  auto mod = std::move(*mod_or_err);
  mod->setSourceFileName(name);
  mod->setDataLayout(jit.getDataLayout());
  mod->setTargetTriple(jit.getTargetTriple());
  return mod;
}

// The parts the shared runtime is compiled in, each on a thread: as many as
// the host has cores, at most eight.
unsigned runtimeParts() {
  return std::clamp(std::thread::hardware_concurrency(), 1u, 8u);
}

// What createSharingRuntime's modules are named with: their compiler tells
// them from the runtime's by it.
constexpr llvm::StringLiteral kModelModulePrefix = "model.";

// Compiles the shared JIT's modules, each on the thread that materializes
// it. A model's module (createSharingRuntime) is host code that hands its
// tensors to kernels and runtime calls, which run no faster for an
// optimizing code generator, and compiles in a fraction of the time without
// one; the runtime's is compiled as it always is. Only a model's module needs
// a large stack: its functions grow with the model, the runtime's do not, and
// the runtime's parts compile on several threads at once.
class ByModuleCompiler final : public llvm::orc::IRCompileLayer::IRCompiler {
public:
  explicit ByModuleCompiler(llvm::orc::JITTargetMachineBuilder jtmb)
      : IRCompiler(
            llvm::orc::irManglingOptionsFromTargetOptions(jtmb.getOptions())),
        runtime_(jtmb), model_(withoutOptimization(jtmb)) {}

  llvm::Expected<std::unique_ptr<llvm::MemoryBuffer>>
  operator()(llvm::Module &module) override {
    if (llvm::StringRef(module.getModuleIdentifier())
            .starts_with(kModelModulePrefix))
      return runOnLargeStack([&] { return model_(module); });
    return runtime_(module);
  }

private:
  static llvm::orc::JITTargetMachineBuilder
  withoutOptimization(llvm::orc::JITTargetMachineBuilder jtmb) {
    jtmb.setCodeGenOptLevel(llvm::CodeGenOptLevel::None);
    return jtmb;
  }

  llvm::orc::ConcurrentIRCompiler runtime_;
  llvm::orc::ConcurrentIRCompiler model_;
};

// `module` (in a context of its own) as `parts` modules of a few functions
// each, each in a context of its own, so that they compile at once. Its
// local symbols are made hidden external ones, which its other parts link
// against.
std::vector<llvm::orc::ThreadSafeModule>
splitForThreads(llvm::orc::LLJIT &jit, std::unique_ptr<llvm::Module> module,
                unsigned parts) {
  std::vector<llvm::orc::ThreadSafeModule> result;
  const std::string name = module->getModuleIdentifier();
  unsigned index = 0;
  llvm::SplitModule(
      *module, parts,
      [&](std::unique_ptr<llvm::Module> part) {
        // Through bitcode: a module cannot leave its context otherwise.
        llvm::SmallVector<char, 0> bytes;
        {
          llvm::raw_svector_ostream out(bytes);
          llvm::WriteBitcodeToFile(*part, out);
        }
        auto context = std::make_unique<llvm::LLVMContext>();
        auto reparsed = parseAndStamp(
            jit, *context, llvm::StringRef(bytes.data(), bytes.size()),
            name + "#" + std::to_string(index++));
        if (reparsed)
          result.emplace_back(std::move(reparsed), std::move(context));
      },
      /*PreserveLocals=*/false);
  if (result.size() != index)
    result.clear();
  return result;
}

// The shared JIT and the libraries its modules link against, made on first
// use; null when it cannot be. Loading a library may run its constructors - a
// kernel library's registering its code with HIP, under the loader's lock -
// which must not race the HIP calls of the thread that asks: that thread
// loads them, and only the runtime's compile goes elsewhere.
llvm::orc::LLJIT *sharedJitWithLibraries() {
  static llvm::orc::LLJIT *shared = []() -> llvm::orc::LLJIT * {
    ensureLLVMNativeTargetInitialized();
    llvm::orc::LLJITBuilder builder = makeLLJITBuilder();
    // The runtime in parts compiled on threads of their own; and each
    // module made by createSharingRuntime by its compiler.
    builder.setNumCompileThreads(runtimeParts());
    builder.setCompileFunctionCreator(
        [](llvm::orc::JITTargetMachineBuilder jtmb)
            -> llvm::Expected<
                std::unique_ptr<llvm::orc::IRCompileLayer::IRCompiler>> {
          return std::make_unique<ByModuleCompiler>(std::move(jtmb));
        });
    auto jit_or_err = builder.create();
    if (!jit_or_err) {
      LOG(ERROR) << "LlvmIrJit: LLJITBuilder failed: "
                 << llvm::toString(jit_or_err.takeError());
      return nullptr;
    }
    auto jit = std::move(*jit_or_err);
    if (auto err = installPlatformSymbolShims(*jit)) {
      LOG(ERROR) << "LlvmIrJit: platform symbol shims failed: "
                 << llvm::toString(std::move(err));
      return nullptr;
    }
    installAtexitShims(*jit);
    if (auto err = installRuntimeNativeShims(*jit)) {
      LOG(ERROR) << "LlvmIrJit: runtime native shims failed: "
                 << llvm::toString(std::move(err));
      return nullptr;
    }
    if (!installSearchGenerators(*jit))
      return nullptr;
    return jit.release();
  }();
  return shared;
}

// The shared JIT with the runtime compiled and initialized, made on first
// use; null when it cannot be.
SharedRuntimeJit *sharedRuntimeJit() {
  static SharedRuntimeJit *shared = []() -> SharedRuntimeJit * {
    llvm::orc::LLJIT *jit = sharedJitWithLibraries();
    if (jit == nullptr)
      return nullptr;
    if (runtime_bc_data_size == 0) {
      LOG(ERROR) << "LlvmIrJit: embedded runtime.bc is empty";
      return nullptr;
    }

    // runtime.bc in parts, and plugin bitcode, each in a context of its own:
    // modules of one context compile one at a time.
    std::vector<llvm::orc::ThreadSafeModule> modules;
    {
      auto context = std::make_unique<llvm::LLVMContext>();
      auto runtime = parseAndStamp(
          *jit, *context,
          llvm::StringRef(reinterpret_cast<const char *>(runtime_bc_data),
                          runtime_bc_data_size),
          "runtime.bc");
      if (!runtime)
        return nullptr;
      modules = splitForThreads(*jit, std::move(runtime), runtimeParts());
      if (modules.empty()) {
        LOG(ERROR) << "LlvmIrJit: runtime.bc cannot be split";
        return nullptr;
      }
    }
    unsigned idx = 0;
    for (const auto &buf : ::hip::compiler::pluginBitcodeBuffers()) {
      auto context = std::make_unique<llvm::LLVMContext>();
      auto plugin = parseAndStamp(
          *jit, *context,
          llvm::StringRef(static_cast<const char *>(buf.data), buf.sizeBytes),
          "plugin." + std::to_string(idx++) + ".bc");
      if (!plugin)
        return nullptr;
      modules.emplace_back(std::move(plugin), std::move(context));
    }
    for (auto &module : modules) {
      if (auto err = jit->addIRModule(std::move(module))) {
        LOG(ERROR) << "LlvmIrJit: addIRModule(runtime) failed: "
                   << llvm::toString(std::move(err));
        return nullptr;
      }
    }

    auto *result = new SharedRuntimeJit();
    auto *prev_atexit_list = tls_current_atexit_list;
    tls_current_atexit_list = &result->atexit_dtors;
    auto init_err = jit->initialize(jit->getMainJITDylib());
    tls_current_atexit_list = prev_atexit_list;
    if (init_err) {
      LOG(ERROR) << "LlvmIrJit: initialize (runtime global_ctors) failed: "
                 << llvm::toString(std::move(init_err));
      delete result;
      return nullptr;
    }
    result->jit.reset(jit);
    return result;
  }();
  return shared;
}

} // namespace

#ifdef HIPDNN_EP_LINK_HIP_HOST
std::vector<std::string>
customKernelLibraryCandidates(const std::string &arch) {
  std::vector<std::string> archs{arch};
  if (std::string generic = genericTargetFor(arch); !generic.empty()) {
    archs.push_back(std::move(generic));
  }

  const std::string dir = thisModuleDirectory();
  std::vector<std::string> paths;
  for (const std::string &candidate_arch : archs) {
#ifdef _WIN32
    const std::string basename = "custom_kernels_" + candidate_arch + ".dll";
    const char sep = '\\';
#else
    const std::string basename = "libcustom_kernels_" + candidate_arch + ".so";
    const char sep = '/';
#endif
    std::string kernel_lib = dir;
    if (!kernel_lib.empty()) {
      kernel_lib.push_back(sep);
    }
    paths.push_back(kernel_lib + basename);
  }
  return paths;
}
#endif // HIPDNN_EP_LINK_HIP_HOST

// PImpl keeps the LLVM ORC headers out of LlvmIrJit.h.
struct LlvmIrJit::Impl {
  std::unique_ptr<llvm::orc::LLJIT> jit;
  std::vector<AtexitEntry> atexit_dtors;
  bool initialized = false;
  // createSharingRuntime: the module's own JITDylib in the shared JIT.
  SharedRuntimeJit *shared = nullptr;
  llvm::orc::JITDylib *dylib = nullptr;
};

LlvmIrJit::LlvmIrJit() : impl_(std::make_unique<Impl>()) {}

LlvmIrJit::~LlvmIrJit() {
  if (impl_ && impl_->shared && impl_->dylib) {
    // The module's own dtors, then its JITDylib; the runtime stays.
    for (auto it = impl_->atexit_dtors.rbegin();
         it != impl_->atexit_dtors.rend(); ++it) {
      if (!it->fn)
        continue;
      if (it->has_arg) {
        reinterpret_cast<void (*)(void *)>(it->fn)(it->arg);
      } else {
        reinterpret_cast<void (*)(void)>(it->fn)();
      }
    }
    impl_->atexit_dtors.clear();
    std::lock_guard<std::mutex> lock(impl_->shared->mutex);
    if (auto err = impl_->shared->jit->getExecutionSession().removeJITDylib(
            *impl_->dylib)) {
      LOG(WARNING) << "LlvmIrJit::~LlvmIrJit: removeJITDylib failed: "
                   << llvm::toString(std::move(err));
    }
    return;
  }
  if (impl_ && impl_->jit && impl_->initialized) {
    // LIFO-drain JIT'd dtors before the slab unmaps in LLJIT teardown.
    for (auto it = impl_->atexit_dtors.rbegin();
         it != impl_->atexit_dtors.rend(); ++it) {
      if (!it->fn)
        continue;
      if (it->has_arg) {
        reinterpret_cast<void (*)(void *)>(it->fn)(it->arg);
      } else {
        reinterpret_cast<void (*)(void)>(it->fn)();
      }
    }
    impl_->atexit_dtors.clear();

    if (auto err = impl_->jit->deinitialize(impl_->jit->getMainJITDylib())) {
      LOG(WARNING) << "LlvmIrJit::~LlvmIrJit: deinitialize failed: "
                   << llvm::toString(std::move(err));
    }
  }
}

std::unique_ptr<LlvmIrJit>
LlvmIrJit::create(const std::vector<uint8_t> &bitcode,
                  const std::string &module_name) {
  ensureLLVMNativeTargetInitialized();

  // LLJIT auto-selects the object linking layer by triple
  // (LLJITBuilderState::prepareForConstruction): RuntimeDyld on Windows
  // (x86_64 COFF), JITLink on Linux (x86_64 ELF). Both are linked in (see this
  // dir's CMakeLists) for that reason. makeLLJITBuilder keeps that choice but
  // fixes the Windows memory layout; see the comment there.
  auto jit_or_err = makeLLJITBuilder().create();
  if (!jit_or_err) {
    LOG(ERROR) << "LlvmIrJit::create: LLJITBuilder failed: "
               << llvm::toString(jit_or_err.takeError());
    return nullptr;
  }
  auto jit = std::move(*jit_or_err);

  if (auto err = installPlatformSymbolShims(*jit)) {
    LOG(ERROR) << "LlvmIrJit::create: platform symbol shims failed: "
               << llvm::toString(std::move(err));
    return nullptr;
  }
  installAtexitShims(*jit);

  if (auto err = installRuntimeNativeShims(*jit)) {
    LOG(ERROR) << "LlvmIrJit::create: runtime native shims failed: "
               << llvm::toString(std::move(err));
    return nullptr;
  }

  if (!installSearchGenerators(*jit))
    return nullptr;

  // runtime.bc and the per-model bitcode share one LLVMContext so cross-module
  // type identity holds (LLVM interns types per-context).
  if (runtime_bc_data_size == 0) {
    LOG(ERROR) << "LlvmIrJit::create: embedded runtime.bc is empty -- EP DLL "
                  "built without Clang; per-model hipdnn_ep_runtime_* symbols "
                  "have nowhere to resolve. Rebuild with Clang.";
    return nullptr;
  }

  auto context = std::make_unique<llvm::LLVMContext>();
  llvm::LLVMContext &ctx = *context;

  // Parse a .bc blob and stamp the JIT's host triple/datalayout onto it. The
  // per-model module is emitted with both stripped (see LLVMBackend::
  // emitLlvmIr); without the stamp IRCompileLayer rejects the module.
  auto parseAndStamp =
      [&](llvm::StringRef bytes,
          const std::string &name) -> std::unique_ptr<llvm::Module> {
    auto buf = llvm::MemoryBuffer::getMemBufferCopy(bytes, name);
    auto mod_or_err = llvm::parseBitcodeFile(buf->getMemBufferRef(), ctx);
    if (!mod_or_err) {
      LOG(ERROR) << "LlvmIrJit::create: parse " << name
                 << " failed: " << llvm::toString(mod_or_err.takeError());
      return nullptr;
    }
    auto mod = std::move(*mod_or_err);
    mod->setSourceFileName(name);
    mod->setDataLayout(jit->getDataLayout());
    mod->setTargetTriple(jit->getTargetTriple());
    return mod;
  };

  auto module = parseAndStamp(
      llvm::StringRef(reinterpret_cast<const char *>(bitcode.data()),
                      bitcode.size()),
      module_name);
  if (!module)
    return nullptr;

  auto runtime_module = parseAndStamp(
      llvm::StringRef(reinterpret_cast<const char *>(runtime_bc_data),
                      runtime_bc_data_size),
      "runtime.bc");
  if (!runtime_module)
    return nullptr;

  // Plugin-contributed runtime bitcode (addRuntimeBitcode): parse each into the
  // same shared context so it can be added as a sibling module alongside
  // runtime.bc below. This is what makes a plugin's wrap_* definitions resolve
  // for the JIT'd model on the default (LLVM_IR/JIT) path -- the native
  // linkRuntime merge, which links plugin bitcode too, does not run here.
  // Empty when no plugin contributed bitcode.
  std::vector<std::unique_ptr<llvm::Module>> plugin_modules;
  {
    unsigned idx = 0;
    for (const auto &buf : ::hip::compiler::pluginBitcodeBuffers()) {
      auto plugin_module = parseAndStamp(
          llvm::StringRef(static_cast<const char *>(buf.data), buf.sizeBytes),
          "plugin." + std::to_string(idx++) + ".bc");
      if (!plugin_module)
        return nullptr;
      plugin_modules.push_back(std::move(plugin_module));
    }
  }

  auto tsc = llvm::orc::ThreadSafeContext(std::move(context));

  // Add runtime first so the per-model module's external hipdnn_ep_* refs
  // resolve in the JITDylib.
  if (auto err = jit->addIRModule(
          llvm::orc::ThreadSafeModule(std::move(runtime_module), tsc))) {
    LOG(ERROR) << "LlvmIrJit::create: addIRModule(runtime) failed: "
               << llvm::toString(std::move(err));
    return nullptr;
  }
  // Then plugin bitcode, so plugin-defined wrap_* symbols are visible to the
  // per-model module too. Vendors must prefix their symbols: two modules
  // defining the same name in one JITDylib is a duplicate-definition error, so
  // the native path's OverrideFromSrc shadowing is not available under JIT.
  for (auto &plugin_module : plugin_modules) {
    if (auto err = jit->addIRModule(
            llvm::orc::ThreadSafeModule(std::move(plugin_module), tsc))) {
      LOG(ERROR) << "LlvmIrJit::create: addIRModule(plugin bitcode) failed: "
                 << llvm::toString(std::move(err));
      return nullptr;
    }
  }
  if (auto err = jit->addIRModule(
          llvm::orc::ThreadSafeModule(std::move(module), tsc))) {
    LOG(ERROR) << "LlvmIrJit::create: addIRModule failed: "
               << llvm::toString(std::move(err));
    return nullptr;
  }

  std::unique_ptr<LlvmIrJit> result(new LlvmIrJit());

  // Run @llvm.global_ctors (ORC doesn't do this automatically); skipping it
  // leaves static caches zero-filled. Scope the TLS pointer so the atexit
  // shims capture this JIT's dtor registrations into Impl::atexit_dtors.
  auto *prev_atexit_list = tls_current_atexit_list;
  tls_current_atexit_list = &result->impl_->atexit_dtors;
  auto init_err = jit->initialize(jit->getMainJITDylib());
  tls_current_atexit_list = prev_atexit_list;
  if (init_err) {
    LOG(ERROR) << "LlvmIrJit::create: initialize (global_ctors) failed: "
               << llvm::toString(std::move(init_err));
    return nullptr;
  }

  result->impl_->jit = std::move(jit);
  result->impl_->initialized = true;
  return result;
}

bool LlvmIrJit::loadSharedRuntimeLibraries() {
  return sharedJitWithLibraries() != nullptr;
}

bool LlvmIrJit::prepareSharedRuntime() { return sharedRuntimeJit() != nullptr; }

std::unique_ptr<LlvmIrJit>
LlvmIrJit::createSharingRuntime(const std::vector<uint8_t> &bitcode,
                                const std::string &module_name) {
  return createSharingRuntime(
      llvm::StringRef(reinterpret_cast<const char *>(bitcode.data()),
                      bitcode.size()),
      module_name);
}

std::unique_ptr<LlvmIrJit>
LlvmIrJit::createSharingRuntime(llvm::StringRef bitcode,
                                const std::string &module_name) {
  SharedRuntimeJit *shared = sharedRuntimeJit();
  if (!shared)
    return nullptr;
  std::lock_guard<std::mutex> lock(shared->mutex);
  llvm::orc::LLJIT &jit = *shared->jit;

  auto context = std::make_unique<llvm::LLVMContext>();
  auto module = parseAndStamp(jit, *context, bitcode,
                              (kModelModulePrefix + module_name).str());
  if (!module)
    return nullptr;

  // Its own symbols first, then the runtime's and what the main JITDylib's
  // generators find.
  auto dylib = jit.createJITDylib(module_name + "." +
                                  std::to_string(shared->next_dylib++));
  if (!dylib) {
    LOG(ERROR) << "LlvmIrJit::createSharingRuntime: createJITDylib failed: "
               << llvm::toString(dylib.takeError());
    return nullptr;
  }
  dylib->addToLinkOrder(jit.getMainJITDylib());
  if (auto err = jit.addIRModule(
          *dylib,
          llvm::orc::ThreadSafeModule(std::move(module), std::move(context)))) {
    LOG(ERROR) << "LlvmIrJit::createSharingRuntime: addIRModule failed: "
               << llvm::toString(std::move(err));
    llvm::consumeError(jit.getExecutionSession().removeJITDylib(*dylib));
    return nullptr;
  }

  std::unique_ptr<LlvmIrJit> result(new LlvmIrJit());
  auto *prev_atexit_list = tls_current_atexit_list;
  tls_current_atexit_list = &result->impl_->atexit_dtors;
  auto init_err = jit.initialize(*dylib);
  tls_current_atexit_list = prev_atexit_list;
  if (init_err) {
    LOG(ERROR) << "LlvmIrJit::createSharingRuntime: initialize failed: "
               << llvm::toString(std::move(init_err));
    llvm::consumeError(jit.getExecutionSession().removeJITDylib(*dylib));
    return nullptr;
  }
  result->impl_->shared = shared;
  result->impl_->dylib = &*dylib;
  return result;
}

void *LlvmIrJit::lookup_raw(const char *name) const {
  if (impl_ && impl_->shared && impl_->dylib && name) {
    // The module's symbols, then the runtime's (entry points it defines).
    std::lock_guard<std::mutex> lock(impl_->shared->mutex);
    llvm::orc::LLJIT &jit = *impl_->shared->jit;
    auto sym_or_err = jit.getExecutionSession().lookup(
        llvm::orc::makeJITDylibSearchOrder(
            {impl_->dylib, &jit.getMainJITDylib()}),
        jit.mangleAndIntern(name));
    if (!sym_or_err) {
      llvm::consumeError(sym_or_err.takeError());
      return nullptr;
    }
    return sym_or_err->getAddress().toPtr<void *>();
  }
  if (!impl_ || !impl_->jit || !name)
    return nullptr;

  auto sym_or_err = impl_->jit->lookup(name);
  if (!sym_or_err) {
    llvm::consumeError(sym_or_err.takeError());
    return nullptr;
  }
  return reinterpret_cast<void *>(
      static_cast<uintptr_t>(sym_or_err->getValue()));
}

} // namespace mlir_compilation::customop
