/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "PackedCompiler.h"
#include "PackedSchedules.h"
#include "PackedToolchain.h"
#include "PreparedProjection.h"
#include "RecipeCompiler.h"
#include "ScheduleForwarding.h"
#include "Utf8Path.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <map>
#include <memory>
#include <mutex>
#include <optional>

using namespace llvm;
namespace fs = std::filesystem;
namespace mlir::hip::loom {
namespace {
/// The file of the module that holds the compiler: the optimizer or HIP-EP's
/// shared library.
fs::path compilerModule() {
#ifdef _WIN32
  HMODULE module = nullptr;
  if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                              GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                          reinterpret_cast<LPCWSTR>(&compilerModule), &module))
    return {};
  std::wstring name(MAX_PATH, L'\0');
  for (;;) {
    DWORD length = GetModuleFileNameW(module, name.data(),
                                      static_cast<DWORD>(name.size()));
    if (length == 0)
      return {};
    if (length < name.size()) {
      name.resize(length);
      return fs::path(name);
    }
    name.resize(name.size() * 2);
  }
#else
  Dl_info info{};
  if (!dladdr(reinterpret_cast<const void *>(&compilerModule), &info) ||
      !info.dli_fname)
    return {};
  return fs::path(info.dli_fname);
#endif
}

fs::path compilerPackage() {
  fs::path binary = compilerModule();
  if (binary.empty())
    return {};
  std::error_code ec;
  auto dir = fs::weakly_canonical(binary, ec).parent_path();
  for (unsigned i = 0; !ec && i < 4 && dir.has_parent_path();
       ++i, dir = dir.parent_path()) {
    auto package = dir / "share" / "hip-ep" / "loom";
    if (fs::is_regular_file(package / "toolchain.json", ec))
      return package;
    ec.clear();
  }
  return {};
}
Expected<std::unique_ptr<MemoryBuffer>> readFile(const fs::path &path) {
  auto buffer = MemoryBuffer::getFile(utf8(path), false, false);
  if (!buffer)
    return createFileError(utf8(path), buffer.getError());
  return std::move(*buffer);
}

// Resolve paths relative to the recipe package without changing the EP
// process's working directory (other models may compile concurrently).
Error addRecipeFlags(const fs::path &recipes, StringRef filename,
                     std::vector<RecipeArgument> &args) {
  auto flags = readFile(recipes / filename.str());
  if (!flags)
    return flags.takeError();
  SmallVector<StringRef> lines;
  (*flags)->getBuffer().split(lines, '\n');
  for (auto line : lines) {
    line = line.trim();
    if (line.empty() || line.starts_with("#"))
      continue;
    auto [option, value] = line.split('=');
    if (option == "--target" && !value.empty()) {
      args.push_back({RecipeArgument::Kind::Literal, line.str(), {}});
    } else if ((option == "--library" || option == "--config-file") &&
               !value.empty()) {
      args.push_back({RecipeArgument::Kind::PackagePath,
                      "recipes/" + value.str(), option.str() + "="});
    } else {
      return createStringError("unsupported flag in %s: %s",
                               filename.str().c_str(), line.str().c_str());
    }
  }
  return Error::success();
}

/// The recipe flags for a processor's architecture family: RDNA3 (gfx11) or
/// RDNA4 (gfx12), matching the generic targets the flag files declare.
Expected<std::string> familyFlags(StringRef processor) {
  if (processor.starts_with("gfx11"))
    return std::string("rdna3.flags");
  if (processor.starts_with("gfx12"))
    return std::string("rdna4.flags");
  return createStringError("no Loom packed-matmul recipes for processor %s",
                           processor.str().c_str());
}

/// Whether a recipe decodes the GGUF type id |format|.
bool hasDecoder(int64_t format) {
  switch (format) {
#define HIP_LOOM_PACKED_DECODER(NAME, TYPE, BYTES, ELEMENTS, PAIRED)           \
  case TYPE:                                                                   \
    return true;
#include "Formats.def"
#undef HIP_LOOM_PACKED_DECODER
  default:
    return false;
  }
}

/// The parsed schedule table at |path|. The installed package is verified
/// against hashes built into the compiler, so each table is parsed once per
/// process instead of once per projection.
Expected<std::shared_ptr<const json::Value>>
scheduleTable(const fs::path &path) {
  static std::mutex mutex;
  static std::map<std::string, std::shared_ptr<const json::Value>> tables;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = tables.find(utf8(path));
  if (it != tables.end())
    return it->second;
  auto raw = readFile(path);
  if (!raw)
    return raw.takeError();
  auto table = json::parse((*raw)->getBuffer());
  if (!table)
    return table.takeError();
  auto parsed = std::make_shared<const json::Value>(std::move(*table));
  tables.emplace(utf8(path), parsed);
  return parsed;
}

/// The packaged schedules of every processor: its table, its preference
/// library per output storage and its rules (Schedules/schedules.cmake).
fs::path packedScheduleDirectory(const fs::path &recipes) {
  return recipes / "matmul" / "schedules" / "targets";
}

/// Generate a forwarding library when a nearby measured shape has ranges.
Expected<std::string> makeScheduleForwarding(const fs::path &recipes,
                                             const ProjectionSpec &spec) {
  auto table = scheduleTable(packedScheduleDirectory(recipes) /
                             (spec.processor + ".lut.json"));
  if (!table)
    return table.takeError();
  // Every entry must run this encoding, whichever one the shape selects.
  if (auto err = checkScheduleTable(**table, spec.storage, spec.blockElements))
    return std::move(err);
  auto group = nearestScheduleGroup(**table, packedSchedulePolicy(spec.storage),
                                    spec.n, spec.k);
  if (!group)
    return group.takeError();
  // A nearest group without ranges is a measured shape where the built-in
  // schedule won at every M; its library defines no functions to forward to,
  // so the shape keeps the built-in schedule too.
  if (!*group || (*group)->configs.empty())
    return std::string();
  return scheduleForwarding(spec.storage, spec.n, spec.k, **group,
                            packedScheduleFamilies(spec.storage, **group));
}

} // namespace

Error checkPackedProcessor(StringRef processor,
                           ArrayRef<StringRef> toolchainProcessors) {
  // Recipes first: a toolchain target without them must not be admitted.
  if (auto family = familyFlags(processor); !family)
    return family.takeError();
  if (llvm::is_contained(toolchainProcessors, processor))
    return Error::success();
  return createStringError(
      "the Loom package was not built for processor %s (supported: %s)",
      processor.str().c_str(), llvm::join(toolchainProcessors, ", ").c_str());
}

Error checkPackedProcessor(StringRef processor) {
  SmallVector<StringRef> toolchain(std::begin(packedProcessors),
                                   std::end(packedProcessors));
  return checkPackedProcessor(processor, toolchain);
}

Expected<fs::path> verifiedCompilerPackage() {
  auto root = compilerPackage();
  if (root.empty())
    return createStringError("cannot locate installed Loom compiler package");
  for (const auto &file : packedCompilerFiles) {
    auto bytes = readFile(root / file.path);
    if (!bytes)
      return bytes.takeError();
    auto hash = SHA256::hash(arrayRefFromStringRef((*bytes)->getBuffer()));
    if (toHex(hash, true) != file.sha256)
      return createStringError(
          "installed Loom compiler package hash mismatch: %s", file.path);
  }
  return root;
}

Error checkPackedDimensions(int64_t n, int64_t k) {
  if (k <= 0 || n <= 0 || !llvm::isUInt<31>(k) || !llvm::isUInt<31>(n))
    return createStringError(
        "Loom packed K and N must fit a positive 32-bit index");
  return Error::success();
}

Expected<RecipeInvocation> makePackedInvocation(const fs::path &package,
                                                const ProjectionSpec &spec) {
  using Kind = RecipeArgument::Kind;
  if (auto err = checkPackedDimensions(spec.n, spec.k))
    return std::move(err);
  if (spec.blockElements <= 0 || spec.blockBytes <= 0 ||
      spec.k % spec.blockElements != 0 ||
      spec.packedBytes !=
          spec.n * (spec.k / spec.blockElements) * spec.blockBytes)
    return createStringError("packed weight size %lld does not match N=%lld, "
                             "K=%lld and %lld-byte blocks of %lld",
                             static_cast<long long>(spec.packedBytes),
                             static_cast<long long>(spec.n),
                             static_cast<long long>(spec.k),
                             static_cast<long long>(spec.blockBytes),
                             static_cast<long long>(spec.blockElements));
  // Refuse unsupported processors before running any tool.
  if (auto err = checkPackedProcessor(spec.processor))
    return err;
  auto family = familyFlags(spec.processor);
  if (!family)
    return family.takeError();
  auto recipes = package / "recipes";
  auto codebooks = readFile(recipes / "data/codebooks.bin");
  if (!codebooks)
    return codebooks.takeError();
  RecipeInvocation invocation;
  invocation.rootRecipe = "recipes/projection.loom";
  invocation.entry = "packed_" + spec.storage;
  invocation.prepareTarget = spec.processor;
  auto &config = invocation.inputs["config.json"];
  raw_string_ostream out(config);
  out << json::Value(
      json::Object{{"hip.board.active_cus", spec.activeCUs},
                   {"projection.format", spec.format},
                   {"projection.n", spec.n},
                   {"projection.k", spec.k},
                   {"projection.block_elements", spec.blockElements},
                   {"projection.block_bytes", spec.blockBytes},
                   {"projection.table_bytes", (*codebooks)->getBufferSize()}});
  auto &args = invocation.linkArguments;
  args = {{Kind::Literal, "--mode=link", {}},
          {Kind::Literal, invocation.entry, "--root="}};
  for (const auto &file :
       {std::string("libraries.flags"), spec.storage + ".flags", *family})
    if (auto err = addRecipeFlags(recipes, file, args))
      return err;
  // The processor's schedule library for the output storage, the same for
  // every encoding, and its hand-written rules.
  if (!hasDecoder(spec.format))
    return createStringError("no Loom decoder for GGUF type %lld",
                             static_cast<long long>(spec.format));
  const auto schedules = packedScheduleDirectory(fs::path("recipes"));
  const auto preferences =
      schedules / (spec.processor + "_" + spec.storage + ".loom");
  args.push_back({Kind::PackagePath, utf8(preferences), "--library="});
  const auto rules = schedules / (spec.processor + "_rules.loom");
  args.push_back({Kind::PackagePath, utf8(rules), "--library="});
  auto forwarding = makeScheduleForwarding(recipes, spec);
  if (!forwarding)
    return forwarding.takeError();
  if (!forwarding->empty()) {
    invocation.inputs.emplace("schedule_forwarding.loom",
                              std::move(*forwarding));
    args.push_back(
        {Kind::ScratchPath, "schedule_forwarding.loom", "--library="});
  }
  args.push_back({Kind::ScratchPath, "config.json", "--config-file="});
  args.push_back({Kind::ScratchPath, "linked.loom", "--output="});
  invocation.compileArguments = {
      {Kind::Literal, "--target=amdgpu:" + spec.processor, {}},
      {Kind::Literal, "--format=amdgpu-hsaco", {}},
      {Kind::UnitObject, {}, "--output="},
      {Kind::Literal, "--artifact-manifest=details", {}},
      {Kind::UnitManifest, {}, "--emit-artifact-manifest="}};
  return invocation;
}

Expected<CompiledProjection>
assemblePackedProjection(const fs::path &package, const ProjectionSpec &spec,
                         const RecipeOutputs &outputs) {
  auto codebooks = readFile(package / "recipes/data/codebooks.bin");
  if (!codebooks)
    return codebooks.takeError();
  auto bytes = (*codebooks)->getBuffer();
  auto prepared = readPreparedProjection(outputs, spec, bytes);
  if (!prepared)
    return prepared.takeError();
  return assembleProjection(*prepared, spec, bytes, outputs);
}

Expected<CompiledProjection>
compilePackedProjection(const fs::path &package, const ProjectionSpec &spec) {
  auto invocation = makePackedInvocation(package, spec);
  if (!invocation)
    return invocation.takeError();
  RecipeCompiler product(package, std::move(*invocation), recipeEnvironment());
  auto units = product.prepare([] { return true; });
  if (!units)
    return units.takeError();
  for (size_t unit = 0; unit < *units; ++unit)
    if (auto error = product.compileUnit(unit))
      return error;
  auto outputs = product.collect();
  if (!outputs)
    return outputs.takeError();
  return assemblePackedProjection(package, spec, *outputs);
}

} // namespace mlir::hip::loom
