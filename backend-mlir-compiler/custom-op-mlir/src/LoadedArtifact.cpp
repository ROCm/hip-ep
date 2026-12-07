/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "LoadedArtifact.h"

#include "../../common/temp_path.hpp"
#include "LlvmIrJit.h"
#include "NativeLibrary.h"

#include <cstdio>
#include <fstream>
#include <iterator>
#include <utility>

namespace mlir_compilation::customop {

namespace {

std::string nativeExtension() {
#ifdef _WIN32
  return ".dll";
#else
  return ".so";
#endif
}

std::vector<uint8_t> readFileBytes(const std::string &path,
                                   std::string *error) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (error)
      *error = "failed to open artifact '" + path + "'";
    return {};
  }
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
}

} // namespace

LoadedArtifact::LoadedArtifact() = default;

LoadedArtifact::~LoadedArtifact() {
  // Unload the backend first (FreeLibrary/dlclose; LlvmIrJit tears
  // down the ORC JIT), then remove any temp file we spilled for Native.
  std::visit([](auto &backend) { backend.reset(); }, backend_);
  if (!temp_native_path_.empty())
    std::remove(temp_native_path_.c_str());
}

std::unique_ptr<LoadedArtifact> LoadedArtifact::createInMemory(
    const std::vector<uint8_t> &bytes, ArtifactKind kind,
    const std::string &module_name, std::string *error) {
  std::unique_ptr<LoadedArtifact> art(new LoadedArtifact());
  art->kind_ = kind;

  if (kind == ArtifactKind::LLVM_IR) {
    auto jit = LlvmIrJit::create(bytes, module_name);
    if (!jit) {
      if (error)
        *error = "LlvmIrJit::create failed for '" + module_name + "'";
      return nullptr;
    }
    art->backend_ = std::move(jit);
    return art;
  }

  // Native: NativeLibrary loads from a path, so spill the bytes to a temp
  // file. Record the path before the load so the destructor cleans it up even
  // if the load fails below.
  const std::string dll_path =
      mlir_compiler_utils::generateTempPath(nativeExtension());
  {
    std::ofstream out(dll_path, std::ios::binary);
    if (!out) {
      if (error)
        *error = "failed to create temp artifact file '" + dll_path + "'";
      return nullptr;
    }
    out.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
  }
  art->temp_native_path_ = dll_path;

  std::string reason;
  auto library = NativeLibrary::open(dll_path, &reason);
  if (!library) {
    if (error)
      *error = "loading '" + dll_path + "' failed: " + reason +
               " (check that dependencies -- amdhip64, custom_kernels_<arch>, "
               "... -- are resolvable)";
    return nullptr; // destructor removes the temp file
  }
  art->backend_ = std::move(library);
  return art;
}

std::unique_ptr<LoadedArtifact>
LoadedArtifact::createFromFile(const std::string &path, std::string *error) {
  std::vector<uint8_t> bytes = readFileBytes(path, error);
  if (bytes.empty()) {
    if (error && error->empty())
      *error = "artifact '" + path + "' is empty";
    return nullptr;
  }

  std::unique_ptr<LoadedArtifact> art(new LoadedArtifact());
  if (!artifactKindFromPath(path, art->kind_)) {
    if (error)
      *error = "cannot determine artifact format from extension of '" + path +
               "' (expected .bc, .dll, or .so)";
    return nullptr;
  }
  const bool native = (art->kind_ == ArtifactKind::NATIVE);

  if (!native) {
    auto jit = LlvmIrJit::create(bytes, path);
    if (!jit) {
      if (error)
        *error = "LlvmIrJit::create failed for '" + path + "'";
      return nullptr;
    }
    art->backend_ = std::move(jit);
    return art;
  }

  // Native artifact already on disk: load directly from `path` (no temp file).
  std::string reason;
  auto library = NativeLibrary::open(path, &reason);
  if (!library) {
    if (error)
      *error = "loading '" + path + "' failed: " + reason +
               " (check that dependencies like custom_kernels_<arch> are "
               "co-located)";
    return nullptr;
  }
  art->backend_ = std::move(library);
  return art;
}

void *LoadedArtifact::lookup_raw(const char *name) const {
  if (!name)
    return nullptr;
  if (const auto *jit = std::get_if<std::unique_ptr<LlvmIrJit>>(&backend_)) {
    return *jit ? (*jit)->lookup_raw(name) : nullptr;
  }
  if (const auto *library =
          std::get_if<std::unique_ptr<NativeLibrary>>(&backend_)) {
    return *library ? (*library)->lookup(name) : nullptr;
  }
  return nullptr;
}

} // namespace mlir_compilation::customop
