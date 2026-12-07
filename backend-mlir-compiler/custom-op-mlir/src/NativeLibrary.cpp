/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "NativeLibrary.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <filesystem>
#else
#include <dlfcn.h>
#endif

namespace mlir_compilation::customop {

std::unique_ptr<NativeLibrary> NativeLibrary::open(const std::string &path,
                                                   std::string *error) {
#ifdef _WIN32
  const std::wstring wpath = std::filesystem::path(path).wstring();
  if (HMODULE loaded = GetModuleHandleW(wpath.c_str()))
    return std::unique_ptr<NativeLibrary>(new NativeLibrary(loaded, false));
  HMODULE handle = LoadLibraryW(wpath.c_str());
  if (!handle) {
    if (error)
      *error =
          "LoadLibrary failed with error " + std::to_string(GetLastError());
    return nullptr;
  }
#else
  void *handle = dlopen(path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
  if (!handle) {
    if (error) {
      const char *reason = dlerror();
      *error = reason ? reason : "dlopen failed";
    }
    return nullptr;
  }
#endif
  return std::unique_ptr<NativeLibrary>(new NativeLibrary(handle, true));
}

NativeLibrary::~NativeLibrary() {
  if (!owned_)
    return;
#ifdef _WIN32
  FreeLibrary(static_cast<HMODULE>(handle_));
#else
  dlclose(handle_);
#endif
}

void *NativeLibrary::lookup(const char *name) const {
  if (!name)
    return nullptr;
#ifdef _WIN32
  return reinterpret_cast<void *>(
      GetProcAddress(static_cast<HMODULE>(handle_), name));
#else
  return dlsym(handle_, name);
#endif
}

} // namespace mlir_compilation::customop
