/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef NATIVE_LIBRARY_H
#define NATIVE_LIBRARY_H

#include <memory>
#include <string>

namespace mlir_compilation::customop {

// A native .dll/.so artifact loaded with LoadLibrary/dlopen
// (RTLD_LAZY | RTLD_GLOBAL). On Windows a module the process already holds is
// reused and not freed.
class NativeLibrary {
public:
  // `path` is the file to load, extension included. Returns nullptr and
  // (optionally) the loader's reason on failure.
  static std::unique_ptr<NativeLibrary> open(const std::string &path,
                                             std::string *error = nullptr);
  ~NativeLibrary();

  NativeLibrary(const NativeLibrary &) = delete;
  NativeLibrary &operator=(const NativeLibrary &) = delete;

  // nullptr when `name` is not exported.
  void *lookup(const char *name) const;

  template <typename R, typename... Args>
  auto get_method(const char *name) const -> R (*)(Args...) {
    return reinterpret_cast<R (*)(Args...)>(lookup(name));
  }

private:
  NativeLibrary(void *handle, bool owned) : handle_(handle), owned_(owned) {}

  void *handle_;
  bool owned_;
};

} // namespace mlir_compilation::customop

#endif // NATIVE_LIBRARY_H
