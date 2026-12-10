/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "timing.h"

#include "llvm/Support/raw_ostream.h"
#include <cctype>
#include <cstdlib>
#include <string>

#ifdef _WIN32
// Static CRT (/MT) DLLs (the MorphiZen EP DLL is one) have their own CRT env
// table — std::getenv / _dupenv_s cannot see env vars set by the host process.
// Read the real process environment via the Win32 API instead. Mirrors the
// pattern in lib/Runtime/debug_log.h.
extern "C" __declspec(
    dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char *,
                                                               char *,
                                                               unsigned long);
extern "C" __declspec(dllimport) unsigned long __stdcall GetLastError(void);
extern "C" __declspec(dllimport) void __stdcall SetLastError(unsigned long);
#endif

// Read an environment variable in a way that works from /MT DLLs on Windows.
// Returns an empty string both when the variable is unset and when it is set
// to an empty string. Use hip_env_lookup when those must be told apart. Use
// this instead of std::getenv anywhere the compiler library may end up linked
// into the EP DLL.
inline std::string hip_get_env(const char *name) {
#ifdef _WIN32
  char buf[1024];
  unsigned long n = GetEnvironmentVariableA(name, buf, sizeof(buf));
  if (n == 0)
    return {};
  if (n < sizeof(buf))
    return std::string(buf, n);
  // Value larger than stack buffer — re-query with sized heap buffer.
  std::string out(n, '\0');
  unsigned long n2 = GetEnvironmentVariableA(name, out.data(), n);
  if (n2 == 0)
    return {};
  out.resize(n2);
  return out;
#else
  const char *v = std::getenv(name);
  return v ? std::string(v) : std::string();
#endif
}

// True when \p name is present in the process environment, including when its
// value is empty. False when it is unset, and \p value is then empty.
// hip_get_env cannot answer this: it returns "" for both. On Windows an empty
// value makes GetEnvironmentVariableA return 0 and leave the last-error code
// unchanged, while a missing name returns 0 with ERROR_ENVVAR_NOT_FOUND.
// Last-error is cleared first so a stale code is not read as "not found".
inline bool hip_env_lookup(const char *name, std::string &value) {
#ifdef _WIN32
  // winerror.h ERROR_ENVVAR_NOT_FOUND. Declared numerically so this header
  // does not include windows.h.
  constexpr unsigned long kErrorEnvVarNotFound = 203;
  SetLastError(0);
  char buf[1024];
  unsigned long n = GetEnvironmentVariableA(name, buf, sizeof(buf));
  if (n == 0) {
    value.clear();
    return GetLastError() != kErrorEnvVarNotFound;
  }
  if (n < sizeof(buf)) {
    value.assign(buf, n);
    return true;
  }
  value.assign(n, '\0');
  SetLastError(0);
  unsigned long n2 = GetEnvironmentVariableA(name, value.data(), n);
  if (n2 == 0) {
    value.clear();
    return GetLastError() != kErrorEnvVarNotFound;
  }
  value.resize(n2);
  return true;
#else
  const char *v = std::getenv(name);
  if (!v) {
    value.clear();
    return false;
  }
  value.assign(v);
  return true;
#endif
}

// Interpret an env var as a boolean switch. Unset or empty means off, and so
// do the usual negatives -- so `FOO=0` turns a feature off rather than on,
// which is what anyone flipping a toggle expects. Anything else is on.
// hip_value_is_on applies the same rule to a value from elsewhere, such as an
// EP provider option, so both spellings of one switch agree.
inline bool hip_value_is_on(std::string v) {
  if (v.empty())
    return false;
  for (char &c : v)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return !(v == "0" || v == "false" || v == "off" || v == "no");
}

inline bool hip_env_is_on(const char *name) {
  return hip_value_is_on(hip_get_env(name));
}

inline bool hipdnn_ep_debug_enabled() {
  static const bool enabled = [] {
    std::string v = hip_get_env("HIPDNN_EP_DEBUG");
    return !v.empty() && v[0] >= '1';
  }();
  return enabled;
}

#define COMPILER_DEBUG_LOG(expr)                                               \
  do {                                                                         \
    if (hipdnn_ep_debug_enabled())                                             \
      llvm::errs() << expr;                                                    \
  } while (0)
