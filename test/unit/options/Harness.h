/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// A minimal test harness for the options tests: a CHECK macro, helpers that
// resolve a request, and a runner. Plain main(), no GTest, like the other unit
// tests.
#pragma once

#include "Resolver.h"
#include "hip/Options/Keys.h"

#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace hip::options::test {

inline int failures = 0;
inline const char *currentTest = "";

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << ::hip::options::test::currentTest << ": " << __FILE__       \
                << ":" << __LINE__ << ": CHECK(" #cond ") failed\n";           \
      ++::hip::options::test::failures;                                        \
    }                                                                          \
  } while (0)

inline ResolveResult run(std::optional<std::string> hardware, int level,
                         std::vector<std::string> settings,
                         ResolutionReport *rep = nullptr,
                         TargetDetector detector = {}) {
  return resolve(
      CompileRequest{std::move(hardware), level, std::move(settings)}, detector,
      rep);
}

inline OptionSet ok(const std::string &hw, int level,
                    std::vector<std::string> settings = {},
                    ResolutionReport *rep = nullptr) {
  ResolveResult r = run(hw, level, settings, rep);
  if (!r) {
    std::cerr << currentTest << ": unexpected errors:\n";
    for (const auto &e : r.errors)
      std::cerr << "    " << e << "\n";
    ++failures;
    throw std::runtime_error("resolve failed");
  }
  return r.value->options;
}

/// All errors joined; empty if resolution succeeded (which the caller checks).
inline std::string err(const std::string &hw, int level,
                       std::vector<std::string> settings) {
  ResolveResult r = run(hw, level, settings);
  std::string all;
  for (const auto &e : r.errors)
    all += e + "\n";
  return all;
}

inline bool has(const std::string &text, const std::string &part) {
  return text.find(part) != std::string::npos;
}

inline std::string notes(const ResolutionReport &rep) {
  std::string all;
  for (const auto &n : rep.notes)
    all += n + "\n";
  return all;
}

struct Test {
  const char *name;
  void (*fn)();
};

inline int runTests(const std::vector<Test> &tests) {
  for (const Test &t : tests) {
    currentTest = t.name;
    try {
      t.fn();
    } catch (const std::exception &e) {
      std::cerr << t.name << ": exception: " << e.what() << "\n";
      ++failures;
    }
  }
  std::cout << (failures ? "FAILED" : "PASSED") << " (" << tests.size()
            << " tests, " << failures << " failures)\n";
  return failures ? 1 : 0;
}

} // namespace hip::options::test
