/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "RecipeInvocation.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"

#include <filesystem>
#include <functional>
#include <optional>
#include <vector>

namespace mlir::hip::loom {

/// Bounded compiled-product storage. Concurrent calls are safe, and lookups
/// run without publication locks. Callbacks run synchronously on the caller.
class CompileCache {
public:
  static constexpr uint64_t defaultCapacity = 512ull * 1024 * 1024;

  /// No cache is opened for an empty board path or when
  /// HIP_EP_LOOM_COMPILE_CACHE is set to 0.
  static std::optional<CompileCache> open(llvm::StringRef boardDirectory,
                                          uint64_t capacity = defaultCapacity);

  /// Any failed read, invalid header or checksum, or rejected payload is a
  /// miss. The callback can validate a payload and move it into its plan.
  bool lookup(llvm::StringRef key,
              llvm::function_ref<bool(RecipeOutputs &&)> acceptPayload) const;

  struct Publication {
    std::string key;
    RecipeOutputs outputs;
    std::function<bool(const RecipeOutputs &)> validate;
  };

  /// One bounded lock wait for a batch. Keep identical entries already
  /// published by any producer, and replace rejected entries. Cache failures
  /// are misses or skipped writes. The session drops the batch if any product
  /// fails, even when earlier products succeeded.
  void publish(llvm::ArrayRef<Publication> batch) const;

private:
  CompileCache(llvm::StringRef boardDirectory, uint64_t capacity);
  void publishOne(const Publication &entry) const;

  std::filesystem::path directory;
  uint64_t capacity;
};

} // namespace mlir::hip::loom
