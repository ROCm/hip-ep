/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIPEP_BACKEND_Q40_CACHE_H
#define HIPEP_BACKEND_Q40_CACHE_H

#include "hip/ggml_q40_runtime_abi.h"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace hipep_backend {

// Fixed model weights are shared across a backend's compiled graph states.
// Original GGML storage is never modified or freed by this cache.
class Q40Cache {
public:
  struct Stats {
    uint64_t preparations = 0;
    uint64_t reuses = 0;
    size_t weights = 0;
    size_t replacement_bytes = 0;
  };
  explicit Q40Cache(int device);
  ~Q40Cache();
  Q40Cache(const Q40Cache &) = delete;
  Q40Cache &operator=(const Q40Cache &) = delete;
  hipdnn_ggml_q40_runner runner();
  Stats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  static int invoke(void *, void *, const float *, const void *, float *,
                    int64_t, int64_t, int64_t);
};

} // namespace hipep_backend
#endif
