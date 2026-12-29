/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

namespace hipdnn_ep {

// The vision kernel owns this object across load/unload cycles. The native
// registry associates it only with owners that actually freed GPU memory.
// Finish after GPU cleanup, including constructor failure and teardown.
class VisionLoan {
public:
  VisionLoan() = default;
  VisionLoan(const VisionLoan &) = delete;
  VisionLoan &operator=(const VisionLoan &) = delete;
  ~VisionLoan();
  void release();
  bool active() const { return live; } // under the registry lock

private:
  friend class CacheScope;
  bool live = false;
};

// Scope synchronous JIT and ORT allocator calls without changing the model
// ABI. The group is an identity only. The decoder registers while in scope.
class CacheScope {
public:
  CacheScope(const void *group, VisionLoan *vision = nullptr);
  ~CacheScope();
  CacheScope(const CacheScope &) = delete;
  CacheScope &operator=(const CacheScope &) = delete;

private:
  const void *previousGroup;
  VisionLoan *previousLoan;
};

} // namespace hipdnn_ep
