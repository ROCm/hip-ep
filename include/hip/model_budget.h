/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include "hip/device_memory_budget.h"
#include <memory>
#include <string>
#include <unordered_map>

namespace hipdnn_ep::device_budget {

// The token is scoped to the lifetime of the first graph session.
// Kernels only see the internal numeric account. Each session allocator keeps
// its binding alive even when ORT releases the EP before its last tensor.
struct ModelAccount;
class ModelBudget {
public:
  using Options = std::unordered_map<std::string, std::string>;
  static std::shared_ptr<ModelBudget> bind(const Options &options, int device);
  ~ModelBudget();
  ModelBudget(const ModelBudget &) = delete;
  ModelBudget &operator=(const ModelBudget &) = delete;

  uint64_t id() const;
  int device() const;
  uint64_t graph() const { return graph_; }

private:
  ModelBudget() = default;
  std::shared_ptr<ModelAccount> account_;
  uint64_t graph_ = 0;
  bool owner_ = false;
};

} // namespace hipdnn_ep::device_budget
