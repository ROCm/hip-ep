/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "hip/model_budget.h"

#include <charconv>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace hipdnn_ep::device_budget {
struct ModelAccount {
  std::string token;
  int device = -1;
  uint64_t id = 0;
  uint64_t nextGraph = 1;
  ~ModelAccount() {
    if (id)
      close(id);
  }
};

namespace {
std::mutex registryMutex;
std::unordered_map<std::string, std::shared_ptr<ModelAccount>> registry;

uint64_t parseBytes(std::string_view value) {
  uint64_t bytes = 0;
  const auto end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, bytes);
  if (result.ec != std::errc() || result.ptr != end || !bytes ||
      bytes > INT64_MAX)
    throw std::invalid_argument("Invalid HIP model budget byte count");
  return bytes;
}
} // namespace

uint64_t ModelBudget::id() const { return account_->id; }
int ModelBudget::device() const { return account_->device; }

std::shared_ptr<ModelBudget> ModelBudget::bind(const Options &options,
                                               int device) {
  if (options.empty())
    return {};
  auto get = [&](const char *key) -> const std::string & {
    auto it = options.find(key);
    if (it == options.end())
      throw std::invalid_argument("Missing HIP budget option " +
                                  std::string(key));
    return it->second;
  };
  const bool owner = options.size() == 5;
  if ((!owner && options.size() != 1) || device < 0)
    throw std::invalid_argument("Invalid HIP model budget request");
  const auto &token = get("id");
  if (token.size() != 32 ||
      token.find_first_not_of("0123456789abcdef") != std::string::npos)
    throw std::invalid_argument("Invalid HIP model budget ID");
  auto binding = std::shared_ptr<ModelBudget>(new ModelBudget);
  std::lock_guard lock(registryMutex);
  const auto it = registry.find(token);
  if (owner) {
    if (it != registry.end())
      throw std::invalid_argument("Duplicate HIP model budget owner");
    auto account = std::make_shared<ModelAccount>();
    account->token = token;
    account->device = device;
    account->id = create(parseBytes(get("bytes")));
    if (!account->id ||
        !setShape(account->id, parseBytes(get("context")),
                  parseBytes(get("chunk")), parseBytes(get("batch"))))
      throw std::invalid_argument("Invalid HIP model budget shape");
    registry.emplace(token, account);
    binding->account_ = std::move(account);
    binding->owner_ = true;
  } else {
    if (it == registry.end() || it->second->device != device)
      throw std::invalid_argument("Unknown or mismatched HIP model budget");
    binding->account_ = it->second;
  }
  binding->graph_ = binding->account_->nextGraph++;
  return binding;
}

ModelBudget::~ModelBudget() {
  if (owner_) {
    std::lock_guard lock(registryMutex);
    registry.erase(account_->token);
  }
}
} // namespace hipdnn_ep::device_budget
