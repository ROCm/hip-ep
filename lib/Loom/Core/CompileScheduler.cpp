/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "CompileScheduler.h"

#include <atomic>

using namespace llvm;

namespace mlir::hip::loom {

CompileScheduler::CompileScheduler(unsigned jobs) {
  if (jobs == 0) {
    const int cores = get_physical_cores();
    if (cores > 0)
      jobs = static_cast<unsigned>(cores);
  }
  strategy = hardware_concurrency(jobs);
}

Error CompileScheduler::run(ArrayRef<CompileProduct *> products,
                            size_t &index) {
  if (products.empty())
    return Error::success();
  if (strategy.compute_thread_count() == 1) {
    for (index = 0; index < products.size(); ++index) {
      auto units = products[index]->prepare([] { return true; });
      if (!units)
        return units.takeError();
      for (size_t unit = 0; unit < *units; ++unit)
        if (auto error = products[index]->compileUnit(unit))
          return error;
    }
    return Error::success();
  }

  struct Pending {
    std::string preparationError;
    std::vector<std::string> unitErrors;
  };
  std::vector<Pending> pending(products.size());
  std::atomic<size_t> firstFailure{products.size()};
  auto recordFailure = [&](size_t product) {
    size_t previous = firstFailure.load();
    while (product < previous &&
           !firstFailure.compare_exchange_weak(previous, product)) {
    }
  };

  if (!pool)
    pool = std::make_unique<DefaultThreadPool>(strategy);
  ThreadPoolTaskGroup preparations(*pool), deviceUnits(*pool);
  for (size_t product = 0; product < products.size(); ++product) {
    preparations.async([&, product] {
      auto shouldRun = [&] { return product <= firstFailure.load(); };
      if (!shouldRun())
        return;
      auto &slot = pending[product];
      auto units = products[product]->prepare(shouldRun);
      if (!units) {
        slot.preparationError = toString(units.takeError());
        recordFailure(product);
        return;
      }
      slot.unitErrors.resize(*units);
      for (size_t unit = 0; unit < *units; ++unit) {
        deviceUnits.async([&, product, unit] {
          if (product > firstFailure.load())
            return;
          if (auto error = products[product]->compileUnit(unit)) {
            pending[product].unitErrors[unit] = toString(std::move(error));
            recordFailure(product);
          }
        });
      }
    });
  }

  // Producers may enqueue units. Join them before joining the unit group.
  preparations.wait();
  deviceUnits.wait();
  for (index = 0; index < products.size(); ++index) {
    auto &slot = pending[index];
    if (!slot.preparationError.empty())
      return createStringError(slot.preparationError);
    for (const auto &error : slot.unitErrors)
      if (!error.empty())
        return createStringError(error);
  }
  return Error::success();
}

} // namespace mlir::hip::loom
