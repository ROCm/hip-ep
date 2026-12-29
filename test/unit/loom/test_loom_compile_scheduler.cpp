/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "CompileScheduler.h"
#include "OperatorProvider.h"
#include "llvm/Support/raw_ostream.h"

#include <atomic>
#include <chrono>
#include <functional>
#include <thread>

using namespace llvm;
using namespace mlir::hip::loom;
using namespace std::chrono_literals;

namespace {

class Product final : public CompileProduct {
public:
  Product(std::function<Expected<size_t>()> preparation,
          std::function<Error(size_t)> unit)
      : preparation(std::move(preparation)), unit(std::move(unit)) {}

  Expected<size_t> prepare(function_ref<bool()> shouldRun) override {
    if (!shouldRun())
      return createStringError("cancelled");
    return preparation();
  }

  Error compileUnit(size_t index) override { return unit(index); }

private:
  std::function<Expected<size_t>()> preparation;
  std::function<Error(size_t)> unit;
};

bool recipeIdentity() {
  using Kind = RecipeArgument::Kind;
  RecipeInvocation invocation;
  invocation.rootRecipe = "main.loom";
  invocation.linkArguments = {{Kind::ScratchPath, "config.json", "--config="},
                              {Kind::PackagePath, "lib.loom", "--library="}};
  invocation.inputs.emplace("config.json", "input");
  invocation.entry = "main";
  invocation.prepareTarget = "gfx1151";
  invocation.compileArguments = {{Kind::Literal, "--format=amdgpu-hsaco", {}}};
  const std::vector<std::string> environment{"LC_ALL=C"};
  auto digest = invocation.digest("package", "gfx1151", environment);
  auto changed = [&](RecipeInvocation other) {
    return other.digest("package", "gfx1151", environment) != digest;
  };
  auto other = invocation;
  other.inputs["config.json"][1] = 'z';
  if (!changed(other))
    return false;
  other = invocation;
  std::swap(other.linkArguments[0], other.linkArguments[1]);
  if (!changed(other))
    return false;
  other = invocation;
  other.compileArguments[0].value += "2";
  if (!changed(other) ||
      invocation.digest("other", "gfx1151", environment) == digest ||
      invocation.digest("package", "gfx1201", environment) == digest ||
      invocation.digest("package", "gfx1151", {}) == digest)
    return false;

  CompileSession session({}, {"gfx1151", 40}, 2);
  auto [first, inserted] =
      session.internRecipe("/installation/a", "package", invocation);
  auto [second, insertedAgain] =
      session.internRecipe("/installation/b", "package", invocation);
  auto [distinct, insertedDistinct] =
      session.internRecipe("/installation/a", "package", other);
  return inserted && !insertedAgain && insertedDistinct && first == second &&
         first != distinct && !session.getScheduler().hasWorkerPool();
}

bool emptyPlan() {
  CompileScheduler scheduler(3);
  size_t index = 0;
  if (auto error = scheduler.run({}, index)) {
    consumeError(std::move(error));
    return false;
  }
  return !scheduler.hasWorkerPool();
}

bool boundedPool() {
  constexpr unsigned jobs = 3;
  std::atomic<unsigned> active = 0;
  std::atomic<unsigned> completed = 0;
  auto unit = [&](size_t) -> Error {
    const unsigned running = ++active;
    std::this_thread::sleep_for(5ms);
    --active;
    ++completed;
    if (running > jobs)
      return createStringError("too many simultaneous units");
    return Error::success();
  };
  Product first([] { return 8; }, unit), second([] { return 8; }, unit);
  CompileProduct *products[]{&first, &second};
  CompileScheduler scheduler(jobs);
  size_t index = 0;
  if (auto error = scheduler.run(products, index)) {
    consumeError(std::move(error));
    return false;
  }
  return completed == 16 && active == 0;
}

bool orderedFailure(bool earlierFails) {
  std::atomic<bool> laterPrepared = false;
  std::atomic<bool> earlierFinished = false;
  Product first(
      [&]() -> Expected<size_t> {
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (!laterPrepared && std::chrono::steady_clock::now() < deadline)
          std::this_thread::sleep_for(1ms);
        if (!laterPrepared)
          return createStringError("later product did not prepare");
        return 1;
      },
      [&](size_t) -> Error {
        earlierFinished = true;
        if (earlierFails)
          return createStringError("earlier unit failed");
        return Error::success();
      });
  auto noUnit = [](size_t) { return createStringError("unexpected unit"); };
  Product later(
      [&]() -> Expected<size_t> {
        laterPrepared = true;
        return createStringError("later preparation failed");
      },
      noUnit);
  CompileProduct *products[]{&first, &later};
  CompileScheduler scheduler(2);
  size_t index = 0;
  auto error = scheduler.run(products, index);
  if (!error)
    return false;
  return toString(std::move(error)) == (earlierFails
                                            ? "earlier unit failed"
                                            : "later preparation failed") &&
         index == (earlierFails ? 0u : 1u) && earlierFinished;
}

bool cancelsLaterWork() {
  class LaterProduct final : public CompileProduct {
  public:
    Expected<size_t> prepare(function_ref<bool()> shouldRun) override {
      started = true;
      const auto deadline = std::chrono::steady_clock::now() + 3s;
      while (shouldRun() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(1ms);
      cancelled = !shouldRun();
      return createStringError("later preparation stopped");
    }

    Error compileUnit(size_t) override {
      return createStringError("unexpected unit");
    }

    std::atomic<bool> started = false;
    std::atomic<bool> cancelled = false;
  } later;

  Product first(
      [&]() -> Expected<size_t> {
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (!later.started && std::chrono::steady_clock::now() < deadline)
          std::this_thread::sleep_for(1ms);
        return createStringError("first preparation failed");
      },
      [](size_t) { return createStringError("unexpected unit"); });
  CompileProduct *products[]{&first, &later};
  CompileScheduler scheduler(2);
  size_t index = 2;
  auto error = scheduler.run(products, index);
  return error && toString(std::move(error)) == "first preparation failed" &&
         index == 0 && later.cancelled;
}

} // namespace

int main() {
  for (auto check : {recipeIdentity, emptyPlan, boundedPool, cancelsLaterWork})
    if (!check()) {
      errs() << "recipe identity, empty plan, pool bound, or cancellation "
                "check failed\n";
      return 1;
    }
  if (!orderedFailure(false) || !orderedFailure(true)) {
    errs() << "product-order failure check failed\n";
    return 1;
  }
  return 0;
}
