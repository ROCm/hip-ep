/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#pragma once

#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace mlir_compilation {

// This registry is separate from the device-wide OOM callbacks. A cache
// belonging to another model on this GPU cannot enable deferred loading.
struct ExpertGroup {
  std::mutex mutex;
  std::condition_variable changed;
  std::atomic<int> mode{0}; // unknown, partial (1), or fully resident (-1)
  // Odd after release. Reload invalidates all outstanding notices.
  std::atomic<uint64_t> generation{0};
  size_t unknown = 0, partial = 0, full = 0;

  void update(int old, int next) {
    auto count = [&](int mode) -> size_t & {
      return mode == 0 ? unknown : mode == 1 ? partial : full;
    };
    {
      std::lock_guard<std::mutex> lock(mutex);
      if (old != absent)
        --count(old);
      if (next != absent)
        ++count(next);
      mode = partial ? 1 : (unknown || !full) ? 0 : -1;
    }
    changed.notify_all();
  }
  static constexpr int absent = -2;

  void loading() {
    if (generation.load() & 1)
      ++generation;
  }

  static std::shared_ptr<ExpertGroup> lookup(int device, const std::string &id,
                                             bool create) {
    if (id.empty())
      return {};
    static std::mutex lock;
    static std::map<std::pair<int, std::string>, std::weak_ptr<ExpertGroup>>
        groups;
    std::lock_guard<std::mutex> guard(lock);
    for (auto it = groups.begin(); it != groups.end();) {
      if (it->second.expired())
        it = groups.erase(it);
      else
        ++it;
    }
    const auto key = std::make_pair(device, id);
    if (auto it = groups.find(key); it != groups.end())
      return it->second.lock();
    if (!create)
      return {};
    auto group = std::make_shared<ExpertGroup>();
    groups.emplace(key, group);
    return group;
  }
};

// One per eligible partition. An early full result cannot stop other
// partitions reporting their first binding, in either execution order.
class DecoderPartition {
  std::atomic<int> mode;
  std::atomic<uint64_t> seen{0};

public:
  const std::shared_ptr<ExpertGroup> group;

  DecoderPartition(std::shared_ptr<ExpertGroup> g, int initial)
      : mode(initial), group(std::move(g)) {
    group->update(ExpertGroup::absent, mode);
  }
  ~DecoderPartition() { group->update(mode, ExpertGroup::absent); }
  DecoderPartition(const DecoderPartition &) = delete;
  DecoderPartition &operator=(const DecoderPartition &) = delete;

  bool unknown() const { return mode == 0; }
  void confirm(int value) {
    int unknownMode = 0;
    if (value && mode.compare_exchange_strong(unknownMode, value))
      group->update(0, value);
  }
  bool takeRelease() {
    const auto current = group->generation.load();
    if (!(current & 1) || mode < 0)
      return false;
    auto previous = seen.load();
    return previous < current &&
           seen.compare_exchange_strong(previous, current);
  }
};

// Keep the timer independent of HIP. The caller selects the correct device
// on the worker thread. Only the owning decoder consumes release notices.
class VisionLifetime {
  using Clock = std::chrono::steady_clock;
  std::shared_ptr<ExpertGroup> group;
  const Clock::duration delay;
  std::function<void()> unload;
  Clock::time_point deadline{};
  bool live;
  bool stopping = false;
  std::thread worker;

  void release() {
    unload();
    live = false;
    ++group->generation;
  }

  void waitForIdle() {
    std::unique_lock<std::mutex> lock(group->mutex);
    while (!stopping) {
      if (group->mode != 1 || !live)
        group->changed.wait(lock);
      else if (Clock::now() < deadline)
        group->changed.wait_until(lock, deadline);
      else
        release();
    }
  }

public:
  static std::chrono::seconds timeout(const std::string &seconds) {
    if (seconds.empty())
      return std::chrono::seconds(60);
    unsigned value = 0;
    const auto *end = seconds.data() + seconds.size();
    auto parsed = std::from_chars(seconds.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
      throw std::invalid_argument(
          "vision_idle_seconds must be an unsigned integer");
    return std::chrono::seconds(value);
  }

  VisionLifetime(std::shared_ptr<ExpertGroup> paired, Clock::duration delay,
                 bool loaded, std::function<void()> unload,
                 std::function<bool()> selectDevice)
      : group(std::move(paired)), delay(delay), unload(std::move(unload)),
        live(loaded) {
    // In immediate mode a known-partial model needs no idle worker.
    if (delay != Clock::duration::zero() || group->mode == 0)
      worker = std::thread([this, select = std::move(selectDevice)] {
        if (select())
          waitForIdle();
      });
  }

  const ExpertGroup *pair() const { return group.get(); }

  ~VisionLifetime() {
    if (!worker.joinable())
      return;
    {
      std::lock_guard<std::mutex> lock(group->mutex);
      stopping = true;
    }
    group->changed.notify_all();
    worker.join();
  }

  // Serialize initialization, compute and output copies with timer expiry.
  // A failed first image can be retried on the same session.
  template <class Encode> void run(Encode encode) {
    std::lock_guard<std::mutex> lock(group->mutex);
    // An image may arrive before the decoder consumes a previous release.
    // Do not grow into memory needed by the reloaded encoder.
    group->loading();
    try {
      encode();
    } catch (...) {
      if (group->mode == 1)
        release();
      throw;
    }
    live = true;
    deadline = Clock::now() + delay;
    if (delay == Clock::duration::zero() && group->mode == 1)
      release();
    group->changed.notify_all();
  }
};

} // namespace mlir_compilation
