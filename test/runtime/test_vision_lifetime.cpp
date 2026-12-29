/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "VisionLifetime.h"
#include "op_state.h"

#include <cstdlib>
#include <future>
#include <iostream>

using namespace mlir_compilation;
using namespace std::chrono_literals;

namespace {
void check(bool ok, const char *what) {
  if (!ok) {
    std::cerr << what << '\n';
    std::exit(1);
  }
}
bool selectDevice() { return true; }
} // namespace

// The weak-store tables carry algorithm choices across GPU unload only.
struct GemmAlgoTable {};
struct MatmulAlgoTable {};
extern "C" void *hipdnn_ep_vision_tuning(int device, void *release);

int main() {
  using Gemm = WeakStore<int, GemmAlgoTable>;
  using Matmul = WeakStore<int, MatmulAlgoTable>;
  auto g =
      Gemm::get_or_create(0, [] { return std::make_shared<GemmAlgoTable>(); });
  auto m = Matmul::get_or_create(
      0, [] { return std::make_shared<MatmulAlgoTable>(); });
  auto other =
      Gemm::get_or_create(1, [] { return std::make_shared<GemmAlgoTable>(); });
  void *tuning = hipdnn_ep_vision_tuning(0, nullptr);
  g.reset();
  m.reset();
  other.reset();
  check(Gemm::find(0) && Matmul::find(0) && !Gemm::find(1),
        "retained device tables");
  hipdnn_ep_vision_tuning(-1, tuning);
  check(!Gemm::find(0) && !Matmul::find(0), "tuning table leak");

  check(VisionLifetime::timeout("") == 60s, "default");
  check(VisionLifetime::timeout("0") == 0s, "immediate");
  for (auto invalid : {"-1", "60s", "4294967296"}) {
    try {
      VisionLifetime::timeout(invalid);
      check(false, "accepted invalid timeout");
    } catch (const std::invalid_argument &) {
    }
  }

  check(!ExpertGroup::lookup(0, "", true), "empty ID");
  auto a = ExpertGroup::lookup(0, "a", true);
  auto b = ExpertGroup::lookup(0, "b", true);
  check(a != b && a == ExpertGroup::lookup(0, "a", false), "pairing");
  check(!ExpertGroup::lookup(1, "a", false), "cross-device pairing");

  std::atomic<int> unloads{0};
  a->confirm(1);
  {
    VisionLifetime immediate(
        a, 0s, false, [&] { ++unloads; }, selectDevice);
    try {
      immediate.run([] { throw std::runtime_error("out of memory"); });
      check(false, "failure swallowed");
    } catch (const std::runtime_error &) {
    }
    check(a->released.exchange(false) && !b->released && unloads == 1,
          "release after allocation failure");
    immediate.run([] {});
    check(a->released.exchange(false) && unloads == 2, "retry");
  }

  {
    VisionLifetime eager(
        b, 0s, true, [&] { ++unloads; }, selectDevice);
    eager.run([] {});
    b->confirm(-1);
    eager.run([] {});
  }
  check(unloads == 2 && !b->released, "fully resident decoder");
  b.reset();
  check(!ExpertGroup::lookup(0, "b", false), "expired registry entry");

  {
    auto late = ExpertGroup::lookup(0, "late", true);
    std::promise<void> done;
    VisionLifetime vision(
        late, 60s, true, [&] { done.set_value(); }, selectDevice);
    late->confirm(1);
    check(done.get_future().wait_for(2s) == std::future_status::ready,
          "unused eager vision should release on late partial confirmation");
  }

  {
    std::promise<void> done;
    auto released = done.get_future();
    VisionLifetime timer(
        a, 40ms, false, [&] { done.set_value(); }, selectDevice);
    timer.run([] {});
    timer.run([&] {
      std::this_thread::sleep_for(60ms);
      check(released.wait_for(0ms) == std::future_status::timeout,
            "expired during an active image");
    });
    check(released.wait_for(2s) == std::future_status::ready, "idle release");
  }

  {
    VisionLifetime timer(
        a, 60s, false, [&] { ++unloads; }, selectDevice);
    timer.run([] {});
  }
  check(unloads == 2, "unexpected release at teardown");
  std::cout << "Vision lifetime tests passed\n";
}
