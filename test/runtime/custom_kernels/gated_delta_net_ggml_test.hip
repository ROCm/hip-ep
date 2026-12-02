/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- gated_delta_net_ggml_test.hip - GGML's gated delta rule on the GPU -===//
//
// hip_gated_delta_net_ggml against a double-precision host recurrence:
// attention to a relative 1e-4, every snapshot slot the step writes to 1e-4
// of the state's scale, and the slots it does not write left as they were -
// the slots after the attention, or a cache's, apart and offset, whose other
// elements are left as they were too.
//
//===----------------------------------------------------------------------===//

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using hipdnn_ep::test::checkHip;
using hipdnn_ep::test::DeviceBuffer;

constexpr const char *kTestName = "gated_delta_net_ggml_test";
constexpr float kUnwritten = 12345.0f;

struct Case {
  const char *name;
  int64_t batch, tokens, keyHeads, valueHeads, width, snapshots;
  // The states into a cache instead: its slots this many elements apart
  // (past a state's B * Hv * D * D), the first this far in.
  bool cached = false;
  int64_t slotGap = 0, firstElement = 0;
};

/// GGML's recurrence: per sequence and value head h (q and k heads h mod
/// their count), S[v][k] of the initial state; for each token S *= exp(g),
/// S[v] += k beta (v - S[v] . k), out[v] = S[v] . q / sqrt(D); the state after
/// token t kept in slot T - 1 - t when that is below K.
void reference(const Case &c, const std::vector<float> &q,
               const std::vector<float> &k, const std::vector<float> &v,
               const std::vector<float> &g, const std::vector<float> &beta,
               const std::vector<float> &state, std::vector<double> &out,
               std::vector<double> &slots, std::vector<bool> &written) {
  const int64_t D = c.width, Hk = c.keyHeads, Hv = c.valueHeads;
  const int64_t T = c.tokens, B = c.batch;
  const double scale = 1.0 / std::sqrt(static_cast<double>(D));
  const int64_t stateStride = B * Hv * D * D;
  out.assign(static_cast<size_t>(B * T * Hv * D), 0.0);
  slots.assign(static_cast<size_t>(c.snapshots * stateStride), 0.0);
  written.assign(slots.size(), false);
  std::vector<double> s(static_cast<size_t>(D * D));
  for (int64_t b = 0; b < B; ++b)
    for (int64_t h = 0; h < Hv; ++h) {
      const int64_t base = (b * Hv + h) * D * D;
      for (int64_t i = 0; i < D * D; ++i)
        s[i] = state[base + i];
      for (int64_t t = 0; t < T; ++t) {
        const int64_t token = b * T + t;
        const float *qt = &q[(token * Hk + h % Hk) * D];
        const float *kt = &k[(token * Hk + h % Hk) * D];
        const float *vt = &v[(token * Hv + h) * D];
        const double gate = std::exp(static_cast<double>(g[token * Hv + h]));
        const double b_ = beta[token * Hv + h];
        for (int64_t row = 0; row < D; ++row) {
          double *sr = &s[row * D];
          double kv = 0.0;
          for (int64_t i = 0; i < D; ++i) {
            sr[i] *= gate;
            kv += sr[i] * kt[i];
          }
          const double delta = b_ * (vt[row] - kv);
          double o = 0.0;
          for (int64_t i = 0; i < D; ++i) {
            sr[i] += kt[i] * delta;
            o += sr[i] * qt[i];
          }
          out[(token * Hv + h) * D + row] = scale * o;
        }
        const int64_t slot = T - 1 - t;
        if (slot < c.snapshots)
          for (int64_t i = 0; i < D * D; ++i) {
            slots[slot * stateStride + base + i] = s[i];
            written[slot * stateStride + base + i] = true;
          }
      }
    }
}

bool runCase(const Case &c, std::mt19937 &random) {
  const int64_t D = c.width, Hk = c.keyHeads, Hv = c.valueHeads;
  const int64_t T = c.tokens, B = c.batch;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  // q and k unit rows, as the graph's L2 norm leaves them.
  const auto unitRows = [&](int64_t rows) {
    std::vector<float> x(static_cast<size_t>(rows * D));
    for (int64_t r = 0; r < rows; ++r) {
      double norm = 0.0;
      for (int64_t i = 0; i < D; ++i) {
        x[r * D + i] = normal(random);
        norm += static_cast<double>(x[r * D + i]) * x[r * D + i];
      }
      for (int64_t i = 0; i < D; ++i)
        x[r * D + i] = static_cast<float>(x[r * D + i] / std::sqrt(norm));
    }
    return x;
  };
  std::vector<float> q = unitRows(B * T * Hk), k = unitRows(B * T * Hk);
  std::vector<float> v(static_cast<size_t>(B * T * Hv * D));
  std::vector<float> g(static_cast<size_t>(B * T * Hv));
  std::vector<float> beta(g.size());
  std::vector<float> state(static_cast<size_t>(B * Hv * D * D));
  for (float &x : v)
    x = normal(random);
  for (float &x : g)
    x = -2.0f * unit(random); // a log gate: decay in (e^-2, 1]
  for (float &x : beta)
    x = unit(random);
  for (float &x : state)
    x = 0.1f * normal(random);

  std::vector<double> expectedOut, expectedSlots;
  std::vector<bool> written;
  reference(c, q, k, v, g, beta, state, expectedOut, expectedSlots, written);

  const int64_t stateStride = B * Hv * D * D;
  const int64_t slotStride = stateStride + c.slotGap;
  const size_t outElements = expectedOut.size() + expectedSlots.size();
  const size_t cacheElements = std::max<size_t>(
      c.cached ? static_cast<size_t>(c.firstElement + c.snapshots * slotStride)
               : 0,
      1);
  DeviceBuffer dq(q.size() * 4), dk(k.size() * 4), dv(v.size() * 4),
      dg(g.size() * 4), db(beta.size() * 4), ds(state.size() * 4),
      dout(outElements * 4), dcache(cacheElements * 4);
  std::vector<float> out(outElements, kUnwritten);
  std::vector<float> cache(cacheElements, kUnwritten);
  const auto upload = [](DeviceBuffer &to, const std::vector<float> &from) {
    return hipMemcpy(to.get(), from.data(), from.size() * 4,
                     hipMemcpyHostToDevice) == hipSuccess;
  };
  if (!dq.get() || !dk.get() || !dv.get() || !dg.get() || !db.get() ||
      !ds.get() || !dout.get() || !dcache.get() || !upload(dq, q) ||
      !upload(dk, k) || !upload(dv, v) || !upload(dg, g) || !upload(db, beta) ||
      !upload(ds, state) || !upload(dout, out) || !upload(dcache, cache)) {
    std::fprintf(stderr, "%s: %s: cannot set up the buffers\n", kTestName,
                 c.name);
    return false;
  }
  const int status = hip_gated_delta_net_ggml(
      nullptr, static_cast<const float *>(dq.get()),
      static_cast<const float *>(dk.get()),
      static_cast<const float *>(dv.get()),
      static_cast<const float *>(dg.get()),
      static_cast<const float *>(db.get()),
      static_cast<const float *>(ds.get()), static_cast<float *>(dout.get()),
      c.cached ? static_cast<float *>(dcache.get()) + c.firstElement : nullptr,
      c.cached ? slotStride : 0, B, T, Hk, Hv, D, c.snapshots);
  if (status != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName) ||
      !checkHip(hipMemcpy(out.data(), dout.get(), outElements * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(cache.data(), dcache.get(), cacheElements * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName)) {
    std::fprintf(stderr, "%s: %s: the kernel failed (%d)\n", kTestName, c.name,
                 status);
    return false;
  }
  double outError = 0.0, stateError = 0.0;
  size_t untouched = 0;
  for (size_t i = 0; i < expectedOut.size(); ++i)
    outError = std::max(outError, std::abs(out[i] - expectedOut[i]) /
                                      (std::abs(expectedOut[i]) + 1e-2));
  for (size_t i = 0; i < expectedSlots.size(); ++i) {
    const int64_t slot = static_cast<int64_t>(i) / stateStride;
    const int64_t at = static_cast<int64_t>(i) % stateStride;
    const float got = c.cached ? cache[c.firstElement + slot * slotStride + at]
                               : out[expectedOut.size() + i];
    if (written[i])
      stateError =
          std::max(stateError, std::abs(got - expectedSlots[i]) /
                                   (std::abs(expectedSlots[i]) + 1e-1));
    else if (got != kUnwritten)
      ++untouched;
  }
  if (c.cached) {
    // Nothing after the attention, nor around the cache's slots.
    for (size_t i = expectedOut.size(); i < outElements; ++i)
      untouched += out[i] != kUnwritten;
    for (int64_t i = 0; i < static_cast<int64_t>(cacheElements); ++i) {
      const int64_t from = i - c.firstElement;
      const bool slotElement = from >= 0 && from % slotStride < stateStride;
      untouched += !slotElement && cache[i] != kUnwritten;
    }
  }
  const bool passed = outError < 1e-4 && stateError < 1e-4 && untouched == 0;
  std::printf("  %s %s: attention %.2e, states %.2e, slots written past the "
              "step %zu\n",
              passed ? "ok  " : "FAIL", c.name, outError, stateError,
              untouched);
  return passed;
}

bool refuses(const char *what, int64_t batch, int64_t tokens, int64_t keyHeads,
             int64_t valueHeads, int64_t width, int64_t snapshots) {
  float dummy = 0.0f;
  const int status = hip_gated_delta_net_ggml(
      nullptr, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, nullptr,
      0, batch, tokens, keyHeads, valueHeads, width, snapshots);
  std::printf("  %s refuses %s\n", status != 0 ? "ok  " : "FAIL", what);
  return status != 0;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::printf("%s: no gfx1151 device, skipped\n", kTestName);
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice", kTestName))
    return 1;
  std::mt19937 random(1234);
  // Qwen3.5's heads (D 128, two value heads per key head), a decode step and
  // a verifying step of fewer and more tokens than snapshots, two sequences,
  // and the other widths.
  const Case cases[] = {
      {"decode, one snapshot", 1, 1, 2, 4, 128, 1},
      {"decode, four snapshots", 1, 1, 2, 4, 128, 4},
      {"three tokens, four snapshots", 1, 3, 2, 4, 128, 4},
      {"six tokens, four snapshots", 1, 6, 2, 4, 128, 4},
      {"two sequences", 2, 5, 2, 4, 128, 2},
      {"prompt of 40", 1, 40, 4, 4, 128, 1},
      {"width 32", 1, 4, 1, 2, 32, 2},
      {"width 64", 2, 3, 2, 2, 64, 3},
      {"width 256", 1, 3, 1, 1, 256, 2},
      // A cache's slots: apart and offset, fewer tokens than slots, and two
      // sequences.
      {"into a cache, two of four slots", 1, 2, 2, 4, 128, 4, true, 4096, 640},
      {"into a cache, two sequences", 2, 5, 2, 4, 64, 3, true, 0, 64},
      {"into a cache, no slot", 1, 3, 1, 2, 64, 0, true, 0, 0},
  };
  bool passed = true;
  std::printf("%s:\n", kTestName);
  for (const Case &c : cases)
    passed = runCase(c, random) && passed;
  passed = refuses("a width of 48", 1, 1, 1, 1, 48, 1) && passed;
  passed = refuses("value heads no multiple of key heads", 1, 1, 2, 3, 64, 1) &&
           passed;
  passed = refuses("no snapshot", 1, 1, 1, 1, 64, 0) && passed;
  passed = refuses("no tokens", 1, 0, 1, 1, 64, 1) && passed;
  return passed ? 0 : 1;
}
