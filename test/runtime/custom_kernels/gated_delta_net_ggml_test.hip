/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- gated_delta_net_ggml_test.hip - GGML's gated delta rule on the GPU -===//
//
// hip_gated_delta_net_ggml and its replay against a double-precision host
// recurrence:
// attention to a relative 1e-4 (5e-3 for a prompt given the workspace, which
// runs on the chunked kernels),
// every snapshot slot the step writes to as much of the state's scale, and the slots it does not write left as they were -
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

/// A prompt's chunk preparation workspace when `prepared` and it takes one.
struct Workspace {
  explicit Workspace(size_t bytes) : buffer(bytes ? bytes : 1), bytes(bytes) {}
  void *get() const { return bytes ? buffer.get() : nullptr; }
  DeviceBuffer buffer;
  size_t bytes;
};

bool runCase(const Case &c, std::mt19937 &random, bool prepared) {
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
  const Workspace workspace(
      prepared ? hip_gated_delta_net_ggml_workspace_bytes(B, T, Hv, D) : 0);
  const int status = hip_gated_delta_net_ggml(
      nullptr, static_cast<const float *>(dq.get()),
      static_cast<const float *>(dk.get()),
      static_cast<const float *>(dv.get()),
      static_cast<const float *>(dg.get()),
      static_cast<const float *>(db.get()),
      static_cast<const float *>(ds.get()), static_cast<float *>(dout.get()),
      c.cached ? static_cast<float *>(dcache.get()) + c.firstElement : nullptr,
      c.cached ? slotStride : 0, B, T, Hk, Hv, D, c.snapshots,
      workspace.get(), nullptr);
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
  // A prompt given the workspace whose only snapshot is its last state runs
  // chunked, its q and k entering the matrix cores' products in fp16: about
  // 2^-11 of each, a few of which the decaying state holds at a time.
  const bool chunked = prepared && T >= 16 && D == 128 && c.snapshots == 1;
  const double tolerance = chunked ? 5e-3 : 1e-4;
  const bool passed =
      outError < tolerance && stateError < tolerance && untouched == 0;
  std::printf("  %s %s%s: attention %.2e, states %.2e, slots written past "
              "the step %zu\n",
              passed ? "ok  " : "FAIL", c.name, prepared ? ", prepared" : "",
              outError, stateError, untouched);
  return passed;
}

/// A packed rule's replay: `count` of `pending` tokens run first, the state
/// they leave kept or not, and whether the rule writes its step's inputs.
struct PackedReplay {
  int64_t pending = 0;
  int32_t count = 0;
  bool keep = false;
  bool inputs = false;
};

/// hip_gated_delta_net_ggml_packed (one sequence): q, k and v heads of each
/// token's packed row, q and k L2-normalized with D times `epsilon`, the
/// gate exp(a softplus(alpha + dt_bias)) and beta sigmoid(beta) - against the
/// reference of the same values in GGML's form: the attention and the state
/// after the last token (after the replay's, kept), and the step's inputs
/// as they are written.
bool runPacked(const char *name, int64_t tokens, int64_t keyHeads,
               int64_t valueHeads, int64_t width, std::mt19937 &random,
               bool prepared, PackedReplay replayed = {}) {
  const int64_t D = width, Hk = keyHeads, Hv = valueHeads, T = tokens;
  const int64_t rowWidth = (2 * Hk + Hv) * D;
  const float epsilon = 1e-6f;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::vector<float> packed(static_cast<size_t>(T * rowWidth));
  for (float &x : packed)
    x = normal(random);
  std::vector<float> alpha(static_cast<size_t>(T * Hv)), beta(alpha.size());
  std::vector<float> dtBias(static_cast<size_t>(Hv)), a(dtBias.size());
  for (float &x : alpha)
    x = normal(random);
  for (float &x : beta)
    x = normal(random);
  for (float &x : dtBias)
    x = 0.5f * normal(random);
  for (float &x : a)
    x = -unit(random); // a negative coefficient: a decay
  std::vector<float> state(static_cast<size_t>(Hv * D * D));
  for (float &x : state)
    x = 0.1f * normal(random);

  // The same values in GGML's form.
  std::vector<float> q(static_cast<size_t>(T * Hk * D)), k(q.size());
  std::vector<float> v(static_cast<size_t>(T * Hv * D));
  std::vector<float> g(alpha.size()), b(alpha.size());
  for (int64_t t = 0; t < T; ++t) {
    const float *row = &packed[t * rowWidth];
    for (int64_t h = 0; h < Hk; ++h)
      for (int part = 0; part < 2; ++part) {
        const float *x = row + (part * Hk + h) * D;
        double sum = 0.0;
        for (int64_t i = 0; i < D; ++i)
          sum += static_cast<double>(x[i]) * x[i];
        const double inverse = 1.0 / std::sqrt(sum + D * epsilon);
        float *to = &(part ? k : q)[(t * Hk + h) * D];
        for (int64_t i = 0; i < D; ++i)
          to[i] = static_cast<float>(x[i] * inverse);
      }
    for (int64_t i = 0; i < Hv * D; ++i)
      v[t * Hv * D + i] = row[2 * Hk * D + i];
    for (int64_t h = 0; h < Hv; ++h) {
      const double x = alpha[t * Hv + h] + dtBias[h];
      const double softplus = x > 20.0 ? x : std::log1p(std::exp(x));
      g[t * Hv + h] = static_cast<float>(a[h] * softplus);
      b[t * Hv + h] =
          static_cast<float>(1.0 / (1.0 + std::exp(-beta[t * Hv + h])));
    }
  }
  // The replay's pending tokens (normalized keys, values, log gates then
  // betas), run on the host over the state the step starts from.
  const int64_t P = replayed.pending;
  std::vector<float> pendingKeys(static_cast<size_t>(P * Hk * D));
  std::vector<float> pendingValues(static_cast<size_t>(P * Hv * D));
  std::vector<float> pendingGates(static_cast<size_t>(2 * P * Hv));
  for (int64_t r = 0; r < P * Hk; ++r) {
    double norm = 0.0;
    for (int64_t i = 0; i < D; ++i) {
      pendingKeys[r * D + i] = normal(random);
      norm += static_cast<double>(pendingKeys[r * D + i]) *
              pendingKeys[r * D + i];
    }
    for (int64_t i = 0; i < D; ++i)
      pendingKeys[r * D + i] =
          static_cast<float>(pendingKeys[r * D + i] / std::sqrt(norm));
  }
  for (float &x : pendingValues)
    x = normal(random);
  for (int64_t t = 0; t < P; ++t)
    for (int64_t h = 0; h < Hv; ++h) {
      pendingGates[t * Hv + h] = -2.0f * unit(random);
      pendingGates[(P + t) * Hv + h] = unit(random);
    }
  std::vector<double> start(state.begin(), state.end());
  for (int64_t h = 0; h < Hv; ++h)
    for (int64_t t = 0; t < replayed.count; ++t) {
      const float *kt = &pendingKeys[(t * Hk + h % Hk) * D];
      const double gate = std::exp(
          static_cast<double>(pendingGates[t * Hv + h]));
      const double beta_ = pendingGates[(P + t) * Hv + h];
      for (int64_t row = 0; row < D; ++row) {
        double *sr = &start[(h * D + row) * D];
        double kv = 0.0;
        for (int64_t i = 0; i < D; ++i) {
          sr[i] *= gate;
          kv += sr[i] * kt[i];
        }
        const double delta =
            beta_ * (pendingValues[(t * Hv + h) * D + row] - kv);
        for (int64_t i = 0; i < D; ++i)
          sr[i] += kt[i] * delta;
      }
    }

  const Case c{name, 1, T, Hk, Hv, D, 1};
  std::vector<double> expectedOut, expectedSlots;
  std::vector<bool> written;
  reference(c, q, k, v, g, b, std::vector<float>(start.begin(), start.end()),
            expectedOut, expectedSlots, written);
  if (replayed.keep)
    expectedSlots = start;

  const int32_t count = replayed.count;
  DeviceBuffer dPacked(packed.size() * 4), dAlpha(alpha.size() * 4),
      dBeta(beta.size() * 4), dBias(dtBias.size() * 4), dA(a.size() * 4),
      dState(state.size() * 4), dOut(expectedOut.size() * 4),
      dFinal(state.size() * 4), dKeys(pendingKeys.size() * 4 + 4),
      dValues(pendingValues.size() * 4 + 4), dGates(pendingGates.size() * 4 + 4),
      dCount(4), dStepKeys(k.size() * 4), dStepValues(v.size() * 4),
      dStepGates(g.size() * 4), dStepBetas(b.size() * 4);
  const auto upload = [](DeviceBuffer &to, const std::vector<float> &from) {
    return hipMemcpy(to.get(), from.data(), from.size() * 4,
                     hipMemcpyHostToDevice) == hipSuccess;
  };
  if (!upload(dPacked, packed) || !upload(dAlpha, alpha) ||
      !upload(dBeta, beta) || !upload(dBias, dtBias) || !upload(dA, a) ||
      !upload(dState, state) || !upload(dKeys, pendingKeys) ||
      !upload(dValues, pendingValues) || !upload(dGates, pendingGates) ||
      hipMemcpy(dCount.get(), &count, 4, hipMemcpyHostToDevice) !=
          hipSuccess) {
    std::fprintf(stderr, "%s: %s: cannot set up the buffers\n", kTestName,
                 name);
    return false;
  }
  hip_gated_delta_net_ggml_replay_t replay{};
  replay.keys = static_cast<const float *>(dKeys.get());
  replay.values = static_cast<const float *>(dValues.get());
  replay.gates = static_cast<const float *>(dGates.get());
  replay.counts = static_cast<const int32_t *>(dCount.get());
  replay.pending = P;
  replay.keep = replayed.keep;
  hip_gated_delta_net_ggml_inputs_t inputs{
      static_cast<float *>(dStepKeys.get()),
      static_cast<float *>(dStepValues.get()),
      static_cast<float *>(dStepGates.get()),
      static_cast<float *>(dStepBetas.get())};
  const Workspace workspace(
      prepared ? hip_gated_delta_net_ggml_workspace_bytes(1, T, Hv, D) : 0);
  const int status = hip_gated_delta_net_ggml_packed(
      nullptr, static_cast<const float *>(dPacked.get()),
      static_cast<const float *>(dAlpha.get()),
      static_cast<const float *>(dBeta.get()),
      static_cast<const float *>(dBias.get()),
      static_cast<const float *>(dA.get()),
      static_cast<const float *>(dState.get()),
      static_cast<float *>(dOut.get()), static_cast<float *>(dFinal.get()), T,
      Hk, Hv, D, epsilon, workspace.get(), P > 0 ? &replay : nullptr,
      replayed.inputs ? &inputs : nullptr);
  std::vector<float> out(expectedOut.size()), final(state.size());
  if (status != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName) ||
      !checkHip(hipMemcpy(out.data(), dOut.get(), out.size() * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(final.data(), dFinal.get(), final.size() * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName)) {
    std::fprintf(stderr, "%s: %s: the kernel failed (%d)\n", kTestName, name,
                 status);
    return false;
  }
  // The step's inputs, as GGML's form reads them.
  double inputError = 0.0;
  if (replayed.inputs) {
    const std::pair<const DeviceBuffer *, const std::vector<float> *>
        expectedInputs[] = {{&dStepKeys, &k},
                            {&dStepValues, &v},
                            {&dStepGates, &g},
                            {&dStepBetas, &b}};
    for (const auto &[buffer, expected] : expectedInputs) {
      std::vector<float> got(expected->size());
      if (!checkHip(hipMemcpy(got.data(), buffer->get(), got.size() * 4,
                              hipMemcpyDeviceToHost),
                    "hipMemcpy", kTestName))
        return false;
      for (size_t i = 0; i < got.size(); ++i)
        inputError = std::max(inputError, std::abs(got[i] - (*expected)[i]) /
                                              (std::abs((*expected)[i]) + 1e-2));
    }
  }
  double outError = 0.0, stateError = 0.0;
  for (size_t i = 0; i < out.size(); ++i)
    outError = std::max(outError, std::abs(out[i] - expectedOut[i]) /
                                      (std::abs(expectedOut[i]) + 1e-2));
  for (size_t i = 0; i < final.size(); ++i)
    stateError = std::max(stateError, std::abs(final[i] - expectedSlots[i]) /
                                          (std::abs(expectedSlots[i]) + 1e-1));
  // As runCase: a prompt given the workspace runs chunked.
  const double tolerance = prepared && T >= 16 && D == 128 ? 5e-3 : 1e-4;
  const bool passed =
      outError < tolerance && stateError < tolerance && inputError < 1e-5;
  std::printf("  %s packed %s%s: attention %.2e, state %.2e, inputs %.2e\n",
              passed ? "ok  " : "FAIL", name, prepared ? ", prepared" : "",
              outError, stateError, inputError);
  return passed;
}

/// Where a replaying rule writes its snapshot: after the attention, into a
/// cache of its own, or over the initial state.
enum class SnapshotForm { Packed, Cache, InPlace };

/// hip_gated_delta_net_ggml with a replay: the first counts[b] of sequence
/// b's P pending tokens (gates, then betas, in one array) run before the
/// step's, against the host recurrence; kept, the snapshot is the state they
/// leave.
bool runReplay(const char *name, int64_t batch, int64_t tokens,
               int64_t pending, std::vector<int32_t> counts, int64_t keyHeads,
               int64_t valueHeads, int64_t width, bool keep, SnapshotForm form,
               bool prepared, std::mt19937 &random) {
  const int64_t B = batch, T = tokens, P = pending, Hk = keyHeads,
                Hv = valueHeads, D = width;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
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
  std::vector<float> keys = unitRows(B * P * Hk);
  std::vector<float> v(static_cast<size_t>(B * T * Hv * D));
  std::vector<float> g(static_cast<size_t>(B * T * Hv)), beta(g.size());
  std::vector<float> values(static_cast<size_t>(B * P * Hv * D));
  std::vector<float> gates(static_cast<size_t>(B * 2 * P * Hv));
  std::vector<float> state(static_cast<size_t>(B * Hv * D * D));
  for (std::vector<float> *x : {&v, &values})
    for (float &e : *x)
      e = normal(random);
  for (size_t i = 0; i < g.size(); ++i) {
    g[i] = -2.0f * unit(random);
    beta[i] = unit(random);
  }
  for (int64_t b = 0; b < B; ++b)
    for (int64_t t = 0; t < P; ++t)
      for (int64_t h = 0; h < Hv; ++h) {
        gates[(b * 2 * P + t) * Hv + h] = -2.0f * unit(random);
        gates[(b * 2 * P + P + t) * Hv + h] = unit(random);
      }
  for (float &x : state)
    x = 0.1f * normal(random);

  // The replay on the host, then the step from the state it leaves.
  std::vector<double> replayed(state.begin(), state.end());
  for (int64_t b = 0; b < B; ++b)
    for (int64_t h = 0; h < Hv; ++h)
      for (int64_t t = 0; t < counts[b]; ++t) {
        const float *kt = &keys[((b * P + t) * Hk + h % Hk) * D];
        const float *vt = &values[((b * P + t) * Hv + h) * D];
        const double gate =
            std::exp(static_cast<double>(gates[(b * 2 * P + t) * Hv + h]));
        const double beta_ = gates[(b * 2 * P + P + t) * Hv + h];
        for (int64_t row = 0; row < D; ++row) {
          double *sr = &replayed[((b * Hv + h) * D + row) * D];
          double kv = 0.0;
          for (int64_t i = 0; i < D; ++i) {
            sr[i] *= gate;
            kv += sr[i] * kt[i];
          }
          const double delta = beta_ * (vt[row] - kv);
          for (int64_t i = 0; i < D; ++i)
            sr[i] += kt[i] * delta;
        }
      }
  const Case c{name, B, T, Hk, Hv, D, 1};
  std::vector<double> expectedOut, expectedSlots;
  std::vector<bool> written;
  reference(c, q, k, v, g, beta,
            std::vector<float>(replayed.begin(), replayed.end()), expectedOut,
            expectedSlots, written);
  if (keep)
    expectedSlots = replayed;

  const size_t stateElements = state.size();
  const size_t outElements =
      expectedOut.size() + (form == SnapshotForm::Packed ? stateElements : 0);
  DeviceBuffer dq(q.size() * 4), dk(k.size() * 4), dv(v.size() * 4),
      dg(g.size() * 4), db(beta.size() * 4), ds(stateElements * 4),
      dout(outElements * 4), dcache(stateElements * 4),
      dKeys(keys.size() * 4), dValues(values.size() * 4),
      dGates(gates.size() * 4), dCounts(counts.size() * 4);
  const auto upload = [](DeviceBuffer &to, const void *from, size_t bytes) {
    return hipMemcpy(to.get(), from, bytes, hipMemcpyHostToDevice) ==
           hipSuccess;
  };
  if (!upload(dq, q.data(), q.size() * 4) ||
      !upload(dk, k.data(), k.size() * 4) ||
      !upload(dv, v.data(), v.size() * 4) ||
      !upload(dg, g.data(), g.size() * 4) ||
      !upload(db, beta.data(), beta.size() * 4) ||
      !upload(ds, state.data(), stateElements * 4) ||
      !upload(dKeys, keys.data(), keys.size() * 4) ||
      !upload(dValues, values.data(), values.size() * 4) ||
      !upload(dGates, gates.data(), gates.size() * 4) ||
      !upload(dCounts, counts.data(), counts.size() * 4)) {
    std::fprintf(stderr, "%s: replay %s: cannot set up the buffers\n",
                 kTestName, name);
    return false;
  }
  hip_gated_delta_net_ggml_replay_t replay{};
  replay.keys = static_cast<const float *>(dKeys.get());
  replay.values = static_cast<const float *>(dValues.get());
  replay.gates = static_cast<const float *>(dGates.get());
  replay.counts = static_cast<const int32_t *>(dCounts.get());
  replay.pending = P;
  replay.keep = keep;
  float *states = form == SnapshotForm::Packed ? nullptr
                  : form == SnapshotForm::Cache
                      ? static_cast<float *>(dcache.get())
                      : static_cast<float *>(ds.get());
  const Workspace workspace(
      prepared ? hip_gated_delta_net_ggml_workspace_bytes(B, T, Hv, D) : 0);
  const int status = hip_gated_delta_net_ggml(
      nullptr, static_cast<const float *>(dq.get()),
      static_cast<const float *>(dk.get()),
      static_cast<const float *>(dv.get()),
      static_cast<const float *>(dg.get()),
      static_cast<const float *>(db.get()),
      static_cast<const float *>(ds.get()), static_cast<float *>(dout.get()),
      states, states ? static_cast<int64_t>(stateElements) : 0, B, T, Hk, Hv,
      D, 1, workspace.get(), &replay);
  std::vector<float> out(outElements), snapshot(stateElements);
  const void *snapshotAt =
      form == SnapshotForm::Packed
          ? static_cast<const void *>(static_cast<float *>(dout.get()) +
                                      expectedOut.size())
          : static_cast<const void *>(states);
  if (status != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName) ||
      !checkHip(hipMemcpy(out.data(), dout.get(), outElements * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(snapshot.data(), snapshotAt, stateElements * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName)) {
    std::fprintf(stderr, "%s: replay %s: the kernel failed (%d)\n", kTestName,
                 name, status);
    return false;
  }
  double outError = 0.0, stateError = 0.0;
  for (size_t i = 0; i < expectedOut.size(); ++i)
    outError = std::max(outError, std::abs(out[i] - expectedOut[i]) /
                                      (std::abs(expectedOut[i]) + 1e-2));
  for (size_t i = 0; i < stateElements; ++i)
    stateError = std::max(stateError, std::abs(snapshot[i] - expectedSlots[i]) /
                                          (std::abs(expectedSlots[i]) + 1e-1));
  const bool chunked = prepared && !keep && T >= 16 && D == 128;
  const double tolerance = chunked ? 5e-3 : 1e-4;
  const bool passed = outError < tolerance && stateError < tolerance;
  std::printf("  %s replay %s%s: attention %.2e, state %.2e\n",
              passed ? "ok  " : "FAIL", name, prepared ? ", prepared" : "",
              outError, stateError);
  return passed;
}

bool refuses(const char *what, int64_t batch, int64_t tokens, int64_t keyHeads,
             int64_t valueHeads, int64_t width, int64_t snapshots) {
  float dummy = 0.0f;
  const int status = hip_gated_delta_net_ggml(
      nullptr, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, &dummy, nullptr,
      0, batch, tokens, keyHeads, valueHeads, width, snapshots, nullptr,
      nullptr);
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
      // Prompts run chunked: a last partial chunk, two sequences, value heads
      // reading key heads h mod their count, a cache's slot.
      {"prompt of 77, two sequences", 2, 77, 2, 6, 128, 1},
      {"prompt of 64 into a cache", 1, 64, 2, 4, 128, 1, true, 1024, 256},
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
  // Each case without the workspace (token by token), then with it where it
  // takes one (a prompt: the chunked kernels).
  for (const bool prepared : {false, true})
    for (const Case &c : cases)
      if (!prepared || hip_gated_delta_net_ggml_workspace_bytes(
                           c.batch, c.tokens, c.valueHeads, c.width) != 0)
        passed = runCase(c, random, prepared) && passed;
  // The packed form (Qwen3.8's): a decode step, a few tokens, prompts.
  for (const bool prepared : {false, true}) {
    passed = runPacked("decode", 1, 2, 4, 128, random, prepared) && passed;
    passed = runPacked("five tokens, width 64", 5, 2, 4, 64, random,
                       prepared) &&
             passed;
    passed = runPacked("prompt of 50", 50, 2, 6, 128, random, prepared) &&
             passed;
    passed = runPacked("prompt of 96", 96, 4, 4, 128, random, prepared) &&
             passed;
    passed = runPacked("prompt of 512", 512, 2, 4, 128, random, prepared) &&
             passed;
    // A verifying step keeping its replay's state and writing its inputs
    // pending, all or some of the pending tokens; a step committing its
    // state after a replay (a prompt: chunked when prepared).
    passed = runPacked("kept replay, inputs", 3, 2, 4, 128, random, prepared,
                       {3, 3, true, true}) &&
             passed;
    passed = runPacked("kept replay of one, width 64", 2, 1, 2, 64, random,
                       prepared, {3, 1, true, true}) &&
             passed;
    passed = runPacked("decode after a replay", 1, 2, 4, 128, random, prepared,
                       {3, 2, false, false}) &&
             passed;
    passed = runPacked("prompt of 40 after a replay", 40, 2, 4, 128, random,
                       prepared, {3, 3, false, false}) &&
             passed;
  }
  // The replay: all pending tokens, some, none, two sequences, the widths.
  using Form = SnapshotForm;
  for (const bool prepared : {false, true}) {
    // A verifying step: the replayed state kept, the step's attention alone;
    // over the cache's own state, in a cache, after the attention.
    passed = runReplay("kept, three tokens over the state", 1, 3, 3, {2}, 2, 4,
                       128, true, Form::InPlace, prepared, random) &&
             passed;
    passed = runReplay("kept, into a cache", 2, 3, 4, {3, 0}, 2, 4, 128, true,
                       Form::Cache, prepared, random) &&
             passed;
    passed = runReplay("kept, after the attention", 1, 2, 3, {3}, 1, 2, 64,
                       true, Form::Packed, prepared, random) &&
             passed;
    // A step that commits its state: a decode step, and prompts (chunked
    // when prepared) from the replayed state.
    passed = runReplay("decode over the state", 1, 1, 3, {1}, 2, 4, 128, false,
                       Form::InPlace, prepared, random) &&
             passed;
    passed = runReplay("prompt of 40 over the state", 1, 40, 3, {3}, 2, 4, 128,
                       false, Form::InPlace, prepared, random) &&
             passed;
    passed = runReplay("prompt of 37, two sequences", 2, 37, 4, {1, 4}, 2, 6,
                       128, false, Form::Packed, prepared, random) &&
             passed;
    passed = runReplay("width 32", 1, 2, 2, {1}, 1, 2, 32, false, Form::Cache,
                       prepared, random) &&
             passed;
    passed = runReplay("width 256", 1, 3, 3, {3}, 1, 1, 256, true,
                       Form::Packed, prepared, random) &&
             passed;
  }
  passed = refuses("a width of 48", 1, 1, 1, 1, 48, 1) && passed;
  passed = refuses("value heads no multiple of key heads", 1, 1, 2, 3, 64, 1) &&
           passed;
  passed = refuses("no snapshot", 1, 1, 1, 1, 64, 0) && passed;
  passed = refuses("no tokens", 1, 0, 1, 1, 64, 1) && passed;
  return passed ? 0 : 1;
}
