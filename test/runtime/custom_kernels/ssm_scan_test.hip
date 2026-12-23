/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ssm_scan_test.hip - GGML's selective state-space scan on the GPU ---===//
//
// hip_ssm_scan_strided_f32 against a double-precision host scan: the outputs
// and the final states to a relative 1e-4, each sequence continuing the state
// row its id names, over dense x, B and C and over columns of one packed row
// with a skip, a dt bias and the states written in place; and an id out of
// range raising the error flag. One token runs a wave a row; several tokens
// four lanes a row when the state is 64, 96, 128 or 256 wide, else a wave.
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

constexpr const char *kTestName = "ssm_scan_test";

struct Case {
  const char *name;
  int64_t rows, sequences, tokens, heads, width, groups, stateWidth;
  // fp32 rounding grows with the tokens a state carries: a prompt of 128
  // reaches 1e-4 on any summation order.
  double tolerance = 1e-4;
};

/// GGML's Mamba-2 scan: per sequence s (state row ids[s]), head h (group
/// h / (H / G)) and channel d, for each token dt' = softplus(dt), the state
/// S = S * exp(dt' * a[h]) + B * x * dt', and the output S . C.
void reference(const Case &c, const std::vector<float> &states,
               const std::vector<float> &x, const std::vector<float> &dt,
               const std::vector<float> &a, const std::vector<float> &b,
               const std::vector<float> &cc, const std::vector<int32_t> &ids,
               std::vector<double> &out, std::vector<double> &finals) {
  const int64_t B = c.sequences, T = c.tokens, H = c.heads, D = c.width,
                G = c.groups, S = c.stateWidth;
  out.assign(static_cast<size_t>(B * T * H * D), 0.0);
  finals.assign(static_cast<size_t>(B * H * D * S), 0.0);
  std::vector<double> state(static_cast<size_t>(S));
  for (int64_t s = 0; s < B; ++s)
    for (int64_t h = 0; h < H; ++h)
      for (int64_t d = 0; d < D; ++d) {
        const int64_t group = h / (H / G);
        for (int64_t k = 0; k < S; ++k)
          state[k] = states[((ids[s] * H + h) * D + d) * S + k];
        for (int64_t t = 0; t < T; ++t) {
          const double raw = dt[(s * T + t) * H + h];
          const double step = raw <= 20.0 ? std::log1p(std::exp(raw)) : raw;
          const double decay = std::exp(step * a[h]);
          const double input = x[((s * T + t) * H + h) * D + d] * step;
          double sum = 0.0;
          for (int64_t k = 0; k < S; ++k) {
            const int64_t at = ((s * T + t) * G + group) * S + k;
            state[k] = state[k] * decay + b[at] * input;
            sum += state[k] * cc[at];
          }
          out[((s * T + t) * H + h) * D + d] = sum;
        }
        for (int64_t k = 0; k < S; ++k)
          finals[((s * H + h) * D + d) * S + k] = state[k];
      }
}

bool run(const Case &c, std::mt19937 &random) {
  const int64_t B = c.sequences, T = c.tokens, H = c.heads, D = c.width,
                G = c.groups, S = c.stateWidth;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::vector<float> states(static_cast<size_t>(c.rows * H * D * S)),
      x(static_cast<size_t>(B * T * H * D)), dt(static_cast<size_t>(B * T * H)),
      a(static_cast<size_t>(H)), b(static_cast<size_t>(B * T * G * S)),
      cc(b.size());
  for (float &v : states)
    v = 0.1f * normal(random);
  for (float &v : x)
    v = normal(random);
  for (float &v : dt)
    v = 2.0f * normal(random) - 1.0f;
  for (float &v : a)
    v = -4.0f * unit(random);
  for (float &v : b)
    v = 0.5f * normal(random);
  for (float &v : cc)
    v = 0.5f * normal(random);
  // Each sequence continues another row, the last first.
  std::vector<int32_t> ids(static_cast<size_t>(B));
  for (int64_t s = 0; s < B; ++s)
    ids[s] = static_cast<int32_t>(c.rows - 1 - s);
  std::vector<double> expectedOut, expectedFinal;
  reference(c, states, x, dt, a, b, cc, ids, expectedOut, expectedFinal);

  const size_t outElements = expectedOut.size() + expectedFinal.size();
  DeviceBuffer ds(states.size() * 4), dx(x.size() * 4), ddt(dt.size() * 4),
      da(a.size() * 4), db(b.size() * 4), dc(cc.size() * 4), dids(ids.size() * 4),
      dout(outElements * 4), dflag(4);
  const auto upload = [](DeviceBuffer &to, const void *from, size_t bytes) {
    return hipMemcpy(to.get(), from, bytes, hipMemcpyHostToDevice) ==
           hipSuccess;
  };
  const int zero = 0;
  if (!ds.get() || !dx.get() || !ddt.get() || !da.get() || !db.get() ||
      !dc.get() || !dids.get() || !dout.get() || !dflag.get() ||
      !upload(ds, states.data(), states.size() * 4) ||
      !upload(dx, x.data(), x.size() * 4) ||
      !upload(ddt, dt.data(), dt.size() * 4) ||
      !upload(da, a.data(), a.size() * 4) || !upload(db, b.data(), b.size() * 4) ||
      !upload(dc, cc.data(), cc.size() * 4) ||
      !upload(dids, ids.data(), ids.size() * 4) || !upload(dflag, &zero, 4)) {
    std::fprintf(stderr, "%s: %s: cannot set up the buffers\n", kTestName,
                 c.name);
    return false;
  }
  // Dense x, B and C.
  const int64_t strides[6] = {T * H * D, H * D, T * G * S, G * S, T * G * S,
                              G * S};
  const int status = hip_ssm_scan_strided_f32(
      nullptr, static_cast<const float *>(ds.get()),
      static_cast<const float *>(dx.get()), static_cast<const float *>(ddt.get()),
      static_cast<const float *>(da.get()), static_cast<const float *>(db.get()),
      static_cast<const float *>(dc.get()),
      static_cast<const int32_t *>(dids.get()), /*skip=*/nullptr,
      /*dt_bias=*/nullptr, static_cast<float *>(dout.get()),
      /*final_states=*/nullptr, strides, c.rows, B, T, H, D, G, S,
      dflag.get());
  std::vector<float> out(outElements);
  int flag = 0;
  if (status != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName) ||
      !checkHip(hipMemcpy(out.data(), dout.get(), outElements * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(&flag, dflag.get(), 4, hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName)) {
    std::fprintf(stderr, "%s: %s: the kernel failed (%d)\n", kTestName, c.name,
                 status);
    return false;
  }
  double outError = 0.0, stateError = 0.0;
  for (size_t i = 0; i < expectedOut.size(); ++i)
    outError = std::max(outError, std::abs(out[i] - expectedOut[i]) /
                                      (std::abs(expectedOut[i]) + 1e-2));
  for (size_t i = 0; i < expectedFinal.size(); ++i)
    stateError =
        std::max(stateError, std::abs(out[expectedOut.size() + i] -
                                      expectedFinal[i]) /
                                 (std::abs(expectedFinal[i]) + 1e-2));
  const bool passed =
      outError < c.tolerance && stateError < c.tolerance && flag == 0;
  std::printf("  %s %s: outputs %.2e, states %.2e, flag %d\n",
              passed ? "ok  " : "FAIL", c.name, outError, stateError, flag);
  return passed;
}

/// hip_ssm_scan_strided_f32 as Mamba-2's layer runs it: x, B and C columns of
/// one packed row a token ([x | B | C], one sequence), dt's bias added, D x
/// added to the outputs, the final states written over the one-row state they
/// were read from.
bool runPacked(const Case &c, std::mt19937 &random) {
  const int64_t T = c.tokens, H = c.heads, D = c.width, G = c.groups,
                S = c.stateWidth;
  const int64_t width = H * D + 2 * G * S;
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::vector<float> states(static_cast<size_t>(H * D * S)),
      packed(static_cast<size_t>(T * width)), dt(static_cast<size_t>(T * H)),
      a(static_cast<size_t>(H)), skip(static_cast<size_t>(H)),
      bias(static_cast<size_t>(H));
  for (float &v : states)
    v = 0.1f * normal(random);
  for (float &v : packed)
    v = 0.5f * normal(random);
  for (float &v : dt)
    v = 2.0f * normal(random) - 1.0f;
  for (float &v : a)
    v = -4.0f * unit(random);
  for (float &v : skip)
    v = normal(random);
  for (float &v : bias)
    v = normal(random);
  // The dense operands the reference takes.
  std::vector<float> x(static_cast<size_t>(T * H * D)),
      b(static_cast<size_t>(T * G * S)), cc(b.size());
  for (int64_t t = 0; t < T; ++t) {
    std::copy_n(&packed[t * width], H * D, &x[t * H * D]);
    std::copy_n(&packed[t * width + H * D], G * S, &b[t * G * S]);
    std::copy_n(&packed[t * width + H * D + G * S], G * S, &cc[t * G * S]);
  }
  const Case dense{c.name, 1, 1, T, H, D, G, S};
  const std::vector<int32_t> ids{0};
  std::vector<double> expectedOut, expectedFinal;
  std::vector<float> biased(dt);
  for (int64_t t = 0; t < T; ++t)
    for (int64_t h = 0; h < H; ++h)
      biased[t * H + h] += bias[h];
  reference(dense, states, x, biased, a, b, cc, ids, expectedOut,
            expectedFinal);
  for (int64_t t = 0; t < T; ++t)
    for (int64_t h = 0; h < H; ++h)
      for (int64_t d = 0; d < D; ++d)
        expectedOut[(t * H + h) * D + d] += skip[h] * x[(t * H + h) * D + d];

  DeviceBuffer ds(states.size() * 4), dp(packed.size() * 4),
      ddt(dt.size() * 4), da(a.size() * 4), dskip(skip.size() * 4),
      dbias(bias.size() * 4),
      dids(4), dout((expectedOut.size() + expectedFinal.size()) * 4),
      dflag(4);
  const auto upload = [](DeviceBuffer &to, const void *from, size_t bytes) {
    return hipMemcpy(to.get(), from, bytes, hipMemcpyHostToDevice) ==
           hipSuccess;
  };
  const int zero = 0;
  if (!upload(ds, states.data(), states.size() * 4) ||
      !upload(dp, packed.data(), packed.size() * 4) ||
      !upload(ddt, dt.data(), dt.size() * 4) ||
      !upload(da, a.data(), a.size() * 4) ||
      !upload(dskip, skip.data(), skip.size() * 4) ||
      !upload(dbias, bias.data(), bias.size() * 4) ||
      !upload(dids, ids.data(), 4) || !upload(dflag, &zero, 4))
    return false;
  const float *base = static_cast<const float *>(dp.get());
  const int64_t strides[6] = {T * width, width, T * width,
                              width,     T * width, width};
  const int status = hip_ssm_scan_strided_f32(
      nullptr, static_cast<const float *>(ds.get()), base,
      static_cast<const float *>(ddt.get()),
      static_cast<const float *>(da.get()), base + H * D,
      base + H * D + G * S, static_cast<const int32_t *>(dids.get()),
      static_cast<const float *>(dskip.get()),
      static_cast<const float *>(dbias.get()),
      static_cast<float *>(dout.get()), static_cast<float *>(ds.get()),
      strides, 1, 1, T, H, D, G, S, dflag.get());
  std::vector<float> out(expectedOut.size()), finals(expectedFinal.size());
  if (status != 0 ||
      !checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize", kTestName) ||
      !checkHip(hipMemcpy(out.data(), dout.get(), out.size() * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName) ||
      !checkHip(hipMemcpy(finals.data(), ds.get(), finals.size() * 4,
                          hipMemcpyDeviceToHost),
                "hipMemcpy", kTestName))
    return false;
  double outError = 0.0, stateError = 0.0;
  for (size_t i = 0; i < out.size(); ++i)
    outError = std::max(outError, std::abs(out[i] - expectedOut[i]) /
                                      (std::abs(expectedOut[i]) + 1e-2));
  for (size_t i = 0; i < finals.size(); ++i)
    stateError = std::max(stateError, std::abs(finals[i] - expectedFinal[i]) /
                                          (std::abs(expectedFinal[i]) + 1e-2));
  const bool passed = outError < 1e-4 && stateError < 1e-4;
  std::printf("  %s %s, packed xBC, dt bias, D, states in place: outputs %.2e, states "
              "%.2e\n",
              passed ? "ok  " : "FAIL", c.name, outError, stateError);
  return passed;
}

/// An id past the state rows raises the flag.
bool raisesFlag() {
  const float zeros[64] = {};
  const int32_t id = 5;
  DeviceBuffer data(sizeof(zeros)), ids(4), out(sizeof(zeros) * 4), flag(4);
  const int zero = 0;
  if (!data.get() || !ids.get() || !out.get() || !flag.get() ||
      hipMemcpy(data.get(), zeros, sizeof(zeros), hipMemcpyHostToDevice) !=
          hipSuccess ||
      hipMemcpy(ids.get(), &id, 4, hipMemcpyHostToDevice) != hipSuccess ||
      hipMemcpy(flag.get(), &zero, 4, hipMemcpyHostToDevice) != hipSuccess)
    return false;
  const float *d = static_cast<const float *>(data.get());
  const int64_t strides[6] = {1, 1, 32, 32, 32, 32};
  const int status = hip_ssm_scan_strided_f32(
      nullptr, d, d, d, d, d, d, static_cast<const int32_t *>(ids.get()),
      nullptr, nullptr, static_cast<float *>(out.get()), nullptr, strides, 1,
      1, 1, 1, 1, 1, 32, flag.get());
  int raised = 0;
  const bool ok = status == 0 && hipDeviceSynchronize() == hipSuccess &&
                  hipMemcpy(&raised, flag.get(), 4, hipMemcpyDeviceToHost) ==
                      hipSuccess &&
                  raised != 0;
  std::printf("  %s an id out of range raises the flag\n", ok ? "ok  " : "FAIL");
  return ok;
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
  // Nemotron-H's Mamba-2 heads (64 wide, a state of 128, 8 groups), a decode
  // step and a prompt, two sequences, and widths the fixed kernels do not take.
  const Case cases[] = {
      {"decode, state 128", 2, 1, 1, 16, 64, 8, 128},
      {"prompt of 37", 1, 1, 37, 16, 64, 8, 128},
      {"two sequences", 4, 2, 5, 8, 16, 2, 64},
      {"state 256", 1, 1, 3, 4, 8, 1, 256},
      {"state 96, prompt of 64", 1, 1, 64, 8, 16, 2, 96},
      {"prompt of 128", 1, 1, 128, 16, 64, 8, 128, 5e-4},
      {"state 48 (bounds checked)", 2, 1, 4, 4, 8, 4, 48},
  };
  bool passed = true;
  std::printf("%s:\n", kTestName);
  for (const Case &c : cases)
    passed = run(c, random) && passed;
  for (const Case &c : {Case{"decode", 1, 1, 1, 16, 64, 8, 128},
                        Case{"prompt of 19", 1, 1, 19, 16, 64, 8, 128}})
    passed = runPacked(c, random) && passed;
  passed = raisesFlag() && passed;
  std::printf("%s: %s\n", kTestName, passed ? "passed" : "FAILED");
  return passed ? 0 : 1;
}
