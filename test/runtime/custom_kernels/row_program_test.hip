/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_row_program against the host: a sandwich norm's chain - two rows'
// norms by their weights, their sum, its norm, the residual added, a layer
// scale, a product of rows, a sum with a vector, and the next norm - its F32
// outputs within float rounding of the host's, and its Q8_1 output byte for
// byte hip_quantize_q8_1's of the value it quantizes (also stored F32), for
// one row and a few, across row widths a thread holds 1 to 6 values of.

#include "HipTestSupport.h"
#include "hip/kquant_abi.h"
#include "hip/row_program_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr char kTestName[] = "row_program_test";
using hipdnn_ep::test::DeviceBuffer;

bool checkHip(hipError_t error, const char *what) {
  return hipdnn_ep::test::checkHip(error, what, kTestName);
}

template <typename T> bool upload(DeviceBuffer &to, const std::vector<T> &from) {
  return to.get() && checkHip(hipMemcpy(to.get(), from.data(),
                                        from.size() * sizeof(T),
                                        hipMemcpyHostToDevice),
                              "H2D");
}

template <typename T>
std::vector<T> download(const DeviceBuffer &from, size_t count) {
  std::vector<T> host(count);
  checkHip(hipMemcpy(host.data(), from.get(), count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "D2H");
  return host;
}

int32_t bits(float value) {
  int32_t result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

bool run(hipStream_t stream, int64_t rows, int64_t K) {
  const float epsilon = 1e-6f;
  auto make = [](size_t n, float phase) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i)
      v[i] = std::sin(static_cast<float>(i) * 0.037f + phase) *
             (1.0f + 0.3f * std::cos(static_cast<float>(i) * 0.011f));
    return v;
  };
  const auto a = make(rows * K, 0.1f), b = make(rows * K, 1.3f),
             r = make(rows * K, 2.2f);
  const auto w0 = make(K, 0.5f), w1 = make(K, 0.9f), w2 = make(K, 1.7f),
             w3 = make(K, 2.9f), bias = make(K, 0.3f);
  const std::vector<float> scale = {0.75f};
  // Rows a, b, r; vectors w0..w3, bias, scale. Registers: 0..3.
  const int32_t e = bits(epsilon);
  const std::vector<int32_t> code = {
      HIP_ROW_LOAD, 0, 0, 0,          HIP_ROW_RMS, 0, 0, e,
      HIP_ROW_SCALE, 0, 0, 0,         HIP_ROW_MUL_VECTOR, 0, 0, 0,
      HIP_ROW_LOAD, 1, 1, 0,          HIP_ROW_RMS, 0, 1, e,
      HIP_ROW_SCALE, 1, 1, 0,         HIP_ROW_MUL_VECTOR, 1, 1, 1,
      HIP_ROW_ADD, 0, 0, 1,           HIP_ROW_RMS, 1, 0, e,
      HIP_ROW_SCALE, 0, 0, 1,         HIP_ROW_MUL_VECTOR, 0, 0, 2,
      HIP_ROW_LOAD, 2, 2, 0,          HIP_ROW_ADD, 0, 0, 2,
      HIP_ROW_MUL_SCALAR, 0, 0, 5,    HIP_ROW_STORE, 0, 0, 0,
      HIP_ROW_MUL, 3, 0, 2,           HIP_ROW_ADD_VECTOR, 3, 3, 4,
      HIP_ROW_STORE, 1, 3, 0,         HIP_ROW_RMS, 0, 0, e,
      HIP_ROW_SCALE, 1, 0, 0,         HIP_ROW_MUL_VECTOR, 1, 1, 3,
      HIP_ROW_STORE, 2, 1, 0,         HIP_ROW_STORE_Q8, 3, 1, 0};
  // The host's, each step an F32 operation as the kernel's.
  std::vector<float> out0(rows * K), out1(rows * K), out2(rows * K);
  for (int64_t t = 0; t < rows; ++t) {
    auto inverse = [&](const std::vector<float> &x) {
      double squares = 0.0;
      for (float v : x)
        squares += double(v) * v;
      return 1.0f / std::sqrt(static_cast<float>(squares / K) + epsilon);
    };
    std::vector<float> x(a.begin() + t * K, a.begin() + (t + 1) * K),
        y(b.begin() + t * K, b.begin() + (t + 1) * K);
    const float ix = inverse(x), iy = inverse(y);
    std::vector<float> s(K);
    for (int64_t k = 0; k < K; ++k)
      s[k] = x[k] * ix * w0[k] + y[k] * iy * w1[k];
    const float is = inverse(s);
    std::vector<float> h(K);
    for (int64_t k = 0; k < K; ++k) {
      h[k] = (s[k] * is * w2[k] + r[t * K + k]) * scale[0];
      out0[t * K + k] = h[k];
      out1[t * K + k] = h[k] * r[t * K + k] + bias[k];
    }
    const float ih = inverse(h);
    for (int64_t k = 0; k < K; ++k)
      out2[t * K + k] = h[k] * ih * w3[k];
  }
  DeviceBuffer da(a.size() * 4), db(b.size() * 4), dr(r.size() * 4),
      dw0(K * 4), dw1(K * 4), dw2(K * 4), dw3(K * 4), dbias(K * 4), dscale(4),
      d0(rows * K * 4), d1(rows * K * 4), d2(rows * K * 4),
      dq(rows * K / 32 * 36), dexpected(rows * K / 32 * 36);
  if (!upload(da, a) || !upload(db, b) || !upload(dr, r) ||
      !upload(dw0, w0) || !upload(dw1, w1) || !upload(dw2, w2) ||
      !upload(dw3, w3) || !upload(dbias, bias) || !upload(dscale, scale))
    return false;
  const float *rowPointers[] = {static_cast<const float *>(da.get()),
                                static_cast<const float *>(db.get()),
                                static_cast<const float *>(dr.get())};
  const float *vectors[] = {
      static_cast<const float *>(dw0.get()), static_cast<const float *>(dw1.get()),
      static_cast<const float *>(dw2.get()), static_cast<const float *>(dw3.get()),
      static_cast<const float *>(dbias.get()),
      static_cast<const float *>(dscale.get())};
  void *outputs[] = {d0.get(), d1.get(), d2.get(), dq.get()};
  if (hip_row_program(stream, rowPointers, 3, vectors, 6, outputs, 4,
                      code.data(), static_cast<int>(code.size() / 4), 4, rows,
                      K) != 0 ||
      hip_quantize_q8_1(stream, static_cast<const float *>(d2.get()),
                        dexpected.get(), rows, K, 1) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "sync"))
    return false;
  double worst = 0.0;
  for (auto [device, host] : {std::pair{&d0, &out0}, {&d1, &out1}, {&d2, &out2}}) {
    const auto got = download<float>(*device, rows * K);
    for (size_t i = 0; i < got.size(); ++i)
      worst = std::max(worst, std::fabs(double(got[i]) - (*host)[i]) /
                                  std::max(1.0, std::fabs(double((*host)[i]))));
  }
  const bool q8Same = download<uint8_t>(dq, rows * K / 32 * 36) ==
                      download<uint8_t>(dexpected, rows * K / 32 * 36);
  const bool passed = worst < 1e-5 && q8Same;
  std::printf("  %s rows=%lld K=%lld: worst %.2e, Q8_1 %s\n",
              passed ? "ok  " : "FAIL", static_cast<long long>(rows),
              static_cast<long long>(K), worst, q8Same ? "same" : "DIFFERS");
  return passed;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kTestName);
  if (device == -1) {
    std::printf("%s: no gfx1151 device, skipped\n", kTestName);
    return 77;
  }
  if (device < 0 || !checkHip(hipSetDevice(device), "hipSetDevice"))
    return 1;
  hipStream_t stream = nullptr;
  if (!checkHip(hipStreamCreate(&stream), "stream"))
    return 1;
  bool passed = true;
  for (int64_t K : {96, 2048, 2816, 4096, 5120})
    for (int64_t rows : {1, 3})
      passed &= run(stream, rows, K);
  // A program the device rejects: past the instruction limit.
  std::vector<int32_t> tooLong(4 * (HIP_ROW_PROGRAM_MAX_INSTRUCTIONS + 1), 0);
  const float *none[1] = {nullptr};
  void *output[1] = {nullptr};
  passed &= hip_row_program(stream, none, 1, none, 0, output, 1,
                            tooLong.data(),
                            HIP_ROW_PROGRAM_MAX_INSTRUCTIONS + 1, 4, 1,
                            64) != 0;
  hipStreamDestroy(stream);
  return passed ? 0 : 1;
}
