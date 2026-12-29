/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_row_program against the host: a sandwich norm's chain - two rows'
// norms by their weights, their sum, its norm, the residual added, a layer
// scale, a product of rows, a sum with a vector, and the next norm - its F32
// outputs within float rounding of the host's, and its Q8_1 output byte for
// byte hip_quantize_q8_1's of the value it quantizes (also stored F32), for
// one row and a few, across row widths a thread holds 1 to 6 values of. And an
// encoder block's chain around its half-precision products: an F16 product
// row with a bias and an F32 residual added, stored F32, then its layer norm
// (centered, normalized, weighted, biased) stored F16; and an F16 product row
// with a bias and its GELU (erf's and the tanh form), stored F16, at a row
// width no 32 divides. And a clamp (a minimum and a maximum by one value
// each) stored F16, a NaN kept as hip.min and hip.max keep it, and a clamp
// whose bounds exclude 0 normalized after it: the values past K stay 0.

#include "HipTestSupport.h"
#include "hip/kquant_abi.h"
#include "hip/row_program_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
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
  const void *rowPointers[] = {da.get(), db.get(), dr.get()};
  const float *vectors[] = {
      static_cast<const float *>(dw0.get()), static_cast<const float *>(dw1.get()),
      static_cast<const float *>(dw2.get()), static_cast<const float *>(dw3.get()),
      static_cast<const float *>(dbias.get()),
      static_cast<const float *>(dscale.get())};
  void *outputs[] = {d0.get(), d1.get(), d2.get(), dq.get()};
  if (hip_row_program(stream, rowPointers, 3, 0, vectors, 6, outputs, 4,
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

std::vector<uint16_t> toHalf(const std::vector<float> &values) {
  std::vector<uint16_t> bits(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    const __half_raw raw = static_cast<__half_raw>(__float2half(values[i]));
    bits[i] = raw.x;
  }
  return bits;
}

float fromHalf(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half2float(__half(raw));
}

/// The encoder chains above against the host; `gelu` the second's form (0
/// erf, 1 tanh).
bool runEncoder(hipStream_t stream, int64_t rows, int64_t K, int gelu) {
  const float epsilon = 1e-6f;
  auto make = [](size_t n, float phase, float amplitude) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i)
      v[i] = amplitude * std::sin(static_cast<float>(i) * 0.029f + phase);
    return v;
  };
  // The F16 product's values, as F16 holds them.
  auto product = make(rows * K, 0.4f, 3.0f);
  const auto productBits = toHalf(product);
  for (size_t i = 0; i < product.size(); ++i)
    product[i] = fromHalf(productBits[i]);
  const auto residual = make(rows * K, 1.1f, 2.0f), bias = make(K, 0.7f, 0.5f),
             gamma = make(K, 2.3f, 1.0f), beta = make(K, 0.2f, 0.3f);
  const int32_t e = bits(epsilon);
  // Rows: product (F16), residual; vectors: bias, gamma, beta. Outputs: the
  // residual sum (F32), its layer norm (F16), the bias's GELU (F16).
  const std::vector<int32_t> code = {
      HIP_ROW_LOAD, 0, 0, 0,        HIP_ROW_ADD_VECTOR, 0, 0, 0,
      HIP_ROW_LOAD, 1, 1, 0,        HIP_ROW_ADD, 1, 0, 1,
      HIP_ROW_STORE, 0, 1, 0,       HIP_ROW_CENTER, 2, 1, 0,
      HIP_ROW_RMS, 0, 2, e,         HIP_ROW_SCALE, 2, 2, 0,
      HIP_ROW_MUL_VECTOR, 2, 2, 1,  HIP_ROW_ADD_VECTOR, 2, 2, 2,
      HIP_ROW_STORE_F16, 1, 2, 0,   HIP_ROW_GELU, 3, 0, gelu,
      HIP_ROW_STORE_F16, 2, 3, 0};
  std::vector<float> sum(rows * K), normed(rows * K), activated(rows * K);
  for (int64_t t = 0; t < rows; ++t) {
    double mean = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t i = t * K + k;
      sum[i] = product[i] + bias[k] + residual[i];
      mean += sum[i];
      const double v = product[i] + bias[k];
      activated[i] = static_cast<float>(
          gelu ? 0.5 * v * (1.0 + std::tanh(0.7978845608028654 *
                                            (v + 0.044715 * v * v * v)))
               : 0.5 * v * (1.0 + std::erf(v * 0.7071067811865476)));
    }
    mean /= K;
    double variance = 0.0;
    for (int64_t k = 0; k < K; ++k)
      variance += (sum[t * K + k] - mean) * (sum[t * K + k] - mean);
    const double inverse = 1.0 / std::sqrt(variance / K + epsilon);
    for (int64_t k = 0; k < K; ++k)
      normed[t * K + k] = static_cast<float>(
          (sum[t * K + k] - mean) * inverse * gamma[k] + beta[k]);
  }
  DeviceBuffer dp(rows * K * 2), dr(rows * K * 4), db(K * 4), dg(K * 4),
      dbeta(K * 4), dsum(rows * K * 4), dnorm(rows * K * 2),
      dgelu(rows * K * 2);
  if (!upload(dp, productBits) || !upload(dr, residual) || !upload(db, bias) ||
      !upload(dg, gamma) || !upload(dbeta, beta))
    return false;
  const void *rowPointers[] = {dp.get(), dr.get()};
  const float *vectors[] = {static_cast<const float *>(db.get()),
                            static_cast<const float *>(dg.get()),
                            static_cast<const float *>(dbeta.get())};
  void *outputs[] = {dsum.get(), dnorm.get(), dgelu.get()};
  if (hip_row_program(stream, rowPointers, 2, /*half_rows=*/1, vectors, 3,
                      outputs, 3, code.data(),
                      static_cast<int>(code.size() / 4), 4, rows, K) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "sync"))
    return false;
  // F32 sums to float rounding; the F16 values to F16's (2^-11 relative).
  double worstSum = 0.0, worstHalf = 0.0;
  const auto gotSum = download<float>(dsum, rows * K);
  const auto gotNorm = download<uint16_t>(dnorm, rows * K);
  const auto gotGelu = download<uint16_t>(dgelu, rows * K);
  for (int64_t i = 0; i < rows * K; ++i) {
    worstSum = std::max(worstSum, std::fabs(double(gotSum[i]) - sum[i]) /
                                      std::max(1.0, std::fabs(double(sum[i]))));
    worstHalf = std::max(
        {worstHalf,
         std::fabs(double(fromHalf(gotNorm[i])) - normed[i]) /
             std::max(1.0, std::fabs(double(normed[i]))),
         std::fabs(double(fromHalf(gotGelu[i])) - activated[i]) /
             std::max(1.0, std::fabs(double(activated[i])))});
  }
  const bool passed = worstSum < 1e-5 && worstHalf < 1e-3;
  std::printf("  %s encoder rows=%lld K=%lld gelu=%s: F32 %.2e, F16 %.2e\n",
              passed ? "ok  " : "FAIL", static_cast<long long>(rows),
              static_cast<long long>(K), gelu ? "tanh" : "erf", worstSum,
              worstHalf);
  return passed;
}

float clampOf(float v, float lower, float upper) {
  if (v != v)
    return v;
  v = v < upper ? v : upper;
  return v > lower ? v : lower;
}

bool runClamp(hipStream_t stream, int64_t rows, int64_t K) {
  const float epsilon = 1e-6f;
  std::vector<float> x(rows * K);
  for (int64_t i = 0; i < rows * K; ++i)
    x[i] = 2.0f * std::sin(static_cast<float>(i) * 0.031f);
  std::vector<float> withNan = x;
  withNan[K / 2] = std::nanf("");
  const std::vector<float> upper = {1.25f}, lower = {-1.5f}, high = {0.75f},
                           low = {0.25f};
  // Program 1 - rows: withNan; vectors: upper, lower; output F16.
  // Program 2 - rows: x; vectors: high, low (one each); outputs: the clamp's
  // RMS norm (F32).
  const std::vector<int32_t> code1 = {
      HIP_ROW_LOAD, 0, 0, 0, HIP_ROW_MIN_SCALAR, 1, 0, 0,
      HIP_ROW_MAX_SCALAR, 1, 1, 1, HIP_ROW_STORE_F16, 0, 1, 0};
  const std::vector<int32_t> code2 = {
      HIP_ROW_LOAD, 0, 0, 0,        HIP_ROW_MIN_SCALAR, 1, 0, 0,
      HIP_ROW_MAX_SCALAR, 1, 1, 1,  HIP_ROW_RMS, 0, 1, bits(epsilon),
      HIP_ROW_SCALE, 2, 1, 0,       HIP_ROW_STORE, 0, 2, 0};
  std::vector<float> clamped(rows * K), normed(rows * K);
  for (int64_t t = 0; t < rows; ++t) {
    double squares = 0.0;
    for (int64_t k = 0; k < K; ++k) {
      const int64_t i = t * K + k;
      clamped[i] = clampOf(withNan[i], lower[0], upper[0]);
      const float c = clampOf(x[i], low[0], high[0]);
      normed[i] = c;
      squares += double(c) * c;
    }
    const double inverse = 1.0 / std::sqrt(squares / K + epsilon);
    for (int64_t k = 0; k < K; ++k)
      normed[t * K + k] = static_cast<float>(normed[t * K + k] * inverse);
  }
  DeviceBuffer dn(rows * K * 4), dx(rows * K * 4), du(4), dl(4), dh(4),
      dlow(4), dclamp(rows * K * 2), dnorm(rows * K * 4);
  if (!upload(dn, withNan) || !upload(dx, x) || !upload(du, upper) ||
      !upload(dl, lower) || !upload(dh, high) || !upload(dlow, low))
    return false;
  const void *rows1[] = {dn.get()}, *rows2[] = {dx.get()};
  const float *vectors1[] = {static_cast<const float *>(du.get()),
                             static_cast<const float *>(dl.get())};
  const float *vectors2[] = {static_cast<const float *>(dh.get()),
                             static_cast<const float *>(dlow.get())};
  void *outputs1[] = {dclamp.get()}, *outputs2[] = {dnorm.get()};
  if (hip_row_program(stream, rows1, 1, 0, vectors1, 2, outputs1, 1,
                      code1.data(), static_cast<int>(code1.size() / 4), 2,
                      rows, K) != 0 ||
      hip_row_program(stream, rows2, 1, 0, vectors2, 2, outputs2, 1,
                      code2.data(), static_cast<int>(code2.size() / 4), 3,
                      rows, K) != 0 ||
      !checkHip(hipStreamSynchronize(stream), "sync"))
    return false;
  const auto gotClamp = download<uint16_t>(dclamp, rows * K);
  const auto gotNorm = download<float>(dnorm, rows * K);
  double worstHalf = 0.0, worstNorm = 0.0;
  bool nanKept = true;
  for (int64_t i = 0; i < rows * K; ++i) {
    const float got = fromHalf(gotClamp[i]);
    if (clamped[i] != clamped[i]) {
      nanKept &= got != got;
      continue;
    }
    worstHalf = std::max(worstHalf, std::fabs(double(got) - clamped[i]));
    worstNorm = std::max(worstNorm, std::fabs(double(gotNorm[i]) - normed[i]));
  }
  const bool passed = nanKept && worstHalf < 1e-3 && worstNorm < 1e-5;
  std::printf("  %s clamp rows=%lld K=%lld: F16 %.2e, norm %.2e, NaN %s\n",
              passed ? "ok  " : "FAIL", static_cast<long long>(rows),
              static_cast<long long>(K), worstHalf, worstNorm,
              nanKept ? "kept" : "lost");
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
  for (int64_t K : {1152, 4304})
    for (int gelu : {0, 1})
      passed &= runEncoder(stream, 5, K, gelu);
  for (int64_t K : {768, 4304})
    passed &= runClamp(stream, 3, K);
  // A program the device rejects: past the instruction limit.
  std::vector<int32_t> tooLong(4 * (HIP_ROW_PROGRAM_MAX_INSTRUCTIONS + 1), 0);
  const float *none[1] = {nullptr};
  void *output[1] = {nullptr};
  passed &= hip_row_program(stream, reinterpret_cast<const void *const *>(none), 1, 0, none, 0, output, 1,
                            tooLong.data(),
                            HIP_ROW_PROGRAM_MAX_INSTRUCTIONS + 1, 4, 1,
                            64) != 0;
  hipStreamDestroy(stream);
  return passed ? 0 : 1;
}
