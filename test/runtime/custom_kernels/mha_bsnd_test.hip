/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HipTestSupport.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using hipdnn_ep::test::DeviceBuffer;
constexpr char kName[] = "mha_bsnd_test";

bool check(hipError_t status, const char *op) {
  return hipdnn_ep::test::checkHip(status, op, kName);
}

// The EP owns its output allocation. Exercise the launchers directly so a
// stray last vector store cannot hide beyond the logical end of the tensor.
bool checkStores(int sq, int skv, int d, bool perHead) {
  constexpr int batch = 2, heads = 3;
  constexpr int guard = 32; // halves, preserving 16-byte alignment
  const int hidden = heads * d;
  const int count = batch * sq * hidden;
  const size_t bytes = (count + 2 * guard) * sizeof(uint16_t);
  // All scores are zero and every key of a head has the same V. With a
  // power-of-two key count its mean is exact. Distinct batches, heads and
  // channels expose layout errors without a quadratic host reference.
  std::vector<uint16_t> values(batch * skv * hidden);
  for (int b = 0; b < batch; ++b)
    for (int h = 0; h < heads; ++h)
      for (int j = 0; j < skv; ++j) {
        const int row = b * skv * heads +
                        (perHead ? h * skv + j : j * heads + h);
        for (int x = 0; x < d; ++x)
          values[row * d + x] =
              static_cast<uint16_t>(0x3000 + b * hidden + h * d + x);
      }
  const size_t kvBytes = values.size() * sizeof(uint16_t);
  DeviceBuffer q(count * sizeof(uint16_t)), k(kvBytes), v(kvBytes), out(bytes);
  if (!check(hipMemset(q.get(), 0, count * sizeof(uint16_t)), "zero Q") ||
      !check(hipMemset(k.get(), 0, kvBytes), "zero K") ||
      !check(hipMemcpy(v.get(), values.data(), kvBytes, hipMemcpyHostToDevice),
             "upload V"))
    return false;

  const auto launch = perHead ? hip_mha_flash_prefill_bsnd_kv
                              : hip_mha_flash_prefill_bsnd;
  std::vector<uint16_t> result(count + 2 * guard);
  for (int shift : {0, 1}) {
    if (!check(hipMemset(out.get(), 0xff, bytes), "poison output"))
      return false;
    auto *output = static_cast<uint16_t *>(out.get()) + guard + shift;
    const int rc = launch(nullptr, q.get(), k.get(), v.get(), output, batch,
                          heads, sq, skv, d, 1.0f);
    // A two-byte displacement must decline without touching any output.
    if (rc != (shift ? 1 : 0) ||
        !check(hipMemcpy(result.data(), out.get(), bytes, hipMemcpyDeviceToHost),
               "read guarded output")) {
      std::fprintf(stderr, "Q=%d K=%d d=%d perHead=%d shift=%d rc=%d\n", sq,
                   skv, d, perHead, shift, rc);
      return false;
    }
    for (int i = -guard; i < count + guard; ++i) {
      uint16_t expected = 0xffff;
      if (!shift && i >= 0 && i < count)
        expected = static_cast<uint16_t>(0x3000 + (i / (sq * hidden)) * hidden +
                                         i % hidden);
      if (result[i + guard] != expected) {
        std::fprintf(stderr,
                     "Q=%d K=%d d=%d perHead=%d shift=%d mismatch at half %d\n",
                     sq, skv, d, perHead, shift, i);
        return false;
      }
    }
  }
  return true;
}

} // namespace

int main() {
  const int device = hipdnn_ep::test::findGfx1151Device(kName);
  if (device == -1)
    return 77;
  if (device < 0 || !check(hipSetDevice(device), "hipSetDevice"))
    return 1;
  for (bool perHead : {false, true}) {
    for (int d = 8; d <= 160; d += 8)
      if (!checkStores(129, 1, d, perHead))
        return 1;
    if (!checkStores(4097, 4096, 40, perHead) ||
        !checkStores(512, 512, 128, perHead))
      return 1;
    // Four tiles use each V buffer twice. Only two query waves are live.
    if (!checkStores(17, 128, 72, perHead) ||
        !checkStores(17, 256, 64, perHead))
      return 1;
  }
  return 0;
}
