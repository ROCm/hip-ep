/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "../../common/hip_adaptive_timing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// ---- Cold-cache timing, as in qmoe_ragged_mm/Xfp16_Wu4_Yfp16 ----
// The timed launches rotate over copies of the expert weights, scales, zero
// points and bias, so that each launch reads them from DRAM as a model's
// layers do. HIPDNN_KERNEL_UT_WARM=1 times one copy back to back instead.
namespace hipdnn_ep_test {
// Several times the largest last-level cache among the targets (96 MB on
// gfx1100).
constexpr size_t kColdRotationBytes = size_t(256) << 20;
// Untimed reads before the timed launches, so that the copies' initial fill
// has left the caches.
constexpr size_t kColdSettleBytes = size_t(128) << 20;
// Bounds the copies of operands of a few KB, whose launches are bound by
// latency rather than DRAM bandwidth.
constexpr int kColdMaxCopies = 4096;

inline bool warmTiming() {
  const char* v = std::getenv("HIPDNN_KERNEL_UT_WARM");
  return v && v[0] == '1';
}

// Copies of the buffers one launch reads. Copy 0 is the buffers themselves;
// the others share one allocation.
class ColdCopies {
 public:
  struct Part {
    const void* src;
    size_t bytes;
  };

  explicit ColdCopies(std::initializer_list<Part> parts) : parts_(parts) {
    size_t stride = 0;
    for (const Part& p : parts_) {
      offsets_.push_back(stride);
      stride += (p.bytes + 255) & ~size_t(255);
      bytes_ += p.bytes;
    }
    if (warmTiming() || bytes_ == 0) return;
    count_ = 1 + static_cast<int>(std::min<size_t>(
                     kColdMaxCopies - 1,
                     (kColdRotationBytes + bytes_ - 1) / bytes_));
    stride_ = stride;
    if (hipMalloc(&slab_, stride_ * (count_ - 1)) != hipSuccess) {
      std::fprintf(stderr, "cold-cache copies do not fit; timing on warm caches\n");
      slab_ = nullptr;
      count_ = 1;
      return;
    }
    // Copy 1 from the buffers, then double the run of filled copies.
    for (size_t i = 0; i < parts_.size(); ++i)
      if (parts_[i].bytes)
        (void)hipMemcpy(part(1, i), parts_[i].src, parts_[i].bytes,
                        hipMemcpyDeviceToDevice);
    for (int filled = 1; filled < count_ - 1;) {
      const int more = std::min(filled, count_ - 1 - filled);
      (void)hipMemcpy(static_cast<char*>(slab_) + stride_ * filled, slab_,
                      stride_ * more, hipMemcpyDeviceToDevice);
      filled += more;
    }
  }
  ~ColdCopies() {
    if (slab_) (void)hipFree(slab_);
  }
  ColdCopies(const ColdCopies&) = delete;
  ColdCopies& operator=(const ColdCopies&) = delete;

  int count() const { return count_; }
  size_t bytes() const { return bytes_; }
  // Part `i` of copy `c`.
  void* part(int c, size_t i) const {
    if (c == 0 || parts_[i].bytes == 0) return const_cast<void*>(parts_[i].src);
    return static_cast<char*>(slab_) + stride_ * (c - 1) + offsets_[i];
  }

 private:
  std::vector<Part> parts_;
  std::vector<size_t> offsets_;
  size_t bytes_ = 0;
  size_t stride_ = 0;
  int count_ = 1;
  void* slab_ = nullptr;
};

// Holds the stream until the host sets *release, so that every timed launch is
// queued before the first one runs and the reading is the GPU's time rather
// than the host's submission rate. Gives up after about 0.25 s in case the
// queue cannot take all the launches.
__global__ void holdStreamKernel(const volatile int* release) {
  for (int spin = 0; spin < (1 << 16) && *release == 0; ++spin)
    __builtin_amdgcn_s_sleep(127);
}

// Host-mapped release flag for holdStreamKernel, or null if it is unavailable.
// Coherent, so the spinning kernel sees the host's write without a flush.
inline int* holdReleaseFlag() {
  static int* flag = [] {
    void* p = nullptr;
    return hipHostMalloc(&p, sizeof(int),
                         hipHostMallocMapped | hipHostMallocCoherent) ==
                   hipSuccess
               ? static_cast<int*>(p)
               : nullptr;
  }();
  return flag;
}

// The shared UT policy selects the actual call count from a device pilot.
// launch(c) invokes the complete op with operand copy c.
template <class Launch, class Prepare>
double rotatedMeanMs(hipStream_t stream, const ColdCopies& copies,
                     Launch&& launch, Prepare&& prepare) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "qmoe_ragged_mm_xfp16_wu2_yfp16",
      "hip_qmoe_ragged_matmul_nbits", prepare);
}
}  // namespace hipdnn_ep_test

namespace {

constexpr int kExperts = 2;
constexpr int kN = 64;
constexpr int kBlockSize = 64;
constexpr int kBits = 2;
constexpr int kTaskGemv = 0;
constexpr int kTaskWmma16 = 1;
constexpr int kTaskWmma64 = 2;

// out/results.csv row (op,leaf,arch,mode,shape,config,time_ms,relL2,verdict),
// opt-in via HIPDNN_RESULTS_CSV; every row also emits its UT_TIMING_BINDING.
void writeResult(const std::string &shape, const std::string &config,
                 double timeMs, double relL2, bool pass) {
  const char *verdict = pass ? "PASS" : "FAIL";
  hipdnn_ep_test::timing::emitCsvBinding(shape, config, verdict, relL2, timeMs);
  const char *path = std::getenv("HIPDNN_RESULTS_CSV");
  if (!path || !path[0])
    return;
  auto envOr = [](const char *name, const char *fallback) {
    const char *value = std::getenv(name);
    return value && value[0] ? value : fallback;
  };
  bool needHeader = true;
  if (FILE *probe = std::fopen(path, "rb")) {
    std::fseek(probe, 0, SEEK_END);
    needHeader = std::ftell(probe) == 0;
    std::fclose(probe);
  }
  FILE *f = std::fopen(path, "a");
  if (!f)
    return;
  if (needHeader)
    std::fprintf(f, "op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n");
  std::fprintf(f, "%s,%s,%s,%s,%s,%s,%.6f,%.6e,%s\n",
               envOr("HIPDNN_RESULTS_OP", "qmoe_ragged_mm"),
               envOr("HIPDNN_RESULTS_LEAF", "unknown"),
               envOr("HIPDNN_RESULTS_ARCH", "unknown"),
               envOr("HIPDNN_RESULTS_MODE", "unknown"), shape.c_str(),
               config.c_str(), timeMs, relL2, verdict);
  std::fclose(f);
}

template <typename T> bool upload(T **device, const std::vector<T> &host) {
  if (hipMalloc(device, host.size() * sizeof(T)) != hipSuccess)
    return false;
  return hipMemcpy(*device, host.data(), host.size() * sizeof(T),
                   hipMemcpyHostToDevice) == hipSuccess;
}

uint8_t packedValue(const std::vector<uint8_t> &weights, int kK, int expert,
                    int n, int k) {
  const int rowBytes = (kK + 3) / 4;
  const size_t row = static_cast<size_t>(expert * kN + n) * rowBytes;
  const uint8_t byte = weights[row + k / 4];
  return (byte >> ((k & 3) * 2)) & 3u;
}

// The task the ragged kernel should run for a 2-bit group of `rows` rows.
int expectedTask(int rows, int kK) {
  if (rows <= (kK >= 2048 ? 3 : 2))
    return kTaskGemv;
  return rows <= 31 ? kTaskWmma16 : kTaskWmma64;
}

// kRows covers each task of the ragged kernel for 2-bit groups: up to 2 rows
// (3 at K >= 2048) run the GEMV, up to 31 the 16-row WMMA tile (20 rows take
// two of them), more the 64-row tile. A kK that is not a multiple of 32
// exercises the K tail. The task that ran is read back through the production
// selector and checked against these boundaries.
bool runCase(int kRows, int kK, bool gather, bool withZeroPoints,
             hipStream_t stream) {
  static const char *const kTaskNames[] = {"gemv", "wmma16", "wmma64"};
  const std::string shape = "R" + std::to_string(kRows) + "_E" +
                            std::to_string(kExperts) + "_N" +
                            std::to_string(kN) + "_K" + std::to_string(kK) +
                            "_bs" + std::to_string(kBlockSize) +
                            (gather ? "_gather" : "_contig") +
                            (withZeroPoints ? "_bias_zp" : "_bias");
  hipdnn_ep_test::timing::CaseScope timingCase(
      "qmoe_ragged_mm/Xfp16_Wu2_Yfp16", shape, "hip_qmoe_ragged_matmul_nbits");

  int32_t policyId = -1, task = -1, cuCount = 0, residentBlocks = 0,
          gridBlocks = 0;
  int64_t upperTasks = 0;
  const bool selectorOk =
      hip_qmoe_ragged_matmul_nbits_get_task_kind(gather ? 1 : 0, kBits, kK,
                                                 kRows, &policyId, &task) ==
          static_cast<int>(hipSuccess) &&
      hip_qmoe_ragged_matmul_nbits_get_launch_config(
          kRows, kN, kBits, &cuCount, &residentBlocks, &gridBlocks,
          &upperTasks) == static_cast<int>(hipSuccess);
  const bool taskOk = selectorOk && task == expectedTask(kRows, kK);
  const std::string config =
      std::string("fixed:grid=") + std::to_string(gridBlocks) + " tasks=" +
      (task >= kTaskGemv && task <= kTaskWmma64 ? kTaskNames[task] : "unknown");

  const int kBlocks = (kK + kBlockSize - 1) / kBlockSize;
  const int rowBytes = (kK + 3) / 4;
  std::vector<__half> input(kRows * kK);
  std::vector<uint8_t> weights(kExperts * kN * rowBytes);
  std::vector<__half> scales(kExperts * kN * kBlocks);
  std::vector<uint8_t> zeroPoints(kExperts * kN * kBlocks);
  std::vector<__half> bias(kExperts * kN);
  std::vector<int32_t> rowIds(kRows);
  for (int r = 0; r < kRows; ++r)
    rowIds[r] = (r * 7 + 2) % kRows;
  const std::vector<int32_t> groups = {1, 0, kRows, 0};
  const std::vector<int32_t> groupCount = {1};

  for (size_t i = 0; i < input.size(); ++i)
    input[i] =
        __float2half(static_cast<float>(static_cast<int>(i % 11) - 5) / 8.0f);
  for (size_t i = 0; i < weights.size(); ++i)
    weights[i] = static_cast<uint8_t>((i * 37 + 13) & 0xff);
  for (size_t i = 0; i < scales.size(); ++i)
    scales[i] = __float2half(0.02f + 0.001f * static_cast<float>(i % 7));
  for (size_t i = 0; i < zeroPoints.size(); ++i)
    zeroPoints[i] = static_cast<uint8_t>(i & 3);
  // The kernel takes 2-bit zero points in the ONNX packing: four per byte,
  // low bits first, each (expert, n) row padded to a whole byte.
  const int zpRowBytes = (kBlocks * kBits + 7) / 8;
  std::vector<uint8_t> packedZeroPoints(kExperts * kN * zpRowBytes, 0);
  for (int row = 0; row < kExperts * kN; ++row)
    for (int g = 0; g < kBlocks; ++g)
      packedZeroPoints[row * zpRowBytes + g / 4] |= static_cast<uint8_t>(
          zeroPoints[row * kBlocks + g] << ((g % 4) * kBits));
  for (size_t i = 0; i < bias.size(); ++i)
    bias[i] =
        __float2half(static_cast<float>(static_cast<int>(i % 5) - 2) / 32.0f);

  std::vector<__half> expected(kRows * kN);
  for (int r = 0; r < kRows; ++r) {
    const int inputRow = gather ? rowIds[r] : r;
    for (int n = 0; n < kN; ++n) {
      float sum = __half2float(bias[kN + n]);
      for (int k = 0; k < kK; ++k) {
        const int group = k / kBlockSize;
        const float q = packedValue(weights, kK, 1, n, k);
        const size_t param = static_cast<size_t>(kN + n) * kBlocks + group;
        const float zp =
            withZeroPoints ? static_cast<float>(zeroPoints[param]) : 2.0f;
        sum += __half2float(input[inputRow * kK + k]) * (q - zp) *
               __half2float(scales[param]);
      }
      expected[r * kN + n] = __float2half(sum);
    }
  }

  __half *dInput = nullptr, *dScales = nullptr, *dBias = nullptr,
         *dOutput = nullptr;
  uint8_t *dWeights = nullptr, *dZeroPoints = nullptr;
  int32_t *dRowIds = nullptr, *dGroups = nullptr, *dGroupCount = nullptr;
  uint32_t *dQueue = nullptr;
  bool ok = upload(&dInput, input) && upload(&dWeights, weights) &&
            upload(&dScales, scales) &&
            upload(&dZeroPoints, packedZeroPoints) &&
            upload(&dBias, bias) && upload(&dRowIds, rowIds) &&
            upload(&dGroups, groups) && upload(&dGroupCount, groupCount) &&
            hipMalloc(&dQueue, sizeof(uint32_t)) == hipSuccess &&
            hipMalloc(&dOutput, expected.size() * sizeof(__half)) == hipSuccess;
  if (ok)
    ok = hipMemset(dQueue, 0, sizeof(uint32_t)) == hipSuccess;
  if (ok) {
    const int status = hip_qmoe_ragged_matmul_nbits(
        stream, dInput, gather ? dRowIds : nullptr, dGroups, dGroupCount,
        dQueue, dWeights, dScales, withZeroPoints ? dZeroPoints : nullptr,
        dBias, dOutput, kRows, kExperts, kN, kK, kBits, kBlockSize,
        sizeof(__half));
    ok = status == static_cast<int>(hipSuccess) &&
         hipStreamSynchronize(stream) == hipSuccess;
  }

  std::vector<__half> actual(expected.size());
  if (ok)
    ok = hipMemcpy(actual.data(), dOutput, actual.size() * sizeof(__half),
                   hipMemcpyDeviceToHost) == hipSuccess;
  float maxError = 0.0f;
  double relL2 = std::numeric_limits<double>::infinity();
  if (ok) {
    double errorSq = 0.0, referenceSq = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
      const float got = __half2float(actual[i]);
      const float want = __half2float(expected[i]);
      maxError = std::max(maxError, std::abs(got - want));
      errorSq += static_cast<double>(got - want) * (got - want);
      referenceSq += static_cast<double>(want) * want;
    }
    relL2 = std::sqrt(errorSq / std::max(referenceSq, 1.0e-20));
    ok = std::isfinite(maxError) && maxError <= 0.03f;
  }
  const bool pass = ok && taskOk;

  // Each launch takes its own zeroed queue head, so nothing is reset inside
  // the timed loop.
  double timeMs = 0.0;
  if (pass) {
    const hipdnn_ep_test::ColdCopies expertWeights(
        {{dWeights, weights.size()},
         {dScales, scales.size() * sizeof(__half)},
         {dZeroPoints, withZeroPoints ? packedZeroPoints.size() : 0},
         {dBias, bias.size() * sizeof(__half)}});
    const uint32_t launches =
        hipdnn_ep_test::timing::Policy{}.max_calls_per_batch;
    uint32_t *dQueueHeads = nullptr;
    if (hipMalloc(&dQueueHeads, launches * sizeof(uint32_t)) == hipSuccess &&
        hipMemset(dQueueHeads, 0, launches * sizeof(uint32_t)) == hipSuccess) {
      uint32_t nextHead = 0;
      timeMs = hipdnn_ep_test::rotatedMeanMs(
          stream, expertWeights,
          [&](int c) {
            return hip_qmoe_ragged_matmul_nbits(
                stream, dInput, gather ? dRowIds : nullptr, dGroups,
                dGroupCount, dQueueHeads + nextHead++, expertWeights.part(c, 0),
                expertWeights.part(c, 1),
                withZeroPoints ? expertWeights.part(c, 2) : nullptr,
                expertWeights.part(c, 3), dOutput, kRows, kExperts, kN, kK,
                kBits, kBlockSize, sizeof(__half));
          },
          [&](uint32_t count) {
            nextHead = 0;
            (void)hipMemsetAsync(dQueueHeads, 0, count * sizeof(uint32_t),
                                 stream);
          });
    }
    hipFree(dQueueHeads);
  }
  writeResult(shape, config, timeMs, ok ? relL2 : 0.0, pass);

  hipFree(dInput);
  hipFree(dWeights);
  hipFree(dScales);
  hipFree(dZeroPoints);
  hipFree(dBias);
  hipFree(dRowIds);
  hipFree(dGroups);
  hipFree(dGroupCount);
  hipFree(dQueue);
  hipFree(dOutput);

  std::cout << (pass ? "PASS" : "FAIL") << " rows=" << kRows << " K=" << kK
            << " gather=" << gather << " zero_points=" << withZeroPoints
            << " task=" << config.substr(config.find("tasks=") + 6)
            << " max_error=" << maxError << " time_ms=" << timeMs << '\n';
  return pass;
}

int runMain() {
  hipdnn_ep_test::timing::printTimingMode();
  hipStream_t stream = nullptr;
  if (hipStreamCreate(&stream) != hipSuccess) {
    std::cerr << "FAIL hipStreamCreate\n";
    return 1;
  }
  bool ok = true;
  for (int rows : {2, 3, 4, 20, 64})
    for (int k : {96, 80, 2048})
      for (bool gather : {false, true})
        for (bool zeroPoints : {false, true})
          ok = runCase(rows, k, gather, zeroPoints, stream) && ok;
  hipStreamDestroy(stream);
  return ok ? 0 : 1;
}

} // namespace

int main() {
  try {
    return runMain();
  } catch (const std::exception& error) {
    std::cerr << "qmoe_ragged_mm: " << error.what() << '\n';
    return 1;
  }
}
