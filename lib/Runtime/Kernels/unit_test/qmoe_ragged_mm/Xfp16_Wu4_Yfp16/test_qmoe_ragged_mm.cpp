/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for the device-driven ragged W4A16 MatMul primitive.
 */

#include "hip_custom_kernels.h"

#ifndef HIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS
// The grouped/tiled cases call the production MatMulNBits TU. Standalone
// builds link no LUT; package builds use the shared kernel DLL's resolver.
#include "../../../hip/autotune/matmul_nbits/matmul_nbits_autotune.h"
namespace hipdnn_ep { namespace matmul_nbits_autotune {
Result resolve(const Request&, WmmaValidator, GemvValidator, void*) { return {}; }
Stats stats() { return {}; }
bool extendedConfigsMeasured() { return false; }
} }
#endif


#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "../../common/hip_adaptive_timing.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

// ---- Cold-cache timing ----
// In a model, a kernel's weights are read once per step and the rest of the
// model streams through the GPU caches before they are read again, so every
// launch reads them from DRAM. Back-to-back launches on one buffer find them in
// L2 / the Infinity Cache instead, and flushing the caches between launches
// does not restore DRAM reads either: a read-only flush leaves the reused lines
// resident, and a write flush leaves dirty lines for the timed launch to write
// back. So the timed launches rotate over copies of the weights, back to back,
// the way consecutive layers read their own: each copy is read again only after
// kColdRotationBytes of other copies. HIPDNN_KERNEL_UT_WARM=1 times one copy
// back to back instead.
namespace hipdnn_ep_test {
// Several times the largest last-level cache among the targets (96 MB on
// gfx1100).
constexpr size_t kColdRotationBytes = size_t(256) << 20;
// Untimed reads before the timed launches, so that the copies' initial fill
// has left the caches.
constexpr size_t kColdSettleBytes = size_t(128) << 20;
// Bounds the copies of operands of a few KB, whose launches are bound by
// latency rather than DRAM bandwidth; that many copies still keep each one out
// of L2 between its reads.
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
double rotatedMeanMs(hipStream_t stream, int /*legacy_iters*/, const ColdCopies& copies,
                     Launch&& launch, Prepare&& prepare) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "qmoe_ragged_mm_xfp16_wu4_yfp16",
      "hip_qmoe_ragged_matmul_nbits", prepare);
}
}  // namespace hipdnn_ep_test

namespace {

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t error_ = (call);                                           \
    if (error_ != hipSuccess) {                                                 \
      std::cerr << "HIP failure " << hipGetErrorString(error_) << " at "       \
                << __FILE__ << ':' << __LINE__ << '\n';                        \
      std::exit(2);                                                             \
    }                                                                          \
  } while (false)

constexpr int kMaxRowsPerGroup = 64;
constexpr int kTaskGemv = 0;
constexpr int kTaskWmma16 = 1;
constexpr int kTaskWmma64 = 2;
constexpr int kGuardElements = 32;
constexpr uint16_t kGuardBits = 0x3555;

struct Shape {
  const char* name;
  int rows;
  int experts;
  int n;
  int k;
  int block_size;
  int min_coverage;
};

// Coverage tiers thin only this continuous-shape list. Every selected shape
// still crosses all routing, input-layout, and bias categories below.
constexpr Shape kShapes[] = {
    {"tiny", 20, 4, 17, 32, 32, 1},
    {"multi_group", 17, 6, 33, 64, 32, 2},
    {"tail_k_and_n", 23, 8, 65, 48, 32, 3},
    {"wider", 19, 5, 64, 96, 32, 3},
};

// Row counts on both sides of each GEMV / WMMA16 / WMMA64 boundary. The row
// count selects the task kind, and no kShapes group is large enough for
// WMMA64, so these run at every tier.
constexpr Shape kAdaptiveShapes[] = {
    {"task_m1", 1, 1, 17, 32, 32, 1},
    {"task_m2", 2, 1, 17, 32, 32, 1},
    {"task_m7", 7, 1, 17, 32, 32, 1},
    {"task_m8", 8, 1, 17, 32, 32, 1},
    {"task_m15", 15, 1, 17, 32, 32, 1},
    {"task_m16", 16, 1, 17, 32, 32, 1},
    {"task_m31", 31, 1, 17, 32, 32, 1},
    {"task_m32", 32, 1, 17, 32, 32, 1},
    {"task_m63", 63, 1, 17, 32, 32, 1},
    {"task_m64", 64, 1, 17, 32, 32, 1},
    {"task_m65", 65, 1, 17, 32, 32, 1},
};

enum class Routing { Balanced, EmptyExperts, Skewed };

struct QueuePolicyExpectation {
  const char* name;
  uint32_t chunk;
  bool grid_stride;
};

struct TaskPolicyExpectation {
  const char* name;
  int id;
  int gemv_max_rows;
  int wmma16_max_rows;
};

TaskPolicyExpectation expected_task_policy(bool fc1) {
  const char* policy = std::getenv(
      fc1 ? "HIPDNN_QMOE_RAGGED_FC1_TASK_POLICY"
          : "HIPDNN_QMOE_RAGGED_FC2_TASK_POLICY");
  if (!policy || std::strcmp(policy, "p0-current") == 0) {
    return {"p0-current", 0, 7, 31};
  }
  if (std::strcmp(policy, "p1-early-wmma16") == 0) {
    return {"p1-early-wmma16", 1, 3, 31};
  }
  if (std::strcmp(policy, "p2-early-wmma64") == 0) {
    return {"p2-early-wmma64", 2, 7, 15};
  }
  if (std::strcmp(policy, "p3-early-both") == 0) {
    return {"p3-early-both", 3, 3, 15};
  }
  return {"p0-current", 0, 7, 31};
}

QueuePolicyExpectation expected_queue_policy() {
  const char* policy = std::getenv("HIPDNN_QMOE_RAGGED_QUEUE_POLICY");
  if (!policy || std::strcmp(policy, "atomic1") == 0) {
    return {"atomic1", 1, false};
  }
  if (std::strcmp(policy, "chunk2") == 0) {
    return {"chunk2", 2, false};
  }
  if (std::strcmp(policy, "chunk4") == 0) {
    return {"chunk4", 4, false};
  }
  if (std::strcmp(policy, "chunk8") == 0) {
    return {"chunk8", 8, false};
  }
  if (std::strcmp(policy, "grid-stride") == 0) {
    return {"grid-stride", 0, true};
  }
  return {"atomic1", 1, false};
}

const char* routing_name(Routing routing) {
  switch (routing) {
  case Routing::Balanced:
    return "balanced";
  case Routing::EmptyExperts:
    return "empty";
  case Routing::Skewed:
    return "skewed";
  }
  return "unknown";
}

float half_to_float(__half value) {
  uint16_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = static_cast<uint32_t>(bits >> 15) << 31;
  uint32_t exponent = (bits >> 10) & 0x1fu;
  uint32_t mantissa = bits & 0x3ffu;
  uint32_t result_bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      result_bits = sign;
    } else {
      int shift = 0;
      while ((mantissa & 0x400u) == 0) {
        mantissa <<= 1;
        ++shift;
      }
      mantissa &= 0x3ffu;
      result_bits = sign | ((127u - 15u + 1u - shift) << 23) |
                    (mantissa << 13);
    }
  } else if (exponent == 31) {
    result_bits = sign | 0x7f800000u | (mantissa << 13);
  } else {
    result_bits = sign | ((exponent + 127u - 15u) << 23) | (mantissa << 13);
  }
  float result = 0.0f;
  std::memcpy(&result, &result_bits, sizeof(result));
  return result;
}

__half float_to_half(float value) { return __float2half(value); }

template <typename T> class DeviceBuffer {
public:
  explicit DeviceBuffer(size_t count = 0) : count_(count) {
    if (count_ != 0) {
      HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&data_), count_ * sizeof(T)));
    }
  }
  ~DeviceBuffer() {
    if (data_) {
      hipFree(data_);
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() { return data_; }
  const T* get() const { return data_; }
  size_t size() const { return count_; }

private:
  T* data_ = nullptr;
  size_t count_ = 0;
};

template <typename T>
void upload(DeviceBuffer<T>& destination, const std::vector<T>& source) {
  if (destination.size() != source.size()) {
    std::cerr << "internal test error: upload size mismatch\n";
    std::exit(2);
  }
  HIP_CHECK(hipMemcpy(destination.get(), source.data(),
                      source.size() * sizeof(T), hipMemcpyHostToDevice));
}

std::vector<int> make_counts(const Shape& shape, Routing routing) {
  std::vector<int> counts(shape.experts, 0);
  if (routing == Routing::Balanced) {
    for (int row = 0; row < shape.rows; ++row) {
      ++counts[row % shape.experts];
    }
  } else if (routing == Routing::EmptyExperts) {
    const int first = shape.experts > 1 ? 1 : 0;
    const int second = shape.experts > 2 ? shape.experts - 1 : first;
    counts[first] = shape.rows / 2;
    counts[second] += shape.rows - counts[first];
  } else {
    counts[0] = shape.rows - (shape.experts - 1);
    for (int expert = 1; expert < shape.experts; ++expert) {
      counts[expert] = 1;
    }
  }
  return counts;
}

bool build_groups(const Shape& shape, const std::vector<int>& counts,
                  std::vector<int32_t>& groups,
                  std::vector<int>& expert_for_row) {
  groups.clear();
  expert_for_row.assign(shape.rows, -1);
  std::vector<int> visits(shape.rows, 0);
  int row_begin = 0;
  for (int expert = 0; expert < shape.experts; ++expert) {
    const int expert_begin = row_begin;
    const int expert_end = expert_begin + counts[expert];
    for (int row = expert_begin; row < expert_end; ++row) {
      expert_for_row[row] = expert;
    }
    for (int group_begin = expert_begin; group_begin < expert_end;
         group_begin += kMaxRowsPerGroup) {
      const int group_rows =
          std::min(kMaxRowsPerGroup, expert_end - group_begin);
      groups.push_back(expert);
      groups.push_back(group_begin);
      groups.push_back(group_rows);
      groups.push_back(0);
      for (int row = group_begin; row < group_begin + group_rows; ++row) {
        ++visits[row];
      }
    }
    row_begin = expert_end;
  }
  if (row_begin != shape.rows) {
    return false;
  }
  for (int row = 0; row < shape.rows; ++row) {
    if (visits[row] != 1 || expert_for_row[row] < 0) {
      return false;
    }
  }
  for (int expert = 0; expert < shape.experts; ++expert) {
    if (counts[expert] != 0) {
      continue;
    }
    for (size_t group = 0; group < groups.size() / 4; ++group) {
      if (groups[group * 4] == expert) {
        return false;
      }
    }
  }
  return true;
}

uint8_t quant_value(int expert, int n, int k) {
  return static_cast<uint8_t>((expert * 11 + n * 7 + k * 5 + 3) & 0x0f);
}

float input_value(int row, int k) {
  return static_cast<float>(((row * 13 + k * 3 + 5) % 23) - 11) / 16.0f;
}

float scale_value(int expert, int n, int group) {
  return 0.015625f * static_cast<float>(1 + ((expert + n + group) % 4));
}

float bias_value(int expert, int n) {
  return static_cast<float>(((expert * 5 + n * 3) % 11) - 5) / 32.0f;
}

struct Metrics {
  double rel_l2 = std::numeric_limits<double>::infinity();
  double max_abs = std::numeric_limits<double>::infinity();
  bool finite = false;
};

Metrics compare(const std::vector<__half>& actual,
                const std::vector<__half>& expected) {
  double error_sq = 0.0;
  double reference_sq = 0.0;
  double max_abs = 0.0;
  bool finite = true;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double got = half_to_float(actual[i]);
    const double want = half_to_float(expected[i]);
    finite = finite && std::isfinite(got) && std::isfinite(want);
    const double delta = got - want;
    error_sq += delta * delta;
    reference_sq += want * want;
    max_abs = std::max(max_abs, std::abs(delta));
  }
  return {std::sqrt(error_sq / std::max(reference_sq, 1.0e-20)), max_abs,
          finite};
}

// Tiny out/results.csv writer (op,leaf,arch,mode,shape,config,time_ms,relL2,
// verdict), opt-in via HIPDNN_RESULTS_CSV (set by the Makefile).
struct CsvRow {
  std::string shape, config;
  double time_ms = 0.0;
  double rel_l2 = 0.0;
  std::string verdict;
};
class CsvWriter {
 public:
  CsvWriter() {
    const char* path = std::getenv("HIPDNN_RESULTS_CSV");
    if (!path || !path[0]) return;
    path_ = path;
    bool need_header = true;
    if (FILE* probe = std::fopen(path_.c_str(), "rb")) {
      std::fseek(probe, 0, SEEK_END);
      need_header = std::ftell(probe) == 0;
      std::fclose(probe);
    }
    f_ = std::fopen(path_.c_str(), "a");
    if (f_ && need_header) {
      std::fprintf(f_, "op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n");
      std::fflush(f_);
    }
  }
  ~CsvWriter() { if (f_) std::fclose(f_); }
  void write(const CsvRow& r) {
    hipdnn_ep_test::timing::emitCsvBinding(r.shape, r.config, r.verdict, r.rel_l2, r.time_ms);
    if (!f_) return;
    std::fprintf(f_, "%s,%s,%s,%s,%s,%s,%.6f,%.6e,%s\n",
                 env_or("HIPDNN_RESULTS_OP", "qmoe_ragged_mm"),
                 env_or("HIPDNN_RESULTS_LEAF", "unknown"),
                 env_or("HIPDNN_RESULTS_ARCH", "unknown"),
                 env_or("HIPDNN_RESULTS_MODE", "unknown"), r.shape.c_str(),
                 r.config.c_str(), r.time_ms, r.rel_l2, r.verdict.c_str());
    std::fflush(f_);
  }
 private:
  static const char* env_or(const char* name, const char* dflt) {
    const char* v = std::getenv(name);
    return (v && v[0]) ? v : dflt;
  }
  std::string path_;
  FILE* f_ = nullptr;
};

// One case's results.csv row, written when it goes out of scope so that a
// case returning early still reports FAIL. Only the MatMul cases are timed;
// the selector, descriptor and pipeline rows keep time_ms at 0.
struct ResultRow {
  CsvRow row;
  ResultRow(std::string shape, std::string config) {
    row.shape = std::move(shape);
    row.config = std::move(config);
    row.rel_l2 = std::numeric_limits<double>::infinity();
    row.verdict = "FAIL";
  }
  ResultRow(const ResultRow&) = delete;
  ResultRow& operator=(const ResultRow&) = delete;
  ~ResultRow() { CsvWriter().write(row); }
  void finish(double rel_l2, bool pass) {
    row.rel_l2 = rel_l2;
    row.verdict = pass ? "PASS" : "FAIL";
  }
};

const char* task_policy_name(int32_t policy_id) {
  switch (policy_id) {
  case 0:
    return "p0-current";
  case 1:
    return "p1-early-wmma16";
  case 2:
    return "p2-early-wmma64";
  case 3:
    return "p3-early-both";
  }
  return "unknown";
}

// Any K: the 4-bit task selector does not read it.
constexpr int64_t kSelectorK = 64;

std::string stage_policy_name(bool fc1) {
  int32_t policy_id = -1;
  int32_t task_kind = -1;
  hip_qmoe_ragged_matmul_nbits_get_task_kind(fc1 ? 1 : 0, 4, kSelectorK, 1,
                                             &policy_id, &task_kind);
  return task_policy_name(policy_id);
}

// The op has no table and no tuner, so a fixed rule picks everything. This
// names what that rule picked for one hip_qmoe_ragged_matmul_nbits launch,
// read back through the production selectors: the stage's task policy, the
// queue policy, the grid, and the task kinds its row groups map to.
std::string ragged_config(bool fc1, const std::vector<int32_t>& groups,
                          int64_t total_rows, int64_t n, int64_t k) {
  static const char* const kKindNames[] = {"gemv", "wmma16", "wmma64"};
  bool used[3] = {false, false, false};
  for (size_t group = 0; group < groups.size() / 4; ++group) {
    int32_t policy_id = -1;
    int32_t task_kind = -1;
    if (hip_qmoe_ragged_matmul_nbits_get_task_kind(
            fc1 ? 1 : 0, 4, k, groups[group * 4 + 2], &policy_id, &task_kind) ==
            static_cast<int>(hipSuccess) &&
        task_kind >= kTaskGemv && task_kind <= kTaskWmma64) {
      used[task_kind] = true;
    }
  }
  std::string tasks;
  for (int kind = kTaskGemv; kind <= kTaskWmma64; ++kind) {
    if (!used[kind]) continue;
    if (!tasks.empty()) tasks += '+';
    tasks += kKindNames[kind];
  }
  int32_t cu_count = 0;
  int32_t resident_blocks = 0;
  int32_t grid_blocks = 0;
  int64_t upper_tasks = 0;
  hip_qmoe_ragged_matmul_nbits_get_launch_config(
      total_rows, n, 4, &cu_count, &resident_blocks, &grid_blocks, &upper_tasks);
  return "fixed:" + stage_policy_name(fc1) +
         " queue=" + expected_queue_policy().name +
         " grid=" + std::to_string(grid_blocks) + " tasks=" + tasks;
}

std::string case_shape(const Shape& shape, Routing routing, bool gather,
                       bool use_bias, bool use_zero_points) {
  char buffer[160];
  std::snprintf(buffer, sizeof(buffer), "R%d_E%d_N%d_K%d_bs%d_%s_%s%s%s",
                shape.rows, shape.experts, shape.n, shape.k, shape.block_size,
                routing_name(routing), gather ? "gather" : "contig",
                use_bias ? "_bias" : "", use_zero_points ? "_zp" : "");
  return buffer;
}

bool run_case(const Shape& shape, Routing routing, bool gather, bool use_bias,
              bool use_zero_points, hipStream_t stream) {
  hipdnn_ep_test::timing::CaseScope timing_case(
      "qmoe_ragged_mm/Xfp16_Wu4_Yfp16",
      case_shape(shape, routing, gather, use_bias, use_zero_points),
      "hip_qmoe_ragged_matmul_nbits");
  ResultRow result(
      case_shape(shape, routing, gather, use_bias, use_zero_points),
      "unlogged");
  const std::vector<int> counts = make_counts(shape, routing);
  std::vector<int32_t> groups;
  std::vector<int> expert_for_row;
  if (!build_groups(shape, counts, groups, expert_for_row)) {
    std::cerr << "FAIL descriptor coverage shape=" << shape.name
              << " routing=" << routing_name(routing) << '\n';
    return false;
  }
  result.row.config = ragged_config(gather, groups, shape.rows, shape.n, shape.k);

  const int input_rows = gather ? std::max(2, shape.rows / 2) : shape.rows;
  std::vector<__half> input(static_cast<size_t>(input_rows) * shape.k);
  for (int row = 0; row < input_rows; ++row) {
    for (int k = 0; k < shape.k; ++k) {
      input[static_cast<size_t>(row) * shape.k + k] =
          float_to_half(input_value(row, k));
    }
  }

  std::vector<int32_t> input_row_ids(shape.rows);
  for (int row = 0; row < shape.rows; ++row) {
    input_row_ids[row] = gather ? ((row * 3 + 1) % input_rows) : row;
  }

  const int k_blocks = (shape.k + shape.block_size - 1) / shape.block_size;
  const int weight_row_bytes = (shape.k + 1) / 2;
  std::vector<uint8_t> weights(
      static_cast<size_t>(shape.experts) * shape.n * weight_row_bytes, 0);
  std::vector<__half> scales(
      static_cast<size_t>(shape.experts) * shape.n * k_blocks);
  std::vector<uint8_t> zero_points(
      static_cast<size_t>(shape.experts) * shape.n * k_blocks);
  std::vector<__half> bias(static_cast<size_t>(shape.experts) * shape.n);

  for (int expert = 0; expert < shape.experts; ++expert) {
    for (int n = 0; n < shape.n; ++n) {
      const size_t expert_n = static_cast<size_t>(expert) * shape.n + n;
      for (int group = 0; group < k_blocks; ++group) {
        scales[expert_n * k_blocks + group] =
            float_to_half(scale_value(expert, n, group));
        zero_points[expert_n * k_blocks + group] = static_cast<uint8_t>(
            3 + ((expert * 5 + n * 3 + group) % 10));
        const int group_end =
            std::min(shape.k, (group + 1) * shape.block_size);
        for (int k0 = group * shape.block_size; k0 < group_end; k0 += 2) {
          const uint8_t low = quant_value(expert, n, k0);
          const uint8_t high = k0 + 1 < shape.k
                                   ? quant_value(expert, n, k0 + 1)
                                   : 8;
          weights[expert_n * weight_row_bytes + k0 / 2] =
              static_cast<uint8_t>(low | (high << 4));
        }
      }
      bias[expert_n] = float_to_half(bias_value(expert, n));
    }
  }

  std::vector<__half> expected(static_cast<size_t>(shape.rows) * shape.n);
  for (int row = 0; row < shape.rows; ++row) {
    const int expert = expert_for_row[row];
    const int source_row = input_row_ids[row];
    for (int n = 0; n < shape.n; ++n) {
      float accumulator = 0.0f;
      const size_t expert_n = static_cast<size_t>(expert) * shape.n + n;
      for (int k = 0; k < shape.k; ++k) {
        const int group = k / shape.block_size;
        const uint8_t packed =
            weights[expert_n * weight_row_bytes + k / 2];
        const float q = (k & 1) ? static_cast<float>(packed >> 4)
                                : static_cast<float>(packed & 0x0f);
        const float zero_point =
            use_zero_points
                ? static_cast<float>(zero_points[expert_n * k_blocks + group])
                : 8.0f;
        const float weight =
            (q - zero_point) *
            half_to_float(scales[expert_n * k_blocks + group]);
        accumulator +=
            half_to_float(input[static_cast<size_t>(source_row) * shape.k + k]) *
            weight;
      }
      if (use_bias) {
        accumulator += half_to_float(bias[expert_n]);
      }
      expected[static_cast<size_t>(row) * shape.n + n] =
          float_to_half(accumulator);
    }
  }

  DeviceBuffer<__half> d_input(input.size());
  DeviceBuffer<int32_t> d_input_row_ids(input_row_ids.size());
  DeviceBuffer<int32_t> d_groups(groups.size());
  DeviceBuffer<int32_t> d_group_count(1);
  DeviceBuffer<uint32_t> d_queue_head(1);
  DeviceBuffer<uint8_t> d_weights(weights.size());
  DeviceBuffer<__half> d_scales(scales.size());
  DeviceBuffer<uint8_t> d_zero_points(zero_points.size());
  DeviceBuffer<__half> d_bias(bias.size());
  const size_t output_elements = static_cast<size_t>(shape.rows) * shape.n;
  DeviceBuffer<__half> d_guarded_output(output_elements + 2 * kGuardElements);

  upload(d_input, input);
  upload(d_input_row_ids, input_row_ids);
  upload(d_groups, groups);
  const std::vector<int32_t> group_count = {
      static_cast<int32_t>(groups.size() / 4)};
  upload(d_group_count, group_count);
  upload(d_weights, weights);
  upload(d_scales, scales);
  upload(d_zero_points, zero_points);
  upload(d_bias, bias);
  const uint32_t zero = 0;
  HIP_CHECK(hipMemcpy(d_queue_head.get(), &zero, sizeof(zero),
                      hipMemcpyHostToDevice));

  std::vector<uint16_t> guard_bits(output_elements + 2 * kGuardElements,
                                   kGuardBits);
  HIP_CHECK(hipMemcpy(d_guarded_output.get(), guard_bits.data(),
                      guard_bits.size() * sizeof(uint16_t),
                      hipMemcpyHostToDevice));

  __half* output = d_guarded_output.get() + kGuardElements;
  const int status = hip_qmoe_ragged_matmul_nbits(
      reinterpret_cast<void*>(stream), d_input.get(),
      gather ? static_cast<const void*>(d_input_row_ids.get()) : nullptr,
      d_groups.get(), d_group_count.get(), d_queue_head.get(), d_weights.get(),
      d_scales.get(),
      use_zero_points ? static_cast<const void*>(d_zero_points.get()) : nullptr,
      use_bias ? static_cast<const void*>(d_bias.get()) : nullptr,
      output, shape.rows, shape.experts, shape.n, shape.k, 4,
      shape.block_size, sizeof(__half));
  if (status != static_cast<int>(hipSuccess)) {
    std::cerr << "FAIL launch status=" << status << " shape=" << shape.name
              << '\n';
    return false;
  }
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<__half> actual(output_elements);
  HIP_CHECK(hipMemcpy(actual.data(), output, output_elements * sizeof(__half),
                      hipMemcpyDeviceToHost));
  std::vector<uint16_t> guarded_result(guard_bits.size());
  HIP_CHECK(hipMemcpy(guarded_result.data(), d_guarded_output.get(),
                      guarded_result.size() * sizeof(uint16_t),
                      hipMemcpyDeviceToHost));

  bool guards_ok = true;
  for (int i = 0; i < kGuardElements; ++i) {
    guards_ok = guards_ok && guarded_result[i] == kGuardBits;
    guards_ok = guards_ok &&
                guarded_result[kGuardElements + output_elements + i] ==
                    kGuardBits;
  }

  const Metrics metrics = compare(actual, expected);
  const bool pass = guards_ok && metrics.finite && metrics.max_abs <= 0.02 &&
                    metrics.rel_l2 <= 0.01;

  // The expert weights are what a model streams from DRAM; the input, the
  // row groups and the output stay single, as they do in a model. Each launch
  // takes its own zeroed queue head, so nothing is reset inside the timed loop.
  constexpr int kIters = 20;
  const hipdnn_ep_test::ColdCopies expert_weights(
      {{d_weights.get(), weights.size()},
       {d_scales.get(), scales.size() * sizeof(__half)},
       {d_zero_points.get(), use_zero_points ? zero_points.size() : 0},
       {d_bias.get(), use_bias ? bias.size() * sizeof(__half) : 0}});
  const uint32_t launches = hipdnn_ep_test::timing::Policy{}.max_calls_per_batch;
  DeviceBuffer<uint32_t> d_queue_heads(launches);
  HIP_CHECK(hipMemset(d_queue_heads.get(), 0, launches * sizeof(uint32_t)));
  int next_head = 0;
  const double time_ms = hipdnn_ep_test::rotatedMeanMs(
      stream, kIters, expert_weights, [&](int c) {
        return hip_qmoe_ragged_matmul_nbits(
            reinterpret_cast<void*>(stream), d_input.get(),
            gather ? static_cast<const void*>(d_input_row_ids.get()) : nullptr,
            d_groups.get(), d_group_count.get(),
            d_queue_heads.get() + next_head++, expert_weights.part(c, 0),
            expert_weights.part(c, 1),
            use_zero_points ? expert_weights.part(c, 2) : nullptr,
            use_bias ? expert_weights.part(c, 3) : nullptr, output, shape.rows,
            shape.experts, shape.n, shape.k, 4, shape.block_size,
            sizeof(__half));
      }, [&](uint32_t count) {
        // Adaptive timing has no total-call cap. Reuse at most one bounded
        // batch of zeroed queue heads, prepared before the stream gate/events.
        next_head = 0;
        HIP_CHECK(hipMemsetAsync(d_queue_heads.get(), 0,
                                count * sizeof(uint32_t), stream));
      });

  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << metrics.rel_l2
            << " n=" << output_elements << " shape=" << shape.name
            << " routing=" << routing_name(routing)
            << " input=" << (gather ? "gather" : "contiguous")
            << " bias=" << (use_bias ? "on" : "off")
            << " zp=" << (use_zero_points ? "on" : "off")
            << " maxAbs=" << metrics.max_abs
            << " guards=" << (guards_ok ? "PASS" : "FAIL")
            << " time_ms=" << time_ms << '\n';
  result.row.time_ms = time_ms;
  result.finish(metrics.rel_l2, pass);
  return pass;
}

bool run_bucket_descriptor_case(hipStream_t stream) {
  constexpr int counts[] = {1, 2, 7, 8, 15, 16, 31, 32, 63, 64, 65};
  constexpr int experts = sizeof(counts) / sizeof(counts[0]);
  int pairs = 0;
  for (int count : counts) pairs += count;
  ResultRow result("descriptors_E" + std::to_string(experts) + "_P" +
                       std::to_string(pairs) + "_k1",
                   "fixed:group_rows<=" + std::to_string(kMaxRowsPerGroup));

  std::vector<int32_t> expert_indices;
  std::vector<__half> expert_weights;
  std::vector<int32_t> expected_counts(experts);
  std::vector<int32_t> expected_offsets(experts + 1, 0);
  std::vector<int32_t> expected_groups;
  for (int expert = 0; expert < experts; ++expert) {
    expected_counts[expert] = counts[expert];
    expected_offsets[expert + 1] = expected_offsets[expert] + counts[expert];
    for (int i = 0; i < counts[expert]; ++i) {
      expert_indices.push_back(expert);
      expert_weights.push_back(float_to_half(1.0f));
    }
    for (int row = expected_offsets[expert]; row < expected_offsets[expert + 1];
         row += kMaxRowsPerGroup) {
      const int rows = std::min(kMaxRowsPerGroup,
                                expected_offsets[expert + 1] - row);
      expected_groups.push_back(expert);
      expected_groups.push_back(row);
      expected_groups.push_back(rows);
      expected_groups.push_back(0);
    }
  }

  DeviceBuffer<int32_t> d_indices(expert_indices.size());
  DeviceBuffer<__half> d_weights(expert_weights.size());
  DeviceBuffer<int32_t> d_counts(experts);
  DeviceBuffer<int32_t> d_offsets(experts + 1);
  DeviceBuffer<int32_t> d_sorted_ids(pairs);
  DeviceBuffer<__half> d_sorted_weights(pairs);
  DeviceBuffer<int32_t> d_pair_to_sorted(pairs);
  DeviceBuffer<int32_t> d_groups(static_cast<size_t>(pairs) * 4);
  DeviceBuffer<int32_t> d_group_count(1);
  DeviceBuffer<uint32_t> d_fc1_queue(1);
  DeviceBuffer<uint32_t> d_fc2_queue(1);
  upload(d_indices, expert_indices);
  upload(d_weights, expert_weights);
  const uint32_t dirty_queue = 0x12345678u;
  HIP_CHECK(hipMemcpy(d_fc1_queue.get(), &dirty_queue, sizeof(dirty_queue),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_fc2_queue.get(), &dirty_queue, sizeof(dirty_queue),
                      hipMemcpyHostToDevice));

  const int status = hip_qmoe_bucket_tokens_ragged(
      reinterpret_cast<void*>(stream), d_indices.get(), d_weights.get(),
      d_counts.get(), d_offsets.get(), d_sorted_ids.get(),
      d_sorted_weights.get(), d_pair_to_sorted.get(), d_groups.get(),
      d_group_count.get(), d_fc1_queue.get(), d_fc2_queue.get(), pairs,
      experts, /*k=*/1, kMaxRowsPerGroup, sizeof(__half));
  if (status != static_cast<int>(hipSuccess)) {
    std::cout << "FAIL relL2=inf n=" << pairs
              << " shape=adaptive_descriptors launch=" << status << '\n';
    return false;
  }
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<int32_t> got_counts(experts);
  std::vector<int32_t> got_offsets(experts + 1);
  std::vector<int32_t> got_groups(expected_groups.size());
  int32_t got_group_count = 0;
  uint32_t got_fc1_queue = dirty_queue;
  uint32_t got_fc2_queue = dirty_queue;
  HIP_CHECK(hipMemcpy(got_counts.data(), d_counts.get(),
                      got_counts.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got_offsets.data(), d_offsets.get(),
                      got_offsets.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&got_group_count, d_group_count.get(), sizeof(int32_t),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got_groups.data(), d_groups.get(),
                      got_groups.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&got_fc1_queue, d_fc1_queue.get(), sizeof(uint32_t),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&got_fc2_queue, d_fc2_queue.get(), sizeof(uint32_t),
                      hipMemcpyDeviceToHost));

  bool reserved_zero = true;
  for (size_t group = 0; group < got_groups.size() / 4; ++group) {
    reserved_zero = reserved_zero && got_groups[group * 4 + 3] == 0;
  }
  const bool pass = got_counts == expected_counts &&
                    got_offsets == expected_offsets &&
                    got_group_count ==
                        static_cast<int32_t>(expected_groups.size() / 4) &&
                    got_groups == expected_groups && got_fc1_queue == 0 &&
                    got_fc2_queue == 0 && reserved_zero;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=0 n=" << pairs
            << " shape=adaptive_descriptors maxAbs=0 metadata="
            << (pass ? "PASS" : "FAIL")
            << " descriptor_field=reserved_zero\n";
  result.finish(0.0, pass);
  return pass;
}

bool run_task_policy_case(bool fc1) {
  const TaskPolicyExpectation expected = expected_task_policy(fc1);
  bool pass = true;
  bool saw_kind[3] = {false, false, false};
  for (int rows = 1; rows <= kMaxRowsPerGroup; ++rows) {
    int32_t policy_id = -1;
    int32_t task_kind = -1;
    const int status = hip_qmoe_ragged_matmul_nbits_get_task_kind(
        fc1 ? 1 : 0, 4, kSelectorK, rows, &policy_id, &task_kind);
    const int expected_kind =
        rows <= expected.gemv_max_rows
            ? kTaskGemv
            : rows <= expected.wmma16_max_rows ? kTaskWmma16 : kTaskWmma64;
    pass = pass && status == static_cast<int>(hipSuccess) &&
           policy_id == expected.id && task_kind == expected_kind;
    if (task_kind >= kTaskGemv && task_kind <= kTaskWmma64) {
      saw_kind[task_kind] = true;
    }
  }
  pass = pass && saw_kind[kTaskGemv] && saw_kind[kTaskWmma16] &&
         saw_kind[kTaskWmma64];
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=0 n=64"
            << " shape=task_policy stage=" << (fc1 ? "fc1" : "fc2")
            << " policy=" << expected.name
            << " boundaries=" << expected.gemv_max_rows << ','
            << expected.wmma16_max_rows << ",64\n";
  ResultRow result(std::string("task_policy_") + (fc1 ? "fc1" : "fc2"),
                   "fixed:" + stage_policy_name(fc1) +
                       " gemv<=" + std::to_string(expected.gemv_max_rows) +
                       " wmma16<=" + std::to_string(expected.wmma16_max_rows));
  result.finish(0.0, pass);
  return pass;
}

bool run_launcher_grid_case() {
  struct LaunchShape {
    int64_t rows;
    int64_t n;
  };
  constexpr LaunchShape shapes[] = {
      {1, 17}, {20, 17}, {64, 5760}, {512, 5760}, {2048, 2880}};

  bool pass = true;
  bool saw_task_bound = false;
  bool saw_occupancy_bound = false;
  int32_t expected_cu_count = 0;
  int32_t expected_resident_blocks = 0;
  const char* block_override =
      std::getenv("HIPDNN_QMOE_RAGGED_GRID_BLOCKS");
  const char* factor_override =
      std::getenv("HIPDNN_QMOE_RAGGED_GRID_FACTOR");
  const int valid_blocks[] = {20, 40, 80, 160, 320, 640, 4096};
  const int valid_factors[] = {1, 2, 4, 8, 16};
  auto parse_candidate = [](const char* text, const int* candidates,
                            size_t candidate_count) {
    if (!text || !*text) {
      return 0;
    }
    char* end = nullptr;
    const long parsed = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || parsed <= 0 ||
        parsed > std::numeric_limits<int>::max()) {
      return 0;
    }
    const int value = static_cast<int>(parsed);
    return std::find(candidates, candidates + candidate_count, value) !=
                   candidates + candidate_count
               ? value
               : 0;
  };
  const int expected_blocks =
      parse_candidate(block_override, valid_blocks,
                      sizeof(valid_blocks) / sizeof(valid_blocks[0]));
  const int expected_factor =
      block_override
          ? 0
          : parse_candidate(factor_override, valid_factors,
                            sizeof(valid_factors) / sizeof(valid_factors[0]));
  for (const LaunchShape& shape : shapes) {
    int32_t cu_count = 0;
    int32_t resident_blocks = 0;
    int32_t grid_blocks = 0;
    int64_t upper_tasks = 0;
    const int status = hip_qmoe_ragged_matmul_nbits_get_launch_config(
        shape.rows, shape.n, 4, &cu_count, &resident_blocks, &grid_blocks,
        &upper_tasks);
    const int64_t expected_tasks = shape.rows * ((shape.n + 63) / 64);
    const int64_t resident_capacity =
        static_cast<int64_t>(cu_count) * resident_blocks;
    const int production_factor = shape.rows >= 512 ? 2 : 1;
    int64_t expected_limit = resident_capacity * production_factor;
    if (expected_blocks > 0) {
      expected_limit = expected_blocks;
    } else if (expected_factor > 0) {
      expected_limit *= expected_factor;
    }
    const int64_t expected_grid = std::min(expected_tasks, expected_limit);
    const bool shape_pass = status == static_cast<int>(hipSuccess) &&
                            cu_count > 0 && resident_blocks > 0 &&
                            upper_tasks == expected_tasks &&
                            grid_blocks == expected_grid &&
                            grid_blocks <= upper_tasks;
    if (expected_cu_count == 0) {
      expected_cu_count = cu_count;
      expected_resident_blocks = resident_blocks;
    } else {
      pass = pass && cu_count == expected_cu_count &&
             resident_blocks == expected_resident_blocks;
    }
    saw_task_bound = saw_task_bound || expected_tasks <= resident_capacity;
    saw_occupancy_bound =
        saw_occupancy_bound || expected_tasks > resident_capacity;
    pass = pass && shape_pass;
    std::cout << (shape_pass ? "PASS" : "FAIL")
              << " launch_config rows=" << shape.rows << " N=" << shape.n
              << " cu_count=" << cu_count
              << " resident_blocks_per_cu=" << resident_blocks
              << " occupancy_cap=" << resident_capacity
              << " expected_grid_limit=" << expected_limit
              << " grid_blocks=" << grid_blocks
              << " upper_tasks=" << upper_tasks << '\n';
  }
  pass = pass && saw_task_bound && saw_occupancy_bound;
  std::cout << (pass ? "PASS" : "FAIL")
            << " relL2=0 n=5 shape=launcher_grid maxAbs=0"
            << " task_bound=" << (saw_task_bound ? "PASS" : "FAIL")
            << " occupancy_bound="
            << (saw_occupancy_bound ? "PASS" : "FAIL") << '\n';
  ResultRow result("launcher_grid",
                   "fixed:cu=" + std::to_string(expected_cu_count) +
                       " blocks_per_cu=" +
                       std::to_string(expected_resident_blocks));
  result.finish(0.0, pass);
  return pass;
}

struct PackedMatrix {
  int experts = 0;
  int n = 0;
  int k = 0;
  int block_size = 0;
  int k_blocks = 0;
  int row_bytes = 0;
  std::vector<uint8_t> weights;
  std::vector<__half> scales;
  std::vector<uint8_t> zero_points;
  std::vector<__half> bias;
};

PackedMatrix make_matrix(int experts, int n, int k, int block_size,
                         int seed) {
  PackedMatrix matrix;
  matrix.experts = experts;
  matrix.n = n;
  matrix.k = k;
  matrix.block_size = block_size;
  matrix.k_blocks = (k + block_size - 1) / block_size;
  matrix.row_bytes = (k + 1) / 2;
  matrix.weights.resize(static_cast<size_t>(experts) * n * matrix.row_bytes, 0);
  matrix.scales.resize(static_cast<size_t>(experts) * n * matrix.k_blocks);
  matrix.zero_points.resize(
      static_cast<size_t>(experts) * n * matrix.k_blocks);
  matrix.bias.resize(static_cast<size_t>(experts) * n);

  for (int expert = 0; expert < experts; ++expert) {
    for (int col = 0; col < n; ++col) {
      const size_t expert_col = static_cast<size_t>(expert) * n + col;
      for (int group = 0; group < matrix.k_blocks; ++group) {
        matrix.scales[expert_col * matrix.k_blocks + group] = float_to_half(
            0.0078125f * static_cast<float>(1 +
                ((expert * 3 + col + group + seed) % 5)));
        matrix.zero_points[expert_col * matrix.k_blocks + group] =
            static_cast<uint8_t>(2 + ((expert + col * 3 + group + seed) % 12));
        const int group_end = std::min(k, (group + 1) * block_size);
        for (int k0 = group * block_size; k0 < group_end; k0 += 2) {
          const uint8_t low = static_cast<uint8_t>(
              (expert * 7 + col * 5 + k0 * 3 + seed) & 0x0f);
          const uint8_t high = k0 + 1 < k
                                   ? static_cast<uint8_t>(
                                         (expert * 7 + col * 5 +
                                          (k0 + 1) * 3 + seed) &
                                         0x0f)
                                   : 8;
          matrix.weights[expert_col * matrix.row_bytes + k0 / 2] =
              static_cast<uint8_t>(low | (high << 4));
        }
      }
      matrix.bias[expert_col] = float_to_half(
          static_cast<float>(((expert * 3 + col + seed) % 9) - 4) / 64.0f);
    }
  }
  return matrix;
}

void cpu_matrix_row(const __half* input, int expert,
                    const PackedMatrix& matrix, __half* output) {
  for (int col = 0; col < matrix.n; ++col) {
    const size_t expert_col = static_cast<size_t>(expert) * matrix.n + col;
    float accumulator = 0.0f;
    for (int k = 0; k < matrix.k; ++k) {
      const int group = k / matrix.block_size;
      const uint8_t packed =
          matrix.weights[expert_col * matrix.row_bytes + k / 2];
      const float q = (k & 1) ? static_cast<float>(packed >> 4)
                              : static_cast<float>(packed & 0x0f);
      const float weight =
          (q - static_cast<float>(
                   matrix.zero_points[expert_col * matrix.k_blocks + group])) *
          half_to_float(matrix.scales[expert_col * matrix.k_blocks + group]);
      accumulator += half_to_float(input[k]) * weight;
    }
    output[col] = float_to_half(accumulator + half_to_float(matrix.bias[expert_col]));
  }
}

bool run_grouped_partial_block_case(hipStream_t stream) {
  constexpr int experts = 2;
  constexpr int rows = 3;
  constexpr int n = 64;
  constexpr int k = 96;
  constexpr int block_size = 64;
  constexpr int tile_rows = 16;
  const PackedMatrix matrix = make_matrix(experts, n, k, block_size, 13);

  std::vector<__half> input(static_cast<size_t>(rows) * k);
  for (int row = 0; row < rows; ++row)
    for (int col = 0; col < k; ++col)
      input[static_cast<size_t>(row) * k + col] =
          float_to_half(input_value(row + 7, col));

  const std::vector<int32_t> expert_offsets = {0, 1, 3};
  const std::vector<int32_t> row_tiles = {0, 0, 1, 1, 0, 2};
  const std::vector<int32_t> num_row_tiles = {2};
  std::vector<__half> expected(static_cast<size_t>(rows) * n);
  for (int row = 0; row < rows; ++row) {
    const int expert = row < expert_offsets[1] ? 0 : 1;
    for (int col = 0; col < n; ++col) {
      const size_t expert_col = static_cast<size_t>(expert) * n + col;
      float accumulator = 0.0f;
      for (int col_k = 0; col_k < k; ++col_k) {
        const uint8_t packed =
            matrix.weights[expert_col * matrix.row_bytes + col_k / 2];
        const float q = (col_k & 1) ? static_cast<float>(packed >> 4)
                                    : static_cast<float>(packed & 0x0f);
        const float scale = half_to_float(
            matrix.scales[expert_col * matrix.k_blocks +
                          col_k / block_size]);
        accumulator += half_to_float(input[static_cast<size_t>(row) * k +
                                           col_k]) *
                       (q - 8.0f) * scale;
      }
      expected[static_cast<size_t>(row) * n + col] =
          float_to_half(accumulator + half_to_float(matrix.bias[expert_col]));
    }
  }

  DeviceBuffer<__half> d_input(input.size());
  DeviceBuffer<uint8_t> d_weights(matrix.weights.size());
  DeviceBuffer<__half> d_scales(matrix.scales.size());
  DeviceBuffer<__half> d_bias(matrix.bias.size());
  DeviceBuffer<int32_t> d_expert_offsets(expert_offsets.size());
  DeviceBuffer<int32_t> d_row_tiles(row_tiles.size());
  DeviceBuffer<int32_t> d_num_row_tiles(num_row_tiles.size());
  DeviceBuffer<__half> d_output(expected.size());
  upload(d_input, input);
  upload(d_weights, matrix.weights);
  upload(d_scales, matrix.scales);
  upload(d_bias, matrix.bias);
  upload(d_expert_offsets, expert_offsets);
  upload(d_row_tiles, row_tiles);
  upload(d_num_row_tiles, num_row_tiles);

  const int status = hip_matmul_nbits_wmma_smallm_grouped(
      reinterpret_cast<void*>(stream), -1, d_input.get(), nullptr,
      d_weights.get(), d_scales.get(), nullptr, /*zp_packed_u4=*/1, d_bias.get(),
      d_expert_offsets.get(), d_row_tiles.get(), d_num_row_tiles.get(),
      d_output.get(), num_row_tiles[0], tile_rows, n, k, 4, block_size,
      sizeof(__half));
  if (status != static_cast<int>(hipSuccess))
    return false;
  HIP_CHECK(hipStreamSynchronize(stream));

  std::vector<__half> actual(expected.size());
  HIP_CHECK(hipMemcpy(actual.data(), d_output.get(),
                      actual.size() * sizeof(__half), hipMemcpyDeviceToHost));
  const Metrics metrics = compare(actual, expected);
  const bool pass =
      metrics.finite && metrics.max_abs <= 0.05 && metrics.rel_l2 <= 0.01;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << metrics.rel_l2
            << " n=" << actual.size() << " shape=grouped_partial_block"
            << " maxAbs=" << metrics.max_abs << '\n';
  ResultRow result("grouped_partial_block",
                   "fixed:K=96 block_size=64 packed_stride=48");
  result.finish(metrics.rel_l2, pass);
  return pass;
}

// The grouped GEMM with an explicit config at a K that takes several waves of
// K chunks: cfg 0/1 run 18 chunks per wave (a guarded last wave here), cfg
// 6/7/8 run 16 (even waves). cfg 0/6 take 16-row tiles, cfg 1/7 32-row tiles,
// cfg 8 64-row tiles. gather reads the grouped rows from a shorter token
// matrix through row ids.
bool run_grouped_cpw_case(hipStream_t stream, int cfg, int k, bool gather) {
  constexpr int experts = 3;
  constexpr int n = 64;
  constexpr int block_size = 128;
  const int tile_rows = (cfg == 0 || cfg == 6) ? 16 : cfg == 8 ? 64 : 32;
  const std::vector<int32_t> expert_rows =
      tile_rows == 16   ? std::vector<int32_t>{5, 16, 11}
      : tile_rows == 64 ? std::vector<int32_t>{40, 64, 33}
                        : std::vector<int32_t>{20, 32, 7};
  std::vector<int32_t> expert_offsets = {0};
  std::vector<int32_t> row_tiles;
  for (int expert = 0; expert < experts; ++expert) {
    expert_offsets.push_back(expert_offsets.back() + expert_rows[expert]);
    row_tiles.insert(row_tiles.end(), {expert, 0, expert_rows[expert]});
  }
  const int rows = expert_offsets.back();
  const std::vector<int32_t> num_row_tiles = {experts};
  const PackedMatrix matrix = make_matrix(experts, n, k, block_size, 21);

  const int src_rows = gather ? rows / 2 + 3 : rows;
  std::vector<int32_t> row_ids(rows);
  for (int row = 0; row < rows; ++row)
    row_ids[row] = gather ? (row * 7 + 3) % src_rows : row;
  std::vector<__half> input(static_cast<size_t>(src_rows) * k);
  for (int row = 0; row < src_rows; ++row)
    for (int col = 0; col < k; ++col)
      input[static_cast<size_t>(row) * k + col] =
          float_to_half(input_value(row + 3, col));

  std::vector<__half> expected(static_cast<size_t>(rows) * n);
  for (int expert = 0; expert < experts; ++expert) {
    for (int row = expert_offsets[expert]; row < expert_offsets[expert + 1];
         ++row) {
      const __half* a_row = &input[static_cast<size_t>(row_ids[row]) * k];
      for (int col = 0; col < n; ++col) {
        const size_t expert_col = static_cast<size_t>(expert) * n + col;
        float accumulator = 0.0f;
        for (int col_k = 0; col_k < k; ++col_k) {
          const uint8_t packed =
              matrix.weights[expert_col * matrix.row_bytes + col_k / 2];
          const float q = (col_k & 1) ? static_cast<float>(packed >> 4)
                                      : static_cast<float>(packed & 0x0f);
          const float scale = half_to_float(
              matrix.scales[expert_col * matrix.k_blocks + col_k / block_size]);
          accumulator += half_to_float(a_row[col_k]) * (q - 8.0f) * scale;
        }
        expected[static_cast<size_t>(row) * n + col] = float_to_half(
            accumulator + half_to_float(matrix.bias[expert_col]));
      }
    }
  }

  DeviceBuffer<__half> d_input(input.size());
  DeviceBuffer<uint8_t> d_weights(matrix.weights.size());
  DeviceBuffer<__half> d_scales(matrix.scales.size());
  DeviceBuffer<__half> d_bias(matrix.bias.size());
  DeviceBuffer<int32_t> d_expert_offsets(expert_offsets.size());
  DeviceBuffer<int32_t> d_row_tiles(row_tiles.size());
  DeviceBuffer<int32_t> d_num_row_tiles(num_row_tiles.size());
  DeviceBuffer<int32_t> d_row_ids(row_ids.size());
  DeviceBuffer<__half> d_output(expected.size());
  upload(d_input, input);
  upload(d_weights, matrix.weights);
  upload(d_scales, matrix.scales);
  upload(d_bias, matrix.bias);
  upload(d_expert_offsets, expert_offsets);
  upload(d_row_tiles, row_tiles);
  upload(d_num_row_tiles, num_row_tiles);
  upload(d_row_ids, row_ids);

  const std::string shape = "grouped_cfg" + std::to_string(cfg) + "_K" +
                            std::to_string(k) + "_tile" +
                            std::to_string(tile_rows) +
                            (gather ? "_gather" : "");
  const int status = hip_matmul_nbits_wmma_smallm_grouped(
      reinterpret_cast<void*>(stream), cfg, d_input.get(),
      gather ? d_row_ids.get() : nullptr, d_weights.get(),
      d_scales.get(), nullptr, /*zp_packed_u4=*/1, d_bias.get(),
      d_expert_offsets.get(), d_row_tiles.get(), d_num_row_tiles.get(),
      d_output.get(), experts, tile_rows, n, k, 4, block_size, sizeof(__half));
  Metrics metrics;
  if (status == static_cast<int>(hipSuccess)) {
    HIP_CHECK(hipStreamSynchronize(stream));
    std::vector<__half> actual(expected.size());
    HIP_CHECK(hipMemcpy(actual.data(), d_output.get(),
                        actual.size() * sizeof(__half), hipMemcpyDeviceToHost));
    metrics = compare(actual, expected);
  }
  const bool pass = metrics.finite && metrics.rel_l2 <= 5e-3;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << metrics.rel_l2
            << " status=" << status << " shape=" << shape << '\n';
  ResultRow result(shape, "fixed:cfg=" + std::to_string(cfg) +
                              " block_size=128");
  result.finish(metrics.rel_l2, pass);
  return pass;
}

struct TileClassSpec {
  int64_t lo, hi, rows;
};

bool tile_class_has(const TileClassSpec& tc, int count) {
  return count > tc.lo && (tc.hi < 0 || count <= tc.hi);
}

// Host model of hip_qmoe_build_row_tile_classes (split: _split) for class cls.
std::vector<int32_t> expected_class_tiles(
    const std::vector<int32_t>& counts,
    const std::vector<TileClassSpec>& classes, size_t cls, bool split) {
  const TileClassSpec& tc = classes[cls];
  std::vector<int32_t> tiles;
  for (int expert = 0; expert < static_cast<int>(counts.size()); ++expert) {
    const int count = counts[expert];
    if (split) {
      for (int row0 = 0; row0 < count;) {
        size_t c = 0;
        while (c < classes.size() && !tile_class_has(classes[c], count - row0))
          ++c;
        if (c == classes.size())
          break;
        const int n = std::min(static_cast<int>(classes[c].rows), count - row0);
        if (c == cls)
          tiles.insert(tiles.end(), {expert, row0, n});
        row0 += n;
      }
      continue;
    }
    if (!tile_class_has(tc, count))
      continue;
    for (int row0 = 0; row0 < count; row0 += static_cast<int>(tc.rows))
      tiles.insert(tiles.end(),
                   {expert, row0,
                    std::min(static_cast<int>(tc.rows), count - row0)});
  }
  return tiles;
}

int64_t class_capacity(const std::vector<int32_t>& counts,
                       const TileClassSpec& tc) {
  int64_t total = 0;
  for (int32_t count : counts) total += count;
  const int64_t experts = static_cast<int64_t>(counts.size());
  return tc.hi >= 0 && tc.hi <= tc.rows ? experts : total / tc.rows + experts;
}

// Offsets (in int32) of each class's list in one buffer; the last entry is
// the buffer size.
std::vector<size_t> tile_list_offsets(const std::vector<int32_t>& counts,
                                      const std::vector<TileClassSpec>& classes) {
  std::vector<size_t> offsets = {0};
  for (const TileClassSpec& tc : classes)
    offsets.push_back(offsets.back() +
                      static_cast<size_t>(class_capacity(counts, tc)) * 3);
  return offsets;
}

// Builds per-class row-tile lists on the device into tiles at
// tile_list_offsets; returns false on a launch error.
bool build_row_tile_classes(hipStream_t stream,
                            const std::vector<int32_t>& counts,
                            const std::vector<TileClassSpec>& classes,
                            DeviceBuffer<int32_t>* tiles,
                            DeviceBuffer<int32_t>* num_tiles,
                            bool split = false) {
  DeviceBuffer<int32_t> d_counts(counts.size());
  upload(d_counts, counts);
  const std::vector<size_t> offsets = tile_list_offsets(counts, classes);
  std::vector<int64_t> lo, hi, rows;
  std::vector<void*> tile_ptrs;
  for (size_t c = 0; c < classes.size(); ++c) {
    lo.push_back(classes[c].lo);
    hi.push_back(classes[c].hi);
    rows.push_back(classes[c].rows);
    tile_ptrs.push_back(tiles->get() + offsets[c]);
  }
  const int status = (split ? hip_qmoe_build_row_tile_classes_split
                            : hip_qmoe_build_row_tile_classes)(
      reinterpret_cast<void*>(stream), d_counts.get(),
      static_cast<int64_t>(counts.size()),
      static_cast<int64_t>(classes.size()), lo.data(), hi.data(), rows.data(),
      tile_ptrs.data(), num_tiles->get());
  if (status != static_cast<int>(hipSuccess))
    return false;
  HIP_CHECK(hipStreamSynchronize(stream));
  return true;
}

// The prefill tile classes over boundary counts (0, 16/17, 32/33, 64/65,
// multiples of 128 +- 1) followed by pseudo-random experts; every list must
// match the host model exactly, in ascending expert order. split runs the
// 16/32/64 classes with the 64-row class unbounded, so experts past 64 rows
// leave a 16- or 32-row remainder tile.
bool run_row_tile_classes_case(hipStream_t stream, bool split) {
  std::vector<int32_t> counts = {0,  1,  16,  17,  32,  33,  64,  65,
                                 127, 128, 129, 255, 256, 257, 0,  700};
  for (int expert = 0; expert < 600; ++expert)
    counts.push_back((expert * 37 + 11) % 97 == 0 ? 0 : (expert * 53) % 211);
  const std::vector<TileClassSpec> classes =
      split ? std::vector<TileClassSpec>{{0, 16, 16}, {16, 32, 32}, {32, -1, 64}}
            : std::vector<TileClassSpec>{
                  {0, 16, 16}, {16, 32, 32}, {32, 64, 64}, {64, -1, 128}};

  const std::vector<size_t> offsets = tile_list_offsets(counts, classes);
  DeviceBuffer<int32_t> d_tiles(offsets.back());
  DeviceBuffer<int32_t> d_num_tiles(classes.size());
  bool pass = build_row_tile_classes(stream, counts, classes, &d_tiles,
                                     &d_num_tiles, split);
  std::vector<int32_t> num_tiles(classes.size(), -1);
  if (pass)
    HIP_CHECK(hipMemcpy(num_tiles.data(), d_num_tiles.get(),
                        num_tiles.size() * sizeof(int32_t),
                        hipMemcpyDeviceToHost));
  for (size_t c = 0; pass && c < classes.size(); ++c) {
    const std::vector<int32_t> expected =
        expected_class_tiles(counts, classes, c, split);
    std::vector<int32_t> actual(expected.size());
    if (num_tiles[c] * 3 != static_cast<int32_t>(expected.size())) {
      pass = false;
      break;
    }
    if (!actual.empty())
      HIP_CHECK(hipMemcpy(actual.data(), d_tiles.get() + offsets[c],
                          actual.size() * sizeof(int32_t),
                          hipMemcpyDeviceToHost));
    pass = actual == expected;
  }
  const std::string shape = split ? "row_tile_classes_split" : "row_tile_classes";
  std::cout << (pass ? "PASS" : "FAIL") << " shape=" << shape
            << " experts=" << counts.size() << '\n';
  ResultRow result(shape, split ? "fixed:classes=16/32/64+"
                                : "fixed:classes=16/32/64/128");
  result.finish(pass ? 0.0 : 1.0, pass);
  return pass;
}

// The tall grouped tile over a device-built 128-row list: experts with one
// row, a partial tile, an exact tile and several tiles; n = 192 leaves a
// partial column tile, k = 96 an odd and k = 640 an even number of K steps.
// gather reads the grouped rows from a shorter token matrix through row ids.
bool run_tiled_grouped_case(hipStream_t stream, int n, int k, int block_size,
                            bool use_bias, bool gather) {
  const std::vector<int32_t> counts = {1, 0, 65, 128, 129, 300};
  const int experts = static_cast<int>(counts.size());
  std::vector<int32_t> expert_offsets = {0};
  for (int32_t count : counts)
    expert_offsets.push_back(expert_offsets.back() + count);
  const int rows = expert_offsets.back();
  const PackedMatrix matrix = make_matrix(experts, n, k, block_size, 29);

  const int src_rows = gather ? rows / 3 + 5 : rows;
  std::vector<int32_t> row_ids(rows);
  for (int row = 0; row < rows; ++row)
    row_ids[row] = gather ? (row * 11 + 4) % src_rows : row;
  std::vector<__half> input(static_cast<size_t>(src_rows) * k);
  for (int row = 0; row < src_rows; ++row)
    for (int col = 0; col < k; ++col)
      input[static_cast<size_t>(row) * k + col] =
          float_to_half(input_value(row + 5, col));

  std::vector<__half> expected(static_cast<size_t>(rows) * n);
  for (int expert = 0; expert < experts; ++expert) {
    for (int row = expert_offsets[expert]; row < expert_offsets[expert + 1];
         ++row) {
      const __half* a_row = &input[static_cast<size_t>(row_ids[row]) * k];
      for (int col = 0; col < n; ++col) {
        const size_t expert_col = static_cast<size_t>(expert) * n + col;
        float accumulator = 0.0f;
        for (int col_k = 0; col_k < k; ++col_k) {
          const uint8_t packed =
              matrix.weights[expert_col * matrix.row_bytes + col_k / 2];
          const float q = (col_k & 1) ? static_cast<float>(packed >> 4)
                                      : static_cast<float>(packed & 0x0f);
          const float scale = half_to_float(
              matrix.scales[expert_col * matrix.k_blocks + col_k / block_size]);
          accumulator += half_to_float(a_row[col_k]) * (q - 8.0f) * scale;
        }
        if (use_bias) accumulator += half_to_float(matrix.bias[expert_col]);
        expected[static_cast<size_t>(row) * n + col] =
            float_to_half(accumulator);
      }
    }
  }

  const std::vector<TileClassSpec> classes = {
      {0, -1, HIP_MATMUL_NBITS_TILED_GROUPED_ROWS}};
  DeviceBuffer<int32_t> d_tiles(tile_list_offsets(counts, classes).back());
  DeviceBuffer<int32_t> d_num_tiles(1);
  const std::string shape = "tiled_grouped_N" + std::to_string(n) + "_K" +
                            std::to_string(k) + "_bs" +
                            std::to_string(block_size) +
                            (use_bias ? "_bias" : "") +
                            (gather ? "_gather" : "");
  int status = -1;
  Metrics metrics;
  if (build_row_tile_classes(stream, counts, classes, &d_tiles,
                             &d_num_tiles)) {
    DeviceBuffer<__half> d_input(input.size());
    DeviceBuffer<uint8_t> d_weights(matrix.weights.size());
    DeviceBuffer<__half> d_scales(matrix.scales.size());
    DeviceBuffer<__half> d_bias(matrix.bias.size());
    DeviceBuffer<int32_t> d_expert_offsets(expert_offsets.size());
    DeviceBuffer<int32_t> d_row_ids(row_ids.size());
    DeviceBuffer<__half> d_output(expected.size());
    upload(d_input, input);
    upload(d_weights, matrix.weights);
    upload(d_scales, matrix.scales);
    upload(d_bias, matrix.bias);
    upload(d_expert_offsets, expert_offsets);
    upload(d_row_ids, row_ids);
    status = hip_matmul_nbits_wmma_tiled_grouped(
        reinterpret_cast<void*>(stream), d_input.get(),
        gather ? d_row_ids.get() : nullptr, d_weights.get(), d_scales.get(),
        use_bias ? d_bias.get() : nullptr,
        d_expert_offsets.get(), d_tiles.get(), d_num_tiles.get(),
        d_output.get(), class_capacity(counts, classes[0]), n, k, 4,
        block_size, sizeof(__half));
    if (status == static_cast<int>(hipSuccess)) {
      HIP_CHECK(hipStreamSynchronize(stream));
      std::vector<__half> actual(expected.size());
      HIP_CHECK(hipMemcpy(actual.data(), d_output.get(),
                          actual.size() * sizeof(__half),
                          hipMemcpyDeviceToHost));
      metrics = compare(actual, expected);
    }
  }
  const bool pass = metrics.finite && metrics.rel_l2 <= 5e-3;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << metrics.rel_l2
            << " status=" << status << " shape=" << shape << '\n';
  ResultRow result(shape, "fixed:tile=128 block_size=" +
                              std::to_string(block_size));
  result.finish(metrics.rel_l2, pass);
  return pass;
}

// Double-buffered 64x64x64 grouped tile (block_size=32, K%64==0): tests
// partial rows, exact 64 rows, multi-tile experts, partial N, bias, and gather.
bool run_grouped64_case(hipStream_t stream, int n, int k, bool use_bias,
                        bool gather) {
  constexpr int block_size = 32;
  const std::vector<int32_t> counts = {1, 0, 33, 64, 65, 190};
  const int experts = static_cast<int>(counts.size());
  std::vector<int32_t> expert_offsets = {0};
  for (int32_t count : counts)
    expert_offsets.push_back(expert_offsets.back() + count);
  const int rows = expert_offsets.back();
  const PackedMatrix matrix = make_matrix(experts, n, k, block_size, 37);

  const int src_rows = gather ? rows / 2 + 5 : rows;
  std::vector<int32_t> row_ids(rows);
  for (int row = 0; row < rows; ++row)
    row_ids[row] = gather ? (row * 13 + 7) % src_rows : row;
  std::vector<__half> input(static_cast<size_t>(src_rows) * k);
  for (int row = 0; row < src_rows; ++row)
    for (int col = 0; col < k; ++col)
      input[static_cast<size_t>(row) * k + col] =
          float_to_half(input_value(row + 5, col));

  std::vector<__half> expected(static_cast<size_t>(rows) * n);
  for (int expert = 0; expert < experts; ++expert) {
    for (int row = expert_offsets[expert]; row < expert_offsets[expert + 1];
         ++row) {
      const __half* a = input.data() + static_cast<size_t>(row_ids[row]) * k;
      for (int col = 0; col < n; ++col) {
        const size_t expert_col = static_cast<size_t>(expert) * n + col;
        float acc = 0.0f;
        for (int kk = 0; kk < k; ++kk) {
          const uint8_t packed =
              matrix.weights[expert_col * matrix.row_bytes + kk / 2];
          const float q = (kk & 1) ? static_cast<float>(packed >> 4)
                                   : static_cast<float>(packed & 0x0f);
          const float scale = half_to_float(
              matrix.scales[expert_col * matrix.k_blocks + kk / block_size]);
          acc += half_to_float(a[kk]) * (q - 8.0f) * scale;
        }
        if (use_bias) acc += half_to_float(matrix.bias[expert_col]);
        expected[static_cast<size_t>(row) * n + col] = float_to_half(acc);
      }
    }
  }

  const std::vector<TileClassSpec> classes = {{0, -1, 64}};
  DeviceBuffer<int32_t> d_tiles(tile_list_offsets(counts, classes).back());
  DeviceBuffer<int32_t> d_num_tiles(1);
  const std::string shape = "grouped64_N" + std::to_string(n) + "_K" +
                            std::to_string(k) +
                            (use_bias ? "_bias" : "") +
                            (gather ? "_gather" : "");
  int status = -1;
  Metrics metrics;
  if (build_row_tile_classes(stream, counts, classes, &d_tiles,
                             &d_num_tiles)) {
    DeviceBuffer<__half> d_input(input.size());
    DeviceBuffer<uint8_t> d_weights(matrix.weights.size());
    DeviceBuffer<__half> d_scales(matrix.scales.size());
    DeviceBuffer<__half> d_bias(matrix.bias.size());
    DeviceBuffer<int32_t> d_expert_offsets(expert_offsets.size());
    DeviceBuffer<int32_t> d_row_ids(row_ids.size());
    DeviceBuffer<__half> d_output(expected.size());
    upload(d_input, input);
    upload(d_weights, matrix.weights);
    upload(d_scales, matrix.scales);
    upload(d_bias, matrix.bias);
    upload(d_expert_offsets, expert_offsets);
    upload(d_row_ids, row_ids);
    status = hip_matmul_nbits_wmma_grouped64(
        reinterpret_cast<void*>(stream), d_input.get(),
        gather ? d_row_ids.get() : nullptr, d_weights.get(), d_scales.get(),
        use_bias ? d_bias.get() : nullptr, d_expert_offsets.get(),
        d_tiles.get(), d_num_tiles.get(), d_output.get(),
        class_capacity(counts, classes[0]), n, k, 4, block_size,
        sizeof(__half));
    if (status == static_cast<int>(hipSuccess)) {
      HIP_CHECK(hipStreamSynchronize(stream));
      std::vector<__half> actual(expected.size());
      HIP_CHECK(hipMemcpy(actual.data(), d_output.get(),
                          actual.size() * sizeof(__half),
                          hipMemcpyDeviceToHost));
      metrics = compare(actual, expected);
    }
  }
  const bool pass = metrics.finite && metrics.rel_l2 <= 5e-3;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << metrics.rel_l2
            << " status=" << status << " shape=" << shape << '\n';
  ResultRow result(shape, "fixed:tile=64 block_size=32");
  result.finish(metrics.rel_l2, pass);
  return pass;
}

// Rows with a SwiGLU row scale s > 1 hold v = fc2(act / s) without bias, so
// each contribution is s * v + b. b is large next to v so that applying it
// before the rescale, or scaling it with the row, is visible.
bool run_reduce_scaled_case(hipStream_t stream, int width) {
  constexpr int tokens = 6;
  constexpr int experts = 4;
  constexpr int top_k = 3;
  constexpr int pairs = tokens * top_k;
  ResultRow result("reduce_scaled_T" + std::to_string(tokens) + "_k" +
                       std::to_string(top_k) + "_W" + std::to_string(width),
                   "fixed");

  std::vector<int32_t> expert_indices(pairs);
  std::vector<__half> expert_weights(pairs);
  std::vector<int32_t> pair_to_sorted(pairs);
  std::vector<float> row_scale(pairs);
  for (int pair = 0; pair < pairs; ++pair) {
    const int token = pair / top_k;
    const int slot = pair % top_k;
    // Slot 2 of every third token names no expert.
    expert_indices[pair] = slot == 2 && token % 3 == 0
                               ? std::numeric_limits<int32_t>::max()
                               : (token + 2 * slot) % experts;
    expert_weights[pair] = float_to_half(0.25f + 0.125f * slot);
    pair_to_sorted[pair] = (pair * 7) % pairs;
    row_scale[pair] = static_cast<float>(1 << ((pair % 4) * 4));
  }
  std::vector<__half> sorted(static_cast<size_t>(pairs) * width);
  for (size_t i = 0; i < sorted.size(); ++i)
    sorted[i] = float_to_half(static_cast<float>(static_cast<int>(i % 29) - 14) /
                              32.0f);
  std::vector<__half> bias(static_cast<size_t>(experts) * width);
  for (size_t i = 0; i < bias.size(); ++i)
    bias[i] = float_to_half(static_cast<float>(static_cast<int>(i % 11) - 5) *
                            8.0f);

  std::vector<__half> expected(static_cast<size_t>(tokens) * width);
  for (int token = 0; token < tokens; ++token) {
    for (int col = 0; col < width; ++col) {
      uint32_t used = 0;
      __half acc = float_to_half(0.0f);
      for (int rank = 0; rank < top_k; ++rank) {
        int best_slot = -1;
        int32_t best = std::numeric_limits<int32_t>::max();
        for (int slot = 0; slot < top_k; ++slot) {
          const int32_t expert = expert_indices[token * top_k + slot];
          if ((used & (1u << slot)) == 0 && expert < best) {
            best = expert;
            best_slot = slot;
          }
        }
        if (best_slot < 0) break;
        used |= 1u << best_slot;
        const int pair = token * top_k + best_slot;
        const int row = pair_to_sorted[pair];
        const float value =
            row_scale[row] *
                half_to_float(sorted[static_cast<size_t>(row) * width + col]) +
            half_to_float(bias[static_cast<size_t>(best) * width + col]);
        acc = float_to_half(half_to_float(acc) +
                            half_to_float(expert_weights[pair]) * value);
      }
      expected[static_cast<size_t>(token) * width + col] = acc;
    }
  }

  DeviceBuffer<__half> d_sorted(sorted.size());
  DeviceBuffer<int32_t> d_pair_to_sorted(pairs);
  DeviceBuffer<int32_t> d_indices(pairs);
  DeviceBuffer<__half> d_weights(pairs);
  DeviceBuffer<float> d_scale(pairs);
  DeviceBuffer<__half> d_bias(bias.size());
  DeviceBuffer<__half> d_output(expected.size());
  upload(d_sorted, sorted);
  upload(d_pair_to_sorted, pair_to_sorted);
  upload(d_indices, expert_indices);
  upload(d_weights, expert_weights);
  upload(d_scale, row_scale);
  upload(d_bias, bias);
  const int status = hip_qmoe_reduce_sorted_pairs(
      reinterpret_cast<void*>(stream), d_sorted.get(), d_pair_to_sorted.get(),
      d_indices.get(), nullptr, d_weights.get(), d_scale.get(), d_bias.get(),
      d_output.get(), tokens, width, top_k, sizeof(__half));
  if (status != static_cast<int>(hipSuccess)) return false;
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<__half> got(expected.size());
  HIP_CHECK(hipMemcpy(got.data(), d_output.get(), got.size() * sizeof(__half),
                      hipMemcpyDeviceToHost));

  // The device may fuse the weighted add, so allow fp16 rounding ties. A bias
  // applied before the rescale is off by about s * b, far above this.
  const Metrics metrics = compare(got, expected);
  const bool pass = metrics.finite && metrics.rel_l2 <= 1e-3;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << metrics.rel_l2
            << " n=" << got.size() << " shape=reduce_scaled_W" << width
            << " maxAbs=" << metrics.max_abs << '\n';
  result.finish(metrics.rel_l2, pass);
  return pass;
}

// expert_indices rewritten to slot rows whose order differs from the expert
// ids, with order_ids holding the expert ids, must reduce bit for bit like the
// original ids.
bool run_reduce_order_ids_case(hipStream_t stream, int width) {
  constexpr int tokens = 6;
  constexpr int experts = 4;
  constexpr int slots = 7;
  constexpr int top_k = 3;
  constexpr int pairs = tokens * top_k;
  constexpr int32_t kSlotOf[experts] = {5, 2, 6, 0};
  constexpr int32_t kNone = std::numeric_limits<int32_t>::max();
  ResultRow result("reduce_order_ids_T" + std::to_string(tokens) + "_k" +
                       std::to_string(top_k) + "_W" + std::to_string(width),
                   "fixed");

  std::vector<int32_t> expert_indices(pairs);
  std::vector<int32_t> slot_indices(pairs);
  std::vector<__half> expert_weights(pairs);
  std::vector<int32_t> pair_to_sorted(pairs);
  std::vector<float> row_scale(pairs);
  for (int pair = 0; pair < pairs; ++pair) {
    const int token = pair / top_k;
    const int slot = pair % top_k;
    expert_indices[pair] =
        slot == 2 && token % 3 == 0 ? kNone : (token + 2 * slot) % experts;
    slot_indices[pair] = expert_indices[pair] == kNone
                             ? kNone
                             : kSlotOf[expert_indices[pair]];
    expert_weights[pair] = float_to_half(0.25f + 0.125f * slot);
    pair_to_sorted[pair] = (pair * 7) % pairs;
    row_scale[pair] = static_cast<float>(1 << ((pair % 4) * 4));
  }
  std::vector<__half> sorted(static_cast<size_t>(pairs) * width);
  for (size_t i = 0; i < sorted.size(); ++i)
    sorted[i] = float_to_half(static_cast<float>(static_cast<int>(i % 29) - 14) /
                              32.0f);
  std::vector<__half> bias(static_cast<size_t>(experts) * width);
  for (size_t i = 0; i < bias.size(); ++i)
    bias[i] = float_to_half(static_cast<float>(static_cast<int>(i % 11) - 5) *
                            8.0f);
  std::vector<__half> slot_bias(static_cast<size_t>(slots) * width,
                                float_to_half(0.0f));
  for (int e = 0; e < experts; ++e)
    std::copy(bias.begin() + static_cast<size_t>(e) * width,
              bias.begin() + static_cast<size_t>(e + 1) * width,
              slot_bias.begin() + static_cast<size_t>(kSlotOf[e]) * width);

  DeviceBuffer<__half> d_sorted(sorted.size());
  DeviceBuffer<int32_t> d_pair_to_sorted(pairs);
  DeviceBuffer<int32_t> d_experts(pairs);
  DeviceBuffer<int32_t> d_slots(pairs);
  DeviceBuffer<__half> d_weights(pairs);
  DeviceBuffer<float> d_scale(pairs);
  DeviceBuffer<__half> d_bias(bias.size());
  DeviceBuffer<__half> d_slot_bias(slot_bias.size());
  DeviceBuffer<__half> d_ref(static_cast<size_t>(tokens) * width);
  DeviceBuffer<__half> d_out(static_cast<size_t>(tokens) * width);
  upload(d_sorted, sorted);
  upload(d_pair_to_sorted, pair_to_sorted);
  upload(d_experts, expert_indices);
  upload(d_slots, slot_indices);
  upload(d_weights, expert_weights);
  upload(d_scale, row_scale);
  upload(d_bias, bias);
  upload(d_slot_bias, slot_bias);
  int status = hip_qmoe_reduce_sorted_pairs(
      reinterpret_cast<void*>(stream), d_sorted.get(), d_pair_to_sorted.get(),
      d_experts.get(), nullptr, d_weights.get(), d_scale.get(), d_bias.get(),
      d_ref.get(), tokens, width, top_k, sizeof(__half));
  if (status != static_cast<int>(hipSuccess)) return false;
  status = hip_qmoe_reduce_sorted_pairs(
      reinterpret_cast<void*>(stream), d_sorted.get(), d_pair_to_sorted.get(),
      d_slots.get(), d_experts.get(), d_weights.get(), d_scale.get(),
      d_slot_bias.get(), d_out.get(), tokens, width, top_k, sizeof(__half));
  if (status != static_cast<int>(hipSuccess)) return false;
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<__half> ref(static_cast<size_t>(tokens) * width);
  std::vector<__half> got(ref.size());
  HIP_CHECK(hipMemcpy(ref.data(), d_ref.get(), ref.size() * sizeof(__half),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got.data(), d_out.get(), got.size() * sizeof(__half),
                      hipMemcpyDeviceToHost));

  const bool pass =
      std::memcmp(ref.data(), got.data(), ref.size() * sizeof(__half)) == 0;
  const Metrics metrics = compare(got, ref);
  std::cout << (pass ? "PASS" : "FAIL") << " bitwise=" << (pass ? 1 : 0)
            << " relL2=" << metrics.rel_l2 << " n=" << got.size()
            << " shape=reduce_order_ids_W" << width << '\n';
  result.finish(metrics.rel_l2, pass);
  return pass;
}

bool run_pipeline_case(hipStream_t stream) {
  constexpr int tokens = 20;
  constexpr int experts = 5;
  constexpr int top_k = 2;
  constexpr int hidden = 32;
  constexpr int inter = 16;
  constexpr int fusion_inter = 2 * inter;
  constexpr int block_size = 32;
  constexpr int pairs = tokens * top_k;
  constexpr float alpha = 1.702f;
  constexpr float beta = 1.0f;
  constexpr float limit = 7.0f;
  ResultRow result("pipeline_T" + std::to_string(tokens) + "_E" +
                       std::to_string(experts) + "_k" + std::to_string(top_k) +
                       "_H" + std::to_string(hidden) + "_I" +
                       std::to_string(inter) + "_bs" +
                       std::to_string(block_size),
                   std::string("fixed:queue=") + expected_queue_policy().name +
                       " fc1=" + stage_policy_name(true) +
                       " fc2=" + stage_policy_name(false));

  std::vector<__half> input(static_cast<size_t>(tokens) * hidden);
  for (int token = 0; token < tokens; ++token) {
    for (int col = 0; col < hidden; ++col) {
      input[static_cast<size_t>(token) * hidden + col] =
          float_to_half(input_value(token + 3, col));
    }
  }

  std::vector<int32_t> expert_indices(pairs);
  std::vector<__half> expert_weights(pairs);
  for (int token = 0; token < tokens; ++token) {
    expert_indices[token * top_k] = 0;
    expert_indices[token * top_k + 1] = 1 + token % (experts - 1);
    expert_weights[token * top_k] = float_to_half(0.625f);
    expert_weights[token * top_k + 1] = float_to_half(0.375f);
  }

  std::vector<int32_t> expected_counts(experts, 0);
  for (int32_t expert : expert_indices) {
    ++expected_counts[expert];
  }
  std::vector<int32_t> expected_offsets(experts + 1, 0);
  for (int expert = 0; expert < experts; ++expert) {
    expected_offsets[expert + 1] =
        expected_offsets[expert] + expected_counts[expert];
  }
  std::vector<int32_t> expected_sorted_ids(pairs);
  std::vector<__half> expected_sorted_weights(pairs);
  std::vector<int32_t> expected_pair_to_sorted(pairs, -1);
  for (int expert = 0; expert < experts; ++expert) {
    int write = expected_offsets[expert];
    for (int pair = 0; pair < pairs; ++pair) {
      if (expert_indices[pair] == expert) {
        expected_sorted_ids[write] = pair / top_k;
        expected_sorted_weights[write] = expert_weights[pair];
        expected_pair_to_sorted[pair] = write++;
      }
    }
  }
  std::vector<int32_t> expected_groups;
  for (int expert = 0; expert < experts; ++expert) {
    for (int row = expected_offsets[expert]; row < expected_offsets[expert + 1];
         row += kMaxRowsPerGroup) {
      const int rows = std::min(kMaxRowsPerGroup,
                                expected_offsets[expert + 1] - row);
      expected_groups.push_back(expert);
      expected_groups.push_back(row);
      expected_groups.push_back(rows);
      expected_groups.push_back(0);
    }
  }

  const PackedMatrix fc1 =
      make_matrix(experts, fusion_inter, hidden, block_size, 1);
  const PackedMatrix fc2 = make_matrix(experts, hidden, inter, block_size, 9);

  std::vector<__half> reference_fc1(static_cast<size_t>(pairs) * fusion_inter);
  std::vector<__half> reference_act(static_cast<size_t>(pairs) * inter);
  std::vector<__half> reference_fc2(static_cast<size_t>(pairs) * hidden);
  for (int row = 0; row < pairs; ++row) {
    const int token = expected_sorted_ids[row];
    int expert = -1;
    for (int candidate = 0; candidate < experts; ++candidate) {
      if (row >= expected_offsets[candidate] &&
          row < expected_offsets[candidate + 1]) {
        expert = candidate;
        break;
      }
    }
    cpu_matrix_row(input.data() + static_cast<size_t>(token) * hidden, expert,
                   fc1,
                   reference_fc1.data() + static_cast<size_t>(row) * fusion_inter);
    for (int col = 0; col < inter; ++col) {
      const float gate = half_to_float(
          reference_fc1[static_cast<size_t>(row) * fusion_inter + 2 * col]);
      const float linear = half_to_float(
          reference_fc1[static_cast<size_t>(row) * fusion_inter + 2 * col + 1]);
      const float g = std::min(gate, limit);
      const float l = std::max(-limit, std::min(linear, limit));
      reference_act[static_cast<size_t>(row) * inter + col] =
          float_to_half(g * (1.0f / (1.0f + std::exp(-alpha * g))) *
                        (l + beta));
    }
    cpu_matrix_row(reference_act.data() + static_cast<size_t>(row) * inter,
                   expert, fc2,
                   reference_fc2.data() + static_cast<size_t>(row) * hidden);
  }

  std::vector<__half> expected_output(static_cast<size_t>(tokens) * hidden,
                                      float_to_half(0.0f));
  for (int token = 0; token < tokens; ++token) {
    for (int col = 0; col < hidden; ++col) {
      uint32_t used = 0;
      __half accumulator = float_to_half(0.0f);
      for (int rank = 0; rank < top_k; ++rank) {
        int best_slot = -1;
        int best_expert = std::numeric_limits<int>::max();
        for (int slot = 0; slot < top_k; ++slot) {
          if ((used & (1u << slot)) == 0 &&
              expert_indices[token * top_k + slot] < best_expert) {
            best_expert = expert_indices[token * top_k + slot];
            best_slot = slot;
          }
        }
        used |= 1u << best_slot;
        const int pair = token * top_k + best_slot;
        const int sorted_row = expected_pair_to_sorted[pair];
        accumulator = float_to_half(
            half_to_float(accumulator) + half_to_float(expert_weights[pair]) *
                half_to_float(reference_fc2[
                    static_cast<size_t>(sorted_row) * hidden + col]));
      }
      expected_output[static_cast<size_t>(token) * hidden + col] = accumulator;
    }
  }

  DeviceBuffer<__half> d_input(input.size());
  DeviceBuffer<int32_t> d_expert_indices(expert_indices.size());
  DeviceBuffer<__half> d_expert_weights(expert_weights.size());
  DeviceBuffer<int32_t> d_counts(experts);
  DeviceBuffer<int32_t> d_offsets(experts + 1);
  DeviceBuffer<int32_t> d_sorted_ids(pairs);
  DeviceBuffer<__half> d_sorted_weights(pairs);
  DeviceBuffer<int32_t> d_pair_to_sorted(pairs);
  DeviceBuffer<int32_t> d_groups(static_cast<size_t>(pairs) * 4);
  DeviceBuffer<int32_t> d_group_count(1);
  DeviceBuffer<uint32_t> d_fc1_queue(1);
  DeviceBuffer<uint32_t> d_fc2_queue(1);
  DeviceBuffer<uint8_t> d_fc1_weights(fc1.weights.size());
  DeviceBuffer<__half> d_fc1_scales(fc1.scales.size());
  DeviceBuffer<uint8_t> d_fc1_zero_points(fc1.zero_points.size());
  DeviceBuffer<__half> d_fc1_bias(fc1.bias.size());
  DeviceBuffer<uint8_t> d_fc2_weights(fc2.weights.size());
  DeviceBuffer<__half> d_fc2_scales(fc2.scales.size());
  DeviceBuffer<uint8_t> d_fc2_zero_points(fc2.zero_points.size());
  DeviceBuffer<__half> d_fc2_bias(fc2.bias.size());
  DeviceBuffer<__half> d_fc1_output(static_cast<size_t>(pairs) * fusion_inter);
  DeviceBuffer<__half> d_act(static_cast<size_t>(pairs) * inter);
  DeviceBuffer<float> d_row_scale(pairs);
  DeviceBuffer<__half> d_fc2_output(static_cast<size_t>(pairs) * hidden);
  DeviceBuffer<__half> d_output(static_cast<size_t>(tokens) * hidden);

  upload(d_input, input);
  upload(d_expert_indices, expert_indices);
  upload(d_expert_weights, expert_weights);
  upload(d_fc1_weights, fc1.weights);
  upload(d_fc1_scales, fc1.scales);
  upload(d_fc1_zero_points, fc1.zero_points);
  upload(d_fc1_bias, fc1.bias);
  upload(d_fc2_weights, fc2.weights);
  upload(d_fc2_scales, fc2.scales);
  upload(d_fc2_zero_points, fc2.zero_points);
  upload(d_fc2_bias, fc2.bias);

  std::vector<__half> first_output;
  bool deterministic = true;
  for (int repeat = 0; repeat < 20; ++repeat) {
    int status = hip_qmoe_bucket_tokens_ragged(
        reinterpret_cast<void*>(stream), d_expert_indices.get(),
        d_expert_weights.get(), d_counts.get(), d_offsets.get(),
        d_sorted_ids.get(), d_sorted_weights.get(), d_pair_to_sorted.get(),
        d_groups.get(), d_group_count.get(), d_fc1_queue.get(),
        d_fc2_queue.get(), tokens, experts, top_k, kMaxRowsPerGroup,
        sizeof(__half));
    if (status != static_cast<int>(hipSuccess)) return false;
    status = hip_qmoe_ragged_matmul_nbits(
        reinterpret_cast<void*>(stream), d_input.get(), d_sorted_ids.get(),
        d_groups.get(), d_group_count.get(), d_fc1_queue.get(),
        d_fc1_weights.get(), d_fc1_scales.get(), d_fc1_zero_points.get(),
        d_fc1_bias.get(), d_fc1_output.get(), pairs, experts, fusion_inter,
        hidden, 4, block_size, sizeof(__half));
    if (status != static_cast<int>(hipSuccess)) return false;
    status = hip_qmoe_swiglu(reinterpret_cast<void*>(stream), d_fc1_output.get(),
                             d_act.get(), d_row_scale.get(), pairs, inter,
                             alpha, beta, limit, sizeof(__half));
    if (status != static_cast<int>(hipSuccess)) return false;
    status = hip_qmoe_ragged_matmul_nbits(
        reinterpret_cast<void*>(stream), d_act.get(), nullptr, d_groups.get(),
        d_group_count.get(), d_fc2_queue.get(), d_fc2_weights.get(),
        d_fc2_scales.get(), d_fc2_zero_points.get(), /*bias=*/nullptr,
        d_fc2_output.get(), pairs, experts, hidden, inter, 4, block_size,
        sizeof(__half));
    if (status != static_cast<int>(hipSuccess)) return false;
    status = hip_qmoe_reduce_sorted_pairs(
        reinterpret_cast<void*>(stream), d_fc2_output.get(),
        d_pair_to_sorted.get(), d_expert_indices.get(), nullptr,
        d_expert_weights.get(),
        d_row_scale.get(), d_fc2_bias.get(), d_output.get(), tokens, hidden,
        top_k, sizeof(__half));
    if (status != static_cast<int>(hipSuccess)) return false;
    HIP_CHECK(hipStreamSynchronize(stream));

    std::vector<__half> current(static_cast<size_t>(tokens) * hidden);
    HIP_CHECK(hipMemcpy(current.data(), d_output.get(),
                        current.size() * sizeof(__half), hipMemcpyDeviceToHost));
    if (repeat == 0) {
      first_output = current;
    } else {
      deterministic =
          deterministic && std::memcmp(first_output.data(), current.data(),
                                       current.size() * sizeof(__half)) == 0;
    }
  }

  std::vector<int32_t> got_counts(experts);
  std::vector<int32_t> got_offsets(experts + 1);
  std::vector<int32_t> got_sorted_ids(pairs);
  std::vector<__half> got_sorted_weights(pairs);
  std::vector<int32_t> got_pair_to_sorted(pairs);
  std::vector<int32_t> got_groups(expected_groups.size());
  int32_t got_group_count = 0;
  uint32_t got_fc1_queue = 0;
  uint32_t got_fc2_queue = 0;
  HIP_CHECK(hipMemcpy(got_counts.data(), d_counts.get(),
                      got_counts.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got_offsets.data(), d_offsets.get(),
                      got_offsets.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got_sorted_ids.data(), d_sorted_ids.get(),
                      got_sorted_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got_sorted_weights.data(), d_sorted_weights.get(),
                      got_sorted_weights.size() * sizeof(__half),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got_pair_to_sorted.data(), d_pair_to_sorted.get(),
                      got_pair_to_sorted.size() * sizeof(int32_t),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&got_group_count, d_group_count.get(), sizeof(int32_t),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(got_groups.data(), d_groups.get(),
                      got_groups.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&got_fc1_queue, d_fc1_queue.get(), sizeof(uint32_t),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&got_fc2_queue, d_fc2_queue.get(), sizeof(uint32_t),
                      hipMemcpyDeviceToHost));

  const bool metadata_ok =
      got_counts == expected_counts && got_offsets == expected_offsets &&
      got_sorted_ids == expected_sorted_ids &&
      std::memcmp(got_sorted_weights.data(), expected_sorted_weights.data(),
                  pairs * sizeof(__half)) == 0 &&
      got_pair_to_sorted == expected_pair_to_sorted &&
      got_group_count == static_cast<int32_t>(expected_groups.size() / 4) &&
      got_groups == expected_groups;
  const QueuePolicyExpectation queue_policy = expected_queue_policy();
  // Atomic policies advance each independently reset queue in exact chunk
  // multiples. Grid-stride deliberately leaves both queue heads at zero.
  const auto queue_ok = [&queue_policy](uint32_t value) {
    return queue_policy.grid_stride
               ? value == 0
               : value > 0 && value % queue_policy.chunk == 0;
  };
  const bool queues_ok = queue_ok(got_fc1_queue) && queue_ok(got_fc2_queue);
  const Metrics metrics = compare(first_output, expected_output);
  const bool pass = metadata_ok && queues_ok && deterministic && metrics.finite &&
                    metrics.max_abs <= 0.05 && metrics.rel_l2 <= 0.01;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << metrics.rel_l2
            << " n=" << first_output.size() << " shape=pipeline"
            << " maxAbs=" << metrics.max_abs
            << " metadata=" << (metadata_ok ? "PASS" : "FAIL")
            << " deterministic=" << (deterministic ? "PASS" : "FAIL")
            << " queues=" << (queues_ok ? "PASS" : "FAIL")
            << " queue_policy=" << queue_policy.name
            << " fc1_queue_head=" << got_fc1_queue
            << " fc2_queue_head=" << got_fc2_queue
            << " launches=fc1:1,fc2:1\n";
  result.finish(metrics.rel_l2, pass);
  return pass;
}

struct Options {
  int coverage = 3;
  bool launcher_grid_only = false;
};

bool parse_options(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--coverage" && i + 1 < argc) {
      options->coverage = std::atoi(argv[++i]);
    } else if (argument == "--launcher-grid-only") {
      options->launcher_grid_only = true;
    } else {
      std::cerr << "usage: " << argv[0]
                << " [--coverage 1|2|3] [--launcher-grid-only]\n";
      return false;
    }
  }
  return options->coverage >= 1 && options->coverage <= 3;
}

} // namespace

static int runMain(int argc, char** argv) {
  hipdnn_ep_test::timing::printTimingMode();
  Options options;
  if (!parse_options(argc, argv, &options)) {
    return 2;
  }
  if (options.launcher_grid_only) {
    const bool pass = run_launcher_grid_case();
    std::cout << (pass ? "ALL PASS" : "SOME FAIL") << '\n';
    return pass ? 0 : 1;
  }
  const int coverage = options.coverage;

  int shape_count = 0;
  for (const Shape& shape : kShapes) {
    shape_count += shape.min_coverage <= coverage ? 1 : 0;
  }
  constexpr int category_count = 3 * 2 * 2 * 2;
  const int model_shape_cases = coverage == 3 ? 2 : 0;
  constexpr int adaptive_shape_cases =
      static_cast<int>(sizeof(kAdaptiveShapes) / sizeof(kAdaptiveShapes[0]));
  constexpr int descriptor_cases = 1;
  constexpr int task_policy_cases = 2;
  constexpr int launcher_cases = 1;
  constexpr int pipeline_cases = 1;
  constexpr int reduce_scaled_cases = 2;
  constexpr int reduce_order_ids_cases = 2;
  constexpr int grouped_partial_block_cases = 1;
  constexpr int grouped_cpw_cases = 8;
  constexpr int row_tile_class_cases = 1;
  constexpr int tiled_grouped_cases = 4;
  std::cout << "qmoe_ragged_mm coverage=" << coverage
            << " cases=" << shape_count * category_count + model_shape_cases +
                               adaptive_shape_cases + descriptor_cases +
                               task_policy_cases + launcher_cases +
                               pipeline_cases + reduce_scaled_cases +
                               reduce_order_ids_cases +
                               grouped_partial_block_cases + grouped_cpw_cases +
                               row_tile_class_cases + tiled_grouped_cases
            << '\n';

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  bool all_pass = true;
  all_pass = run_launcher_grid_case() && all_pass;
  all_pass = run_task_policy_case(/*fc1=*/true) && all_pass;
  all_pass = run_task_policy_case(/*fc1=*/false) && all_pass;
  for (const Shape& shape : kShapes) {
    if (shape.min_coverage > coverage) {
      continue;
    }
    for (Routing routing : {Routing::Balanced, Routing::EmptyExperts,
                            Routing::Skewed}) {
      for (bool gather : {false, true}) {
        for (bool use_bias : {false, true}) {
          for (bool use_zero_points : {false, true}) {
            all_pass = run_case(shape, routing, gather, use_bias,
                                use_zero_points, stream) &&
                       all_pass;
          }
        }
      }
    }
  }
  all_pass = run_bucket_descriptor_case(stream) && all_pass;
  for (const Shape& shape : kAdaptiveShapes) {
    all_pass = run_case(shape, Routing::Balanced,
                        /*gather=*/(shape.rows & 1) != 0,
                        /*use_bias=*/true, /*use_zero_points=*/true, stream) &&
               all_pass;
  }
  if (coverage == 3) {
    const Shape gpt_oss_fc1 =
        {"gpt_oss_20b_fc1", 2, 1, 5760, 2880, 32, 3};
    const Shape gpt_oss_fc2 =
        {"gpt_oss_20b_fc2", 2, 1, 2880, 2880, 32, 3};
    all_pass = run_case(gpt_oss_fc1, Routing::Balanced,
                        /*gather=*/true, /*use_bias=*/false,
                        /*use_zero_points=*/false, stream) &&
               all_pass;
    all_pass = run_case(gpt_oss_fc2, Routing::Balanced,
                        /*gather=*/false, /*use_bias=*/false,
                        /*use_zero_points=*/false, stream) &&
               all_pass;
  }
  all_pass = run_pipeline_case(stream) && all_pass;
  // 64 takes the 8-wide loads; 36 the scalar fallback.
  all_pass = run_reduce_scaled_case(stream, 64) && all_pass;
  all_pass = run_reduce_scaled_case(stream, 36) && all_pass;
  all_pass = run_reduce_order_ids_case(stream, 64) && all_pass;
  all_pass = run_reduce_order_ids_case(stream, 36) && all_pass;
  all_pass = run_grouped_partial_block_case(stream) && all_pass;
  // K=1024 is 2 waves of 16 chunks, K=3072 is 6; the K=3072 runs gather A.
  for (int cfg : {0, 6, 1, 7, 8})
    for (int k : {1024, 3072})
      all_pass = run_grouped_cpw_case(stream, cfg, k, k == 3072) && all_pass;
  all_pass = run_row_tile_classes_case(stream, false) && all_pass;
  all_pass = run_row_tile_classes_case(stream, true) && all_pass;
  all_pass =
      run_tiled_grouped_case(stream, 256, 640, 32, true, false) && all_pass;
  all_pass =
      run_tiled_grouped_case(stream, 192, 640, 64, false, true) && all_pass;
  all_pass = run_tiled_grouped_case(stream, 256, 96, 32, true, false) && all_pass;
  all_pass =
      run_tiled_grouped_case(stream, 128, 2560, 128, true, true) && all_pass;
  all_pass = run_grouped64_case(stream, 256, 512, true, false) && all_pass;
  all_pass = run_grouped64_case(stream, 192, 512, false, true) && all_pass;
  all_pass = run_grouped64_case(stream, 128, 2048, true, true) && all_pass;
  HIP_CHECK(hipStreamDestroy(stream));

  std::cout << (all_pass ? "ALL PASS" : "SOME FAIL") << '\n';
  return all_pass ? 0 : 1;
}

int main(int argc, char** argv) {
  try {
    return runMain(argc, argv);
  } catch (const std::exception& error) {
    std::cerr << "qmoe_ragged_mm: " << error.what() << '\n';
    return 1;
  }
}
