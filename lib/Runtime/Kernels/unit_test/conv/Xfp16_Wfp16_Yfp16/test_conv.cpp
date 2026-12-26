/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for hip_conv with fp16 input, weights, bias and output,
 * 2-D, against a CPU reference accumulated in double from the rounded inputs.
 *
 * The shapes walk the fp16 dispatch: every tile of the 3x3 window kernel
 * (conv_window3x3_kernel), full and ragged, its stride-2 instance, the shapes
 * its gate turns away (too few input channels, input channels not a multiple of
 * 16, too few output channels, a width that is not a multiple of 8, group 2, a
 * stride-2 width that is not a multiple of 8) and model layers. The 3x3 window
 * shapes get a split-K workspace, as under the EP, and
 * the kernel decides whether to split. Every shape runs with and without bias;
 * the 3x3 window shapes also run with tensors one element off a 16-byte
 * boundary, which that kernel's vector loads cannot take.
 *
 * The kernel each case ran is read back from hip_conv's own pick= diagnostic
 * (HIPDNN_EP_DEBUG) and checked against the one the shape is written for.
 * Every case that passes is timed with the shared UT timer on rotated copies
 * of its inputs. --n --cin --cout --h --w (with optional --k, --stride, --pad,
 * --group, --bias and --align) run one given case through the same check and
 * timer.
 */

#include "hip_custom_kernels.h"

#include "../../common/hip_adaptive_timing.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t error_ = (call);                                          \
    if (error_ != hipSuccess) {                                                \
      std::cerr << "HIP failure " << hipGetErrorString(error_) << " at "       \
                << __FILE__ << ':' << __LINE__ << '\n';                        \
      std::exit(2);                                                            \
    }                                                                          \
  } while (false)

constexpr const char *kLeaf = "conv/Xfp16_Wfp16_Yfp16";

constexpr int kGuardElements = 32;
// Below this many multiply-adds a call takes a few microseconds; on some HIP
// runtimes the event timer then returns non-positive elapsed times and the
// shared timer rejects the case. Smaller cases are checked but not timed.
constexpr int64_t kMinTimedMacs = int64_t(1) << 26;
// 0x7f7f is an fp16 NaN, so an output element left unwritten fails the check.
constexpr unsigned char kFillByte = 0x7f;
constexpr double kAtol = 2e-3, kRtol = 2e-3;

struct Shape {
  int64_t n, cin, cout, h, w, k, stride, pad, group;
  // The pick= hip_conv logs for aligned tensors; empty accepts any.
  const char *expect;
  int min_coverage;
};

constexpr Shape kShapes[] = {
    {2, 128, 128, 8, 8, 3, 1, 1, 1, "window3x3", 1},   // two images per 8x8 tile
    {1, 128, 128, 8, 8, 3, 1, 1, 1, "window3x3", 1},   // one image, an 8x8 tile of its own
    {2, 128, 64, 20, 8, 3, 1, 1, 1, "window3x3", 1},   // 8x8 tiles down the map, ragged last row
    {1, 128, 136, 24, 24, 3, 1, 1, 1, "window3x3", 1}, // 8x24 strips, ragged channel block
    {1, 128, 64, 20, 56, 3, 1, 1, 1, "window3x3", 1},  // 16x8 tiles, ragged rows
    {2, 128, 64, 8, 48, 3, 1, 1, 1, "window3x3", 1},   // 16x16 tile taller than the map
    {1, 128, 64, 20, 64, 3, 1, 1, 1, "window3x3", 1},  // ragged 8x32 strips
    {2, 160, 96, 40, 40, 3, 1, 1, 1, "window3x3", 1},  // 8x40 strips
    {1, 512, 136, 24, 24, 3, 1, 1, 1, "window3x3", 1}, // 8x24 strips with prefetch, one fragment row
    {1, 512, 128, 20, 56, 3, 1, 1, 1, "window3x3", 1}, // 16x8 tiles with prefetch
    {1, 512, 64, 8, 8, 3, 1, 1, 1, "window3x3", 1},   // one block: splits on any device
    {2, 592, 128, 8, 8, 3, 1, 1, 1, "window3x3", 1},   // split, two images, 37 x 16 channels: short last slice
    {1, 512, 128, 8, 8, 3, 1, 1, 1, "window3x3", 1},   // one image on an 8x8 tile, with prefetch
    {1, 512, 128, 16, 16, 3, 1, 1, 1, "window3x3", 1}, // split, one 16x16 tile, two fragment rows
    {1, 128, 256, 64, 48, 3, 1, 1, 1, "window3x3", 1}, // 128-row 16x16 tiles
    {1, 128, 256, 96, 32, 3, 1, 1, 1, "window3x3", 1}, // 128-row 8x32 strips
    {1, 128, 256, 96, 24, 3, 1, 1, 1, "window3x3", 1}, // 128-row 8x24 strips
    {1, 128, 128, 16, 16, 3, 2, 1, 1, "window3x3s2", 1},  // stride 2, one image on an 8x8 tile
    {2, 128, 64, 16, 16, 3, 2, 1, 1, "window3x3s2", 1},   // stride 2, two images per 8x8 tile
    {1, 512, 128, 32, 32, 3, 2, 1, 1, "window3x3s2", 1},  // stride 2, one image, with prefetch
    {2, 512, 128, 16, 16, 3, 2, 1, 1, "window3x3s2", 1},  // stride 2, two images, with prefetch
    {1, 512, 64, 16, 16, 3, 2, 1, 1, "window3x3s2", 1},   // stride 2, one block: splits on any device
    {1, 128, 64, 40, 24, 3, 2, 1, 1, "window3x3s2", 1},   // stride 2, ragged output rows and columns
    {3, 256, 200, 16, 16, 3, 2, 1, 1, "window3x3s2", 1},  // stride 2, odd batch, ragged channel block
    {1, 64, 64, 16, 16, 3, 1, 1, 1, "window", 1},      // too few input channels
    {1, 128, 96, 24, 8, 3, 1, 1, 1, "window3x3", 2},   // one image, three 8x8 tiles down the map
    {2, 128, 64, 4, 8, 3, 1, 1, 1, "window3x3", 2},    // map shorter than the 8x8 tile
    {3, 256, 200, 8, 8, 3, 1, 1, 1, "window3x3", 2},   // odd batch, ragged channel block
    {2, 256, 128, 16, 16, 3, 1, 1, 1, "window3x3", 2}, // one 16x16 tile
    {1, 128, 200, 16, 16, 3, 1, 1, 1, "window3x3", 2}, // 16x16, ragged channel block: too few blocks for prefetch
    {1, 128, 128, 12, 12, 3, 1, 1, 1, "window", 2},    // width not a multiple of 8
    {1, 136, 128, 16, 16, 3, 1, 1, 1, "window", 2},    // input channels not a multiple of 16
    {1, 128, 48, 16, 16, 3, 1, 1, 1, "window", 2},     // fewer than 64 output channels
    {1, 320, 4, 64, 64, 3, 1, 1, 1, "wmma", 2},        // SD UNet output conv, 320 -> 4
    {1, 256, 256, 16, 16, 3, 1, 1, 2, "window", 2},    // group 2
    {1, 128, 128, 12, 12, 3, 2, 1, 1, "wmma", 2},      // stride 2, width not a multiple of 8
    {1, 128, 128, 15, 16, 3, 2, 1, 1, "wmma", 2},      // stride 2, odd map height
    {1, 128, 128, 16, 16, 3, 2, 0, 1, "wmma", 2},      // stride 2, no padding
    {1, 64, 64, 16, 16, 3, 2, 1, 1, "wmma", 2},        // stride 2, too few input channels
    {1, 136, 128, 16, 16, 3, 2, 1, 1, "wmma", 2},      // stride 2, input channels not a multiple of 16
    {1, 128, 48, 16, 16, 3, 2, 1, 1, "wmma", 2},       // stride 2, fewer than 64 output channels
    {1, 256, 256, 16, 16, 3, 2, 1, 2, "wmma", 2},      // stride 2, group 2
    {2, 1280, 1280, 8, 8, 3, 1, 1, 1, "window3x3", 3}, // SD1.5 UNet 8x8
    {1, 1280, 1280, 8, 8, 3, 1, 1, 1, "window3x3", 3}, // sd-turbo UNet 8x8
    {1, 640, 640, 32, 32, 3, 1, 1, 1, "window3x3", 3}, // sd-turbo UNet 32x32
    {1, 640, 640, 48, 48, 3, 1, 1, 1, "window3x3", 3}, // SD UNet at 768, 48x48
    {1, 512, 64, 40, 40, 3, 1, 1, 1, "window3x3", 3},  // yolov5lu 40x40
    {1, 256, 256, 80, 80, 3, 1, 1, 1, "window3x3", 3}, // yolov5lu 80x80
    {2, 320, 320, 64, 64, 3, 2, 1, 1, "window3x3s2", 3},    // SD1.5 UNet downsample 64 -> 32
    {2, 640, 640, 32, 32, 3, 2, 1, 1, "window3x3s2", 3},    // SD1.5 UNet downsample 32 -> 16
    {2, 1280, 1280, 16, 16, 3, 2, 1, 1, "window3x3s2", 3},  // SD1.5 UNet downsample 16 -> 8
};

int64_t out_extent(int64_t in, int64_t k, int64_t stride, int64_t pad) {
  return (in + 2 * pad - k) / stride + 1;
}

class Rng {
public:
  explicit Rng(uint64_t seed) : state_(seed) {}
  uint64_t next() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  // Uniform in [-1, 1).
  double uniform() {
    return static_cast<double>(next() >> 11) * 0x1.0p-52 - 1.0;
  }

private:
  uint64_t state_;
};

class DeviceBytes {
public:
  explicit DeviceBytes(size_t bytes) : bytes_(bytes) {
    if (bytes_ != 0)
      HIP_CHECK(hipMalloc(&data_, bytes_));
  }
  ~DeviceBytes() {
    if (data_)
      (void)hipFree(data_);
  }
  DeviceBytes(const DeviceBytes &) = delete;
  DeviceBytes &operator=(const DeviceBytes &) = delete;
  char *get() { return static_cast<char *>(data_); }
  size_t size() const { return bytes_; }

private:
  void *data_ = nullptr;
  size_t bytes_ = 0;
};

// Shared UT timer. The timed launches read rotated copies of the inputs, so
// that each copy has left the caches by its next read; HIPDNN_KERNEL_UT_WARM=1
// times one copy back to back instead.
constexpr size_t kColdRotationBytes = size_t(256) << 20;
// Untimed reads before the timed launches, so that the copies' initial fill
// has left the caches.
constexpr size_t kColdSettleBytes = size_t(128) << 20;
constexpr int kColdMaxCopies = 4096;

bool warm_timing() {
  const char *v = std::getenv("HIPDNN_KERNEL_UT_WARM");
  return v && v[0] == '1';
}

// Copies of the buffers one launch reads. Copy 0 is the buffers themselves;
// the others share one allocation.
class ColdCopies {
public:
  struct Part {
    const void *src;
    size_t bytes;
  };

  explicit ColdCopies(std::initializer_list<Part> parts) : parts_(parts) {
    size_t stride = 0;
    for (const Part &p : parts_) {
      offsets_.push_back(stride);
      stride += (p.bytes + 255) & ~size_t(255);
      bytes_ += p.bytes;
    }
    if (warm_timing() || bytes_ == 0)
      return;
    count_ = 1 + static_cast<int>(std::min<size_t>(
                     kColdMaxCopies - 1,
                     (kColdRotationBytes + bytes_ - 1) / bytes_));
    stride_ = stride;
    if (hipMalloc(&slab_, stride_ * (count_ - 1)) != hipSuccess) {
      std::fprintf(stderr,
                   "cold-cache copies do not fit; timing on warm caches\n");
      slab_ = nullptr;
      count_ = 1;
      return;
    }
    for (size_t i = 0; i < parts_.size(); ++i)
      if (parts_[i].bytes)
        HIP_CHECK(hipMemcpy(part(1, i), parts_[i].src, parts_[i].bytes,
                            hipMemcpyDeviceToDevice));
    for (int filled = 1; filled < count_ - 1;) {
      const int more = std::min(filled, count_ - 1 - filled);
      HIP_CHECK(hipMemcpy(static_cast<char *>(slab_) + stride_ * filled, slab_,
                          stride_ * more, hipMemcpyDeviceToDevice));
      filled += more;
    }
  }
  ~ColdCopies() {
    if (slab_)
      (void)hipFree(slab_);
  }
  ColdCopies(const ColdCopies &) = delete;
  ColdCopies &operator=(const ColdCopies &) = delete;

  int count() const { return count_; }
  size_t bytes() const { return bytes_; }
  // Part `i` of copy `c`.
  char *part(int c, size_t i) const {
    if (c == 0 || parts_[i].bytes == 0)
      return static_cast<char *>(const_cast<void *>(parts_[i].src));
    return static_cast<char *>(slab_) + stride_ * (c - 1) + offsets_[i];
  }

private:
  std::vector<Part> parts_;
  std::vector<size_t> offsets_;
  size_t bytes_ = 0;
  size_t stride_ = 0;
  int count_ = 1;
  void *slab_ = nullptr;
};

// Holds the stream until the host sets *release, so that every timed launch is
// queued before the first one runs and the reading is the GPU's time rather
// than the host's submission rate. Gives up after about 0.25 s in case the
// queue cannot take all the launches.
__global__ void hold_stream_kernel(const volatile int *release) {
  for (int spin = 0; spin < (1 << 16) && *release == 0; ++spin)
    __builtin_amdgcn_s_sleep(127);
}

// Host-mapped release flag for hold_stream_kernel, or null if unavailable.
// Coherent, so the spinning kernel sees the host's write without a flush.
int *hold_release_flag() {
  static int *flag = [] {
    void *p = nullptr;
    return hipHostMalloc(&p, sizeof(int),
                         hipHostMallocMapped | hipHostMallocCoherent) ==
                   hipSuccess
               ? static_cast<int *>(p)
               : nullptr;
  }();
  return flag;
}

// Mean milliseconds of the complete op; launch(c) reads operand copy c.
template <class Launch>
double rotated_mean_ms(hipStream_t stream, const ColdCopies &copies,
                       Launch &&launch) {
  return hipdnn_ep_test::timing::adaptiveRotatedMeanMs(
      stream, copies, launch, hold_release_flag(),
      [&](const int *flag) { hold_stream_kernel<<<1, 1, 0, stream>>>(flag); },
      warm_timing(), kColdSettleBytes, "conv", "hip_conv");
}

struct CsvRow {
  std::string shape, config;
  double time_ms = 0.0;
  double rel_l2 = 0.0;
  std::string verdict;
};

class CsvWriter {
public:
  CsvWriter() {
    const char *path = std::getenv("HIPDNN_RESULTS_CSV");
    if (!path || !path[0])
      return;
    bool need_header = true;
    if (FILE *probe = std::fopen(path, "rb")) {
      std::fseek(probe, 0, SEEK_END);
      need_header = std::ftell(probe) == 0;
      std::fclose(probe);
    }
    f_ = std::fopen(path, "a");
    if (f_ && need_header) {
      std::fprintf(f_, "op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n");
      std::fflush(f_);
    }
  }
  ~CsvWriter() {
    if (f_)
      std::fclose(f_);
  }
  void write(const CsvRow &r) {
    hipdnn_ep_test::timing::emitCsvBinding(r.shape, r.config, r.verdict,
                                           r.rel_l2, r.time_ms);
    if (!f_)
      return;
    std::fprintf(f_, "%s,%s,%s,%s,%s,%s,%.6f,%.6e,%s\n",
                 env_or("HIPDNN_RESULTS_OP", "conv"),
                 env_or("HIPDNN_RESULTS_LEAF", "unknown"),
                 env_or("HIPDNN_RESULTS_ARCH", "unknown"),
                 env_or("HIPDNN_RESULTS_MODE", "unknown"), r.shape.c_str(),
                 r.config.c_str(), r.time_ms, r.rel_l2, r.verdict.c_str());
    std::fflush(f_);
  }

private:
  static const char *env_or(const char *name, const char *dflt) {
    const char *v = std::getenv(name);
    return (v && v[0]) ? v : dflt;
  }
  FILE *f_ = nullptr;
};

// One case's results.csv row, written when it goes out of scope so that a
// case returning early still reports FAIL.
struct ResultRow {
  CsvRow row;
  ResultRow(std::string shape, std::string config) {
    row.shape = std::move(shape);
    row.config = std::move(config);
    row.rel_l2 = std::numeric_limits<double>::infinity();
    row.verdict = "FAIL";
  }
  ResultRow(const ResultRow &) = delete;
  ResultRow &operator=(const ResultRow &) = delete;
  ~ResultRow() { CsvWriter().write(row); }
  void finish(double rel_l2, bool pass) {
    row.rel_l2 = rel_l2;
    row.verdict = pass ? "PASS" : "FAIL";
  }
};

// `name` in this executable's directory. The capture file must not follow the
// working directory: started anywhere but the leaf directory, a relative path
// names a folder that may not be there, freopen() fails and leaves stderr
// closed, and the next diagnostic ends the process.
std::string beside_exe(const std::string &name) {
  char *exe = nullptr;
  if (_get_pgmptr(&exe) != 0 || !exe)
    return name;
  const std::string path(exe);
  const size_t slash = path.find_last_of("\\/");
  return slash == std::string::npos ? name : path.substr(0, slash + 1) + name;
}

// hipdnn-kernel-ut.exe starts each leaf with stderr on the file it names in
// HIPDNN_KERNEL_UT_STDERR. The kernels log from custom_kernels_<arch>.dll,
// whose static CRT keeps the handle this process started with, so only that
// file sees them. Started any other way the leaf redirects its own stderr,
// which reaches the kernels only when they are linked in (the make build).
const char *controller_stderr() {
  const char *v = std::getenv("HIPDNN_KERNEL_UT_STDERR");
  return v && v[0] ? v : nullptr;
}

// Runs `fn` and returns the pick= of the last hip_conv diagnostic it printed,
// or an empty string when none reached this process.
std::string capture_pick(const std::function<void()> &fn) {
  const char *log_path = controller_stderr();
  const std::string path = log_path ? log_path : beside_exe("conv_pick.log");
  std::streamoff start = 0;
  std::fflush(stderr);
  if (log_path) {
    std::ifstream log(path, std::ios::binary | std::ios::ate);
    if (log)
      start = log.tellg();
  } else if (!std::freopen(path.c_str(), "w", stderr)) {
    std::freopen("CON", "w", stderr); // the failed freopen closed it
    fn();
    return {};
  }
  fn();
  std::fflush(stderr);
  if (!log_path)
    std::freopen("CON", "w", stderr);

  std::string pick;
  {
    // Scoped so the stream is closed before the remove below; Windows refuses
    // to delete a file that is still open.
    std::ifstream in(path, std::ios::binary);
    in.seekg(start);
    for (std::string line; std::getline(in, line);) {
      const size_t at = line.find("pick=");
      if (at == std::string::npos)
        continue;
      const size_t from = at + 5;
      const size_t to = line.find_first_of(" \r\n", from);
      pick = line.substr(from, to == std::string::npos ? std::string::npos
                                                       : to - from);
    }
  }
  if (!log_path)
    std::remove(path.c_str());
  return pick;
}

// Sends this process's own stderr to NUL while the timed launches print their
// diagnostics, when the leaf is not under the controller.
class QuietStderr {
public:
  QuietStderr() : active_(!controller_stderr()) {
    if (!active_)
      return;
    std::fflush(stderr);
    if (!std::freopen("NUL", "w", stderr)) {
      std::freopen("CON", "w", stderr);
      active_ = false;
    }
  }
  ~QuietStderr() {
    if (!active_)
      return;
    std::fflush(stderr);
    std::freopen("CON", "w", stderr);
  }
  QuietStderr(const QuietStderr &) = delete;
  QuietStderr &operator=(const QuietStderr &) = delete;

private:
  bool active_;
};

// Reference without bias from the values the kernel reads, accumulated in
// double, threaded over (image, output channel) planes.
std::vector<double> reference(const Shape &s, const std::vector<double> &x,
                              const std::vector<double> &w) {
  const int64_t oh = out_extent(s.h, s.k, s.stride, s.pad);
  const int64_t ow = out_extent(s.w, s.k, s.stride, s.pad);
  const int64_t cin_g = s.cin / s.group, cout_g = s.cout / s.group;
  std::vector<double> y(s.n * s.cout * oh * ow, 0.0);
  const int64_t planes = s.n * s.cout;
  auto work = [&](int64_t first, int64_t last) {
    for (int64_t plane = first; plane < last; ++plane) {
      const int64_t n = plane / s.cout, m = plane % s.cout;
      const int64_t c0 = (m / cout_g) * cin_g;
      double *out = &y[plane * oh * ow];
      for (int64_t c = 0; c < cin_g; ++c) {
        const double *in = &x[(n * s.cin + c0 + c) * s.h * s.w];
        for (int64_t kh = 0; kh < s.k; ++kh)
          for (int64_t kw = 0; kw < s.k; ++kw) {
            const double wv = w[((m * cin_g + c) * s.k + kh) * s.k + kw];
            for (int64_t r = 0; r < oh; ++r) {
              const int64_t ih = r * s.stride - s.pad + kh;
              if (ih < 0 || ih >= s.h)
                continue;
              for (int64_t q = 0; q < ow; ++q) {
                const int64_t iw = q * s.stride - s.pad + kw;
                if (iw >= 0 && iw < s.w)
                  out[r * ow + q] += wv * in[ih * s.w + iw];
              }
            }
          }
      }
    }
  };
  const int64_t threads = std::max<int64_t>(
      1, std::min<int64_t>(planes, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (int64_t t = 0; t < threads; ++t)
    pool.emplace_back(work, planes * t / threads, planes * (t + 1) / threads);
  for (std::thread &t : pool)
    t.join();
  return y;
}

std::string case_shape(const Shape &s, int with_bias, bool misaligned,
                       bool no_workspace) {
  char buffer[160];
  std::snprintf(buffer, sizeof(buffer),
                "N%lld_Ci%lld_Co%lld_H%lld_W%lld_k%lld_s%lld_p%lld_g%lld%s%s%s",
                static_cast<long long>(s.n), static_cast<long long>(s.cin),
                static_cast<long long>(s.cout), static_cast<long long>(s.h),
                static_cast<long long>(s.w), static_cast<long long>(s.k),
                static_cast<long long>(s.stride),
                static_cast<long long>(s.pad),
                static_cast<long long>(s.group), with_bias ? "" : "_nobias",
                misaligned ? "_misaligned" : "", no_workspace ? "_nows" : "");
  return buffer;
}

// Inputs and the bias-free reference of one shape, shared by its cases.
struct ShapeData {
  std::vector<__half> hx, hw, hb;
  std::vector<double> bias, want;
};

ShapeData make_data(const Shape &s, uint64_t seed) {
  ShapeData d;
  Rng rng(seed);
  const int64_t cin_g = s.cin / s.group;
  d.hx.resize(s.n * s.cin * s.h * s.w);
  d.hw.resize(s.cout * cin_g * s.k * s.k);
  d.hb.resize(s.cout);
  std::vector<double> x(d.hx.size()), w(d.hw.size());
  for (size_t i = 0; i < d.hx.size(); ++i) {
    d.hx[i] = __float2half(static_cast<float>(rng.uniform()));
    x[i] = __half2float(d.hx[i]);
  }
  // Scaled so the outputs stay near unit size at any contraction length.
  const double scale = 1.0 / std::sqrt(static_cast<double>(cin_g * s.k * s.k));
  for (size_t i = 0; i < d.hw.size(); ++i) {
    d.hw[i] = __float2half(static_cast<float>(scale * rng.uniform()));
    w[i] = __half2float(d.hw[i]);
  }
  d.bias.resize(s.cout);
  for (int64_t m = 0; m < s.cout; ++m) {
    d.hb[m] = __float2half(static_cast<float>(0.5 * rng.uniform()));
    d.bias[m] = __half2float(d.hb[m]);
  }
  d.want = reference(s, x, w);
  return d;
}

bool is_window3x3(const Shape &s) {
  return std::string(s.expect).rfind("window3x3", 0) == 0;
}

// hip_conv's split-K workspace for one case, grown on demand and reused across
// its launches. The 3x3 window shapes get one, as they do under the EP, and
// the kernel decides whether to split (run_shape adds one run without); every
// other shape gets none, so it keeps the pick it is written for whatever the
// device's CU count.
struct Workspace {
  std::unique_ptr<DeviceBytes> bytes;
  static void *get(void *ctx, size_t n) {
    auto &ws = static_cast<Workspace *>(ctx)->bytes;
    if (!ws || ws->size() < n)
      ws = std::make_unique<DeviceBytes>(n);
    return ws->get();
  }
};

int launch_conv(hipStream_t stream, const Shape &s, const void *x,
                const void *w, const void *bias, void *y, Workspace *ws) {
  const int64_t oh = out_extent(s.h, s.k, s.stride, s.pad);
  const int64_t ow = out_extent(s.w, s.k, s.stride, s.pad);
  return hip_conv(stream, x, w, bias, y, HIP_DTYPE_FLOAT16, 2, s.n, s.cin,
                  s.cout, s.h, s.w, 1, oh, ow, 1, s.k, s.k, 1, s.stride,
                  s.stride, 1, s.pad, s.pad, 0, 1, 1, 1, s.group,
                  ws ? &Workspace::get : nullptr, ws);
}

// The picks the cases logged, for the check that each 3x3 window path ran.
using Picks = std::vector<std::string>;

bool run_case(const Shape &s, const ShapeData &d, int with_bias,
              bool misaligned, bool with_workspace, hipStream_t stream,
              Picks *picks) {
  const int64_t oh = out_extent(s.h, s.k, s.stride, s.pad);
  const int64_t ow = out_extent(s.w, s.k, s.stride, s.pad);
  const int64_t elements = s.n * s.cout * oh * ow;
  const std::string name =
      case_shape(s, with_bias, misaligned, is_window3x3(s) && !with_workspace);
  hipdnn_ep_test::timing::CaseScope timing_case(kLeaf, name, "hip_conv");
  ResultRow result(name, "unlogged");

  // Misaligned tensors start one element past a 256-byte boundary.
  const size_t skew = misaligned ? sizeof(__half) : 0;
  const size_t x_bytes = d.hx.size() * sizeof(__half);
  const size_t w_bytes = d.hw.size() * sizeof(__half);
  const size_t b_bytes = d.hb.size() * sizeof(__half);
  const size_t y_bytes = elements * sizeof(__half);
  const size_t guard_bytes = kGuardElements * sizeof(__half);
  DeviceBytes d_x(x_bytes + skew), d_w(w_bytes + skew), d_b(b_bytes);
  DeviceBytes d_y(y_bytes + 2 * guard_bytes);
  char *x_ptr = d_x.get() + skew;
  char *w_ptr = d_w.get() + skew;
  char *y_ptr = d_y.get() + guard_bytes;
  const void *b_ptr = with_bias ? d_b.get() : nullptr;
  HIP_CHECK(hipMemcpy(x_ptr, d.hx.data(), x_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(w_ptr, d.hw.data(), w_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_b.get(), d.hb.data(), b_bytes, hipMemcpyHostToDevice));

  Workspace workspace;
  Workspace *ws = with_workspace ? &workspace : nullptr;
  int status = 0;
  auto launch = [&]() {
    HIP_CHECK(hipMemset(d_y.get(), kFillByte, d_y.size()));
    status = launch_conv(stream, s, x_ptr, w_ptr, b_ptr, y_ptr, ws);
    HIP_CHECK(hipStreamSynchronize(stream));
  };
  auto download = [&](std::vector<unsigned char> &out) {
    out.resize(d_y.size());
    HIP_CHECK(hipMemcpy(out.data(), d_y.get(), out.size(),
                        hipMemcpyDeviceToHost));
  };

  const std::string pick = capture_pick(launch);
  if (!pick.empty())
    result.row.config = "fixed:" + pick;
  if (picks && !pick.empty() &&
      std::find(picks->begin(), picks->end(), pick) == picks->end())
    picks->push_back(pick);
  if (status != 0) {
    std::cout << "FAIL launch status=" << status << " shape=" << name << '\n';
    return false;
  }
  std::vector<unsigned char> first, second;
  download(first);
  launch();
  download(second);
  const bool deterministic = status == 0 && first == second;

  // The 3x3 window kernel needs 16-byte aligned input and weights; turned
  // away, a 3x3 unit-stride shape goes to the general window kernel and a
  // stride-2 one to the im2col WMMA tile.
  const std::string expect = !misaligned        ? s.expect
                             : !is_window3x3(s) ? ""
                             : s.stride == 2    ? "wmma"
                                                : "window";
  // Given a workspace, a 3x3 window shape splits or not by its grid against
  // the device (CU count and the kernel's VGPRs), so either pick passes.
  const bool split_ok = with_workspace && is_window3x3(s);
  // Under the controller the diagnostic always reaches its stderr file, so a
  // missing pick there means the case did not prove which kernel ran.
  const bool pick_ok = expect.empty() || pick == expect ||
                       (split_ok && pick == expect + "+splitk") ||
                       (pick.empty() && !controller_stderr());

  bool guards_ok = true;
  for (size_t i = 0; i < guard_bytes; ++i)
    guards_ok = guards_ok && first[i] == kFillByte &&
                first[guard_bytes + y_bytes + i] == kFillByte;

  std::vector<__half> got(elements);
  std::memcpy(got.data(), first.data() + guard_bytes, y_bytes);
  const int64_t plane = oh * ow;
  int64_t bad = 0, first_bad = -1;
  double max_abs = 0.0, err_sq = 0.0, ref_sq = 0.0, first_want = 0.0;
  for (int64_t i = 0; i < elements; ++i) {
    const double want =
        d.want[i] + (with_bias ? d.bias[(i / plane) % s.cout] : 0.0);
    const double g = __half2float(got[i]);
    const double diff = std::isfinite(g)
                            ? std::abs(g - want)
                            : std::numeric_limits<double>::infinity();
    if (!(diff <= kAtol + kRtol * std::abs(want)) && bad++ == 0) {
      first_bad = i;
      first_want = want;
    }
    max_abs = std::max(max_abs, diff);
    err_sq += diff * diff;
    ref_sq += want * want;
  }
  const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));
  const bool pass = bad == 0 && guards_ok && deterministic && pick_ok;

  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << rel_l2
            << " maxAbs=" << max_abs << " shape=" << name
            << " pick=" << (pick.empty() ? "unlogged" : pick) << " bad=" << bad
            << " guards=" << (guards_ok ? "ok" : "BAD")
            << " deterministic=" << (deterministic ? "yes" : "NO");
  if (!pick_ok)
    std::cout << " expected-pick=" << expect;
  if (first_bad >= 0)
    std::cout << " first=" << first_bad << " got="
              << __half2float(got[first_bad]) << " want=" << first_want;
  std::cout << '\n';
  result.finish(rel_l2, pass);
  // Timed after the check, so the timed launches never feed the comparison.
  // The copies keep the skew of a misaligned case.
  const int64_t macs = elements * (s.cin / s.group) * s.k * s.k;
  if (pass && macs >= kMinTimedMacs) {
    ColdCopies copies({{d_x.get(), x_bytes + skew},
                       {d_w.get(), w_bytes + skew},
                       {d_b.get(), b_bytes}});
    QuietStderr quiet;
    result.row.time_ms = rotated_mean_ms(stream, copies, [&](int copy) {
      return launch_conv(stream, s, copies.part(copy, 0) + skew,
                         copies.part(copy, 1) + skew,
                         with_bias ? copies.part(copy, 2) : nullptr, y_ptr, ws);
    });
  }
  return pass;
}

// The categorical cases of one shape: bias on and off, and for the shapes
// written for the 3x3 window kernel misaligned tensors and one run without a
// workspace. Small grids split whenever they have one, so that run is what
// keeps every tile's unsplit kernel tested on any device.
bool run_shape(const Shape &s, uint64_t seed, hipStream_t stream,
               Picks *picks) {
  const ShapeData d = make_data(s, seed);
  const bool ws = is_window3x3(s);
  bool ok = true;
  for (int with_bias : {1, 0})
    ok = run_case(s, d, with_bias, false, ws, stream, picks) && ok;
  if (ws) {
    ok = run_case(s, d, 1, true, ws, stream, picks) && ok;
    ok = run_case(s, d, 1, false, false, stream, picks) && ok;
  }
  return ok;
}

int cases_of(const Shape &s) { return is_window3x3(s) ? 4 : 2; }

// Each 3x3 window path ran at least once, split and unsplit, as hip_conv
// reports. Without this a rule that never splits would pass every case on the
// unsplit kernel. Skipped when no pick reached the leaf.
bool run_path_coverage(const Picks &picks) {
  if (picks.empty())
    return true;
  bool ok = true;
  for (const char *path : {"window3x3", "window3x3+splitk", "window3x3s2",
                           "window3x3s2+splitk"}) {
    const bool ran = std::find(picks.begin(), picks.end(), path) != picks.end();
    std::cout << (ran ? "PASS" : "FAIL") << " path " << path
              << (ran ? " ran" : " did not run") << '\n';
    ok = ok && ran;
  }
  return ok;
}

struct Options {
  int coverage = 3;
  // One explicit case (make test_custom): --n --cin --cout --h --w.
  bool custom = false;
  Shape shape = {0, 0, 0, 0, 0, 3, 1, 1, 1, "", 1};
  int with_bias = 1;
  bool misaligned = false;
};

void usage(const char *exe) {
  std::cerr << "usage: " << exe << " [--coverage 1|2|3]\n"
            << "       " << exe
            << " --n N --cin CIN --cout COUT --h H --w W [--k K] [--stride S]"
               " [--pad P] [--group G] [--bias 0|1]"
               " [--align aligned|misaligned]\n";
}

// Returns false on an unknown, repeated, incomplete or unsupported argument.
bool parse_options(int argc, char **argv, Options *o) {
  std::vector<std::string> seen;
  Shape &s = o->shape;
  int64_t *dims[] = {&s.n, &s.cin, &s.cout, &s.h, &s.w,
                     &s.k, &s.stride, &s.pad, &s.group};
  const char *dim_flags[] = {"--n", "--cin", "--cout", "--h", "--w",
                             "--k", "--stride", "--pad", "--group"};
  constexpr int kDims = 9, kRequired = 5;
  bool have_dim[kDims] = {};
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (std::find(seen.begin(), seen.end(), argument) != seen.end())
      return false;
    seen.push_back(argument);
    if (i + 1 >= argc)
      return false;
    const std::string value = argv[++i];
    bool matched = false;
    for (int d = 0; d < kDims; ++d)
      if (argument == dim_flags[d]) {
        char *end = nullptr;
        *dims[d] = std::strtoll(value.c_str(), &end, 10);
        if (end == value.c_str() || *end != '\0')
          return false;
        have_dim[d] = matched = o->custom = true;
      }
    if (matched)
      continue;
    if (argument == "--coverage") {
      o->coverage = std::atoi(value.c_str());
    } else if (argument == "--bias") {
      if (value != "0" && value != "1")
        return false;
      o->with_bias = value == "1";
      o->custom = true;
    } else if (argument == "--align") {
      if (value != "aligned" && value != "misaligned")
        return false;
      o->misaligned = value == "misaligned";
      o->custom = true;
    } else {
      return false;
    }
  }
  if (o->coverage < 1 || o->coverage > 3)
    return false;
  if (!o->custom)
    return true;
  for (int d = 0; d < kRequired; ++d)
    if (!have_dim[d])
      return false;
  return s.n >= 1 && s.cin >= 1 && s.cout >= 1 && s.h >= 1 && s.w >= 1 &&
         s.k >= 1 && s.stride >= 1 && s.pad >= 0 && s.group >= 1 &&
         s.cin % s.group == 0 && s.cout % s.group == 0 &&
         s.h + 2 * s.pad >= s.k && s.w + 2 * s.pad >= s.k;
}

} // namespace

int main(int argc, char **argv) try {
  Options options;
  if (!parse_options(argc, argv, &options)) {
    usage(argv[0]);
    return 2;
  }
  // hip_conv reads this once, on its first call, so it is set before any.
  _putenv_s("HIPDNN_EP_DEBUG", "1");
  const int coverage = options.coverage;
  std::cout << "conv fp16 coverage=" << coverage << '\n';
  hipdnn_ep_test::timing::printTimingMode();

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  if (options.custom) {
    const ShapeData d = make_data(options.shape, 1);
    const bool pass = run_case(options.shape, d, options.with_bias,
                               options.misaligned, true, stream, nullptr);
    HIP_CHECK(hipStreamDestroy(stream));
    std::cout << (pass ? "ALL PASS" : "SOME FAIL") << '\n';
    return pass ? 0 : 1;
  }
  int shapes = 0, cases = 0;
  for (const Shape &shape : kShapes)
    if (shape.min_coverage <= coverage) {
      ++shapes;
      cases += cases_of(shape);
    }
  std::cout << "coverage=" << coverage << " -> running " << shapes
            << " shape(s), " << cases << " conv cases\n";
  bool all_pass = true;
  uint64_t seed = 0;
  Picks picks;
  for (const Shape &shape : kShapes) {
    ++seed;
    if (shape.min_coverage > coverage)
      continue;
    all_pass = run_shape(shape, seed, stream, &picks) && all_pass;
  }
  all_pass = run_path_coverage(picks) && all_pass;
  HIP_CHECK(hipStreamDestroy(stream));

  std::cout << (all_pass ? "ALL PASS" : "SOME FAIL") << '\n';
  return all_pass ? 0 : 1;
} catch (const std::exception &error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 2;
}
