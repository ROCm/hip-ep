/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// On-device numeric test of a Loom-compiled packed matmul through the core
// launcher (lib/Loom/Runtime/packed_matmul.cpp). Driven by
// loom_device_numerics.py. Plain main.
//
//   test-loom-packed-device device
//     Prints the current device's processor and physical CU count; exits 77
//     when there is no HIP device.
//   test-loom-packed-device grid <image.bin> <grid.so> <m>...
//     Without a GPU: for each M, the dispatch the launcher would select
//     (exactly one with a nonzero grid): "<m> <x> <y> <z> <entry>" when its
//     grid is within HIP's launch limits, "<m> over" when it is not. Exits 2
//     when the grid function refuses M or does not select exactly one dispatch.
//   test-loom-packed-device run <image.bin> <grid.so> <encoding> <storage>
//                           <n> <k> <m>...
//     Launches the image with the grid function from grid.so on random
//     weights and activations at each M, and compares every output with a
//     float64 reference that rounds operands to F16, as the arithmetic
//     f16_operands_f32_accumulate_reassoc permits.
//   test-loom-packed-device run-files <image.bin> <grid.so> <storage> <n>
//                           <k> <directory> <m>...
//     The same with inputs prepared elsewhere (loom_device_numerics.py
//     --gguf-reference): weights.bin, and for each M a_<m>.f32 (activations,
//     already F16 values), ref_<m>.f64 (reference) and bound_<m>.f64 (the
//     per-output bound before F16 output rounding).
//   test-loom-packed-device time-files <image.bin> <grid.so> <storage> <n>
//                           <k> <directory> <warmups> <samples> <cold bytes>
//                           <m>...
//     Checks each M as run-files does, then times it: the weights rotate
//     through device copies totalling at least <cold bytes> (so each launch
//     reads them from memory), <warmups> launches bring the clocks up
//     (<count>:<seconds> runs at least <count> launches and keeps launching
//     in batches until the warm-up's time, measured with HIP events from its
//     first launch, reaches <seconds>; each M prints the count it ran and
//     the measured seconds), and
//     each of <samples> launches is timed with HIP events on the stream.
//     The rotation continues across the M values, so no M starts on a copy
//     the previous M left in the cache. Prints one JSON line per M, with
//     the bytes one launch reads (weights, activations) and writes (output)
//     and the measurement protocol version.
//     The event time includes the host work of each launch (the grid function,
//     kernel argument packing and launch latency); for kernel time, trace the
//     run with rocprofv3: each M idles 250 ms before its launches so its
//     dispatches form one segment of 1 + <warmups> + <samples> launches,
//     with the warm-up count printed for that M.
//   test-loom-packed-device protocol
//     Without a GPU: prints {"protocol": <version>}, the version of the time
//     modes' measurement protocol. The tuning sweep refuses a runner that
//     reports another version than its own (Schedules/sweep/config.py).
//   test-loom-packed-device pci
//     Prints the PCI bus id of the device the run and time modes use (HIP
//     device 0), so a comparison can time the same GPU through another API;
//     exits 77 when there is no HIP device. The time modes also report it
//     with each M.
//   test-loom-packed-device predict <image.bin> <grid.so> <m>...
//     Without a GPU, as grid: one JSON line per M with the selected entry,
//     its dispatch index, grid (workgroups), workgroup size and a hash of
//     its code object (FNV-1a 64), or an error (more or fewer than one
//     dispatch, or a grid over the launch limits; exits 1). The tuning sweep
//     (lib/Loom/Ops/MatmulPacked/Schedules/sweep) predicts every timed launch
//     with it.
//   test-loom-packed-device time-sampled <image.bin> <grid.so> <storage> <n>
//                           <k> <directory> <tag> <warmups> <samples>
//                           <cold bytes> <m>...
//     time-files for shapes whose full float64 reference is too large: per M
//     the inputs are <directory>/weights.bin, a_<m>.f32 (F16 values) and
//     idx_<m>.i64 (flat output indices to keep). The first launch's output is
//     scanned for NaN or Inf (a hit fails that M), and its values at the kept
//     indices go to <directory>/y_<m>.<tag>.f32 for the caller's float64
//     check. Then timing as time-files.

#include "PackedDeviceProfile.h"
#include "packed_matmul_image.h"
#include "packed_matmul_test_runtime.h"

#include <hip/hip_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

#define HIP_OK(call)                                                           \
  do {                                                                         \
    if ((call) != hipSuccess) {                                                \
      std::fprintf(stderr, "HIP error at %s:%d\n", __FILE__, __LINE__);        \
      std::exit(2);                                                            \
    }                                                                          \
  } while (0)

using GridFunction = int32_t(const int64_t *, size_t, uint64_t *, size_t);

/// The block encodings the reference decodes, as GGML stores them.
enum class Encoding { Q4_0, Q8_0, Q4_K };

struct Layout {
  int64_t blockBytes, blockElements;
};

bool lookupEncoding(const std::string &name, Encoding &encoding,
                    Layout &layout) {
  if (name == "q4_0") {
    encoding = Encoding::Q4_0;
    layout = {18, 32};
  } else if (name == "q8_0") {
    encoding = Encoding::Q8_0;
    layout = {34, 32};
  } else if (name == "q4_K") {
    encoding = Encoding::Q4_K;
    layout = {144, 256};
  } else {
    return false;
  }
  return true;
}

double toF16(double value) {
  return static_cast<double>(static_cast<_Float16>(value));
}

double readF16(const uint8_t *bytes) {
  _Float16 value;
  std::memcpy(&value, bytes, sizeof(value));
  return static_cast<double>(value);
}

void writeF16(uint8_t *bytes, double value) {
  _Float16 half = static_cast<_Float16>(value);
  std::memcpy(bytes, &half, sizeof(half));
}

/// Random blocks with small F16 scales, so outputs stay well inside the F16
/// range; every other byte is random.
std::vector<uint8_t> randomWeights(Encoding encoding, const Layout &layout,
                                   int64_t n, int64_t k, std::mt19937 &random) {
  std::vector<uint8_t> weights(n * (k / layout.blockElements) *
                               layout.blockBytes);
  std::uniform_real_distribution<float> scale(0.0005f, 0.005f);
  std::uniform_int_distribution<int> byte(0, 255);
  for (auto &value : weights)
    value = static_cast<uint8_t>(byte(random));
  for (size_t block = 0; block < weights.size(); block += layout.blockBytes) {
    if (encoding == Encoding::Q4_K) {
      writeF16(&weights[block], scale(random));     // d
      writeF16(&weights[block + 2], scale(random)); // dmin
    } else {
      writeF16(&weights[block], 10 * scale(random));
    }
  }
  return weights;
}

/// GGML's 6-bit scale and minimum of Q4_K sub-block |j|.
void q4KScaleMin(int j, const uint8_t *q, int &scale, int &minimum) {
  if (j < 4) {
    scale = q[j] & 63;
    minimum = q[j + 4] & 63;
  } else {
    scale = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    minimum = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

/// Row-major [N][K] decoded weights, each rounded to F16, and the magnitude
/// of the terms that form each one (for the error bound).
void decode(Encoding encoding, const Layout &layout,
            const std::vector<uint8_t> &weights, int64_t n, int64_t k,
            std::vector<double> &decoded, std::vector<double> &magnitude) {
  decoded.assign(n * k, 0);
  magnitude.assign(n * k, 0);
  const int64_t blocks = k / layout.blockElements;
  for (int64_t row = 0; row < n; ++row) {
    for (int64_t block = 0; block < blocks; ++block) {
      const uint8_t *bytes =
          &weights[(row * blocks + block) * layout.blockBytes];
      const int64_t first = row * k + block * layout.blockElements;
      double *out = &decoded[first], *size = &magnitude[first];
      if (encoding == Encoding::Q4_K) {
        const double d = readF16(bytes), dmin = readF16(bytes + 2);
        const uint8_t *scales = bytes + 4, *qs = bytes + 16;
        for (int group = 0; group < 4; ++group) {
          for (int half = 0; half < 2; ++half) {
            int scale, minimum;
            q4KScaleMin(2 * group + half, scales, scale, minimum);
            for (int l = 0; l < 32; ++l) {
              int q = half ? qs[32 * group + l] >> 4 : qs[32 * group + l] & 15;
              double product = d * scale * q, offset = dmin * minimum;
              out[64 * group + 32 * half + l] = toF16(product - offset);
              size[64 * group + 32 * half + l] = product + offset;
            }
          }
        }
        continue;
      }
      const double d = readF16(bytes);
      for (int i = 0; i < 32; ++i) {
        int q = encoding == Encoding::Q4_0
                    ? (i < 16 ? bytes[2 + i] & 15 : bytes[2 + i - 16] >> 4) - 8
                    : static_cast<int8_t>(bytes[2 + i]);
        out[i] = toF16(d * q);
        size[i] = std::fabs(d * q);
      }
    }
  }
}

/// Bytes after each output that a launch must leave unchanged.
constexpr size_t kGuardBytes = 1 << 16;
constexpr uint8_t kGuardByte = 0xa5;

/// The image and grid function of one compiled projection.
struct Compiled {
  std::vector<uint64_t> image; // 8-byte aligned; the launcher reads in place
  int64_t bytes = 0;
  GridFunction *grid = nullptr;
};

bool loadCompiled(const char *imagePath, const char *gridPath,
                  Compiled &compiled) {
  std::ifstream in(imagePath, std::ios::binary);
  std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)),
                           std::istreambuf_iterator<char>());
  compiled.image.resize((raw.size() + 7) / 8);
  std::memcpy(compiled.image.data(), raw.data(), raw.size());
  compiled.bytes = static_cast<int64_t>(raw.size());
  // The grid library stays loaded until the process exits.
#ifdef _WIN32
  // The host's manifest makes argv UTF-8 (utf8-code-page.manifest).
  std::wstring widePath(
      MultiByteToWideChar(CP_UTF8, 0, gridPath, -1, nullptr, 0), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, gridPath, -1, widePath.data(),
                      static_cast<int>(widePath.size()));
  HMODULE library = LoadLibraryW(widePath.c_str());
  compiled.grid = library ? reinterpret_cast<GridFunction *>(
                                GetProcAddress(library, "packed_grid"))
                          : nullptr;
#else
  void *library = dlopen(gridPath, RTLD_NOW | RTLD_LOCAL);
  compiled.grid =
      library ? reinterpret_cast<GridFunction *>(dlsym(library, "packed_grid"))
              : nullptr;
#endif
  return !raw.empty() && compiled.grid;
}

/// Launches the image at M rows through wrap_packed_matmul on the test
/// stream; returns the output bytes, or nothing when the launch fails.
std::optional<std::vector<uint8_t>>
launch(RuntimeState *state, int32_t slot, const Compiled &compiled,
       const std::vector<uint8_t> &activation,
       const std::vector<uint8_t> &weights, int64_t m, int64_t n,
       size_t element) {
  void *da, *dw, *dy;
  HIP_OK(hipMalloc(&da, activation.size()));
  HIP_OK(hipMalloc(&dw, weights.size()));
  // Guard bytes after the output catch writes past its last row.
  const size_t outputBytes = m * n * element;
  HIP_OK(hipMalloc(&dy, outputBytes + kGuardBytes));
  HIP_OK(hipMemcpy(da, activation.data(), activation.size(),
                   hipMemcpyHostToDevice));
  HIP_OK(hipMemcpy(dw, weights.data(), weights.size(), hipMemcpyHostToDevice));
  HIP_OK(hipMemset(dy, 0xff, outputBytes));
  HIP_OK(hipMemset(static_cast<uint8_t *>(dy) + outputBytes, kGuardByte,
                   kGuardBytes));
  hipdnn_ep_op_state_construct_packed_matmul(state, slot);
  int32_t status = wrap_packed_matmul(
      state, slot, compiled.image.data(), compiled.bytes,
      reinterpret_cast<void *>(compiled.grid), da, dw, dy, m, m);
  HIP_OK(hipStreamSynchronize(packed_test::stream));
  std::vector<uint8_t> y(outputBytes + kGuardBytes);
  HIP_OK(hipMemcpy(y.data(), dy, y.size(), hipMemcpyDeviceToHost));
  const bool guardIntact =
      std::all_of(y.begin() + outputBytes, y.end(),
                  [](uint8_t byte) { return byte == kGuardByte; });
  y.resize(outputBytes);
  HIP_OK(hipFree(da));
  HIP_OK(hipFree(dw));
  HIP_OK(hipFree(dy));
  if (status != 0 || packed_test::errorFlag != 0) {
    std::fprintf(stderr, "FAIL: M=%lld launch status %d\n",
                 static_cast<long long>(m), status);
    return std::nullopt;
  }
  if (!guardIntact) {
    std::fprintf(stderr, "FAIL: M=%lld wrote past the output\n",
                 static_cast<long long>(m));
    return std::nullopt;
  }
  return y;
}

/// Activations as stored: F16 or F32 values of |values| (already F16).
std::vector<uint8_t> storeActivations(const std::vector<double> &values,
                                      bool f16) {
  std::vector<uint8_t> bytes(values.size() * (f16 ? 2 : 4));
  for (size_t i = 0; i < values.size(); ++i) {
    if (f16) {
      _Float16 h = static_cast<_Float16>(values[i]);
      std::memcpy(&bytes[i * 2], &h, 2);
    } else {
      float f = static_cast<float>(values[i]);
      std::memcpy(&bytes[i * 4], &f, 4);
    }
  }
  return bytes;
}

/// Compares every output with |reference| within |bound| (before output
/// rounding), prints one line, and returns whether all are within it.
bool compare(const std::vector<uint8_t> &y,
             const std::vector<double> &reference,
             const std::vector<double> &bound, bool f16, const char *label,
             int64_t n, int64_t k, int64_t m) {
  double worst = 0;
  int64_t wrong = 0;
  for (size_t i = 0; i < reference.size(); ++i) {
    double got;
    if (f16) {
      _Float16 h;
      std::memcpy(&h, &y[i * 2], 2);
      got = static_cast<double>(h);
    } else {
      float f;
      std::memcpy(&f, &y[i * 4], 4);
      got = f;
    }
    // F16 output adds one rounding.
    double tolerance =
        bound[i] + 1e-6 + (f16 ? std::ldexp(std::fabs(reference[i]), -10) : 0);
    double error = std::fabs(got - reference[i]);
    if (!(error <= tolerance))
      ++wrong;
    worst = std::fmax(worst, error / tolerance);
  }
  std::printf("%s N=%lld K=%lld M=%lld: worst error %.3f of bound%s\n", label,
              static_cast<long long>(n), static_cast<long long>(k),
              static_cast<long long>(m), worst, wrong ? " FAIL" : "");
  return wrong == 0;
}

/// <warmups> of the time modes: a launch count, optionally followed by
/// ":<seconds>", the least time the warm-up keeps the GPU busy. A fixed count
/// of a short kernel lasts a few milliseconds, too short for the card's clocks
/// to settle, so one process can sample another clock state than the next.
struct WarmUp {
  int launches = 0;
  double seconds = 0;
};

/// The version of the time modes' measurement protocol. `protocol` prints it
/// and every timed M reports it, so the tuning sweep can refuse a runner built
/// from other sources (Schedules/sweep/config.py, MEASUREMENT_PROTOCOL).
/// Version 2: the warm-up runs until its measured time reaches the floor of
/// <count>:<seconds>, and each M reports the launches and seconds it ran.
constexpr int measurementProtocol = 2;

bool parseWarmUp(const std::string &text, WarmUp &warmUp) {
  // Each field must be a complete number: "200:x", "abc" or "200:" are
  // rejected rather than read as 200:0 or 0 launches.
  const size_t colon = text.find(':');
  const std::string count = text.substr(0, colon);
  char *end = nullptr;
  errno = 0;
  const long launches = std::strtol(count.c_str(), &end, 10);
  if (count.empty() || *end != '\0' || errno == ERANGE || launches < 0 ||
      launches > std::numeric_limits<int>::max())
    return false;
  double seconds = 0;
  if (colon != std::string::npos) {
    const std::string floor = text.substr(colon + 1);
    errno = 0;
    seconds = std::strtod(floor.c_str(), &end);
    if (floor.empty() || *end != '\0' || errno == ERANGE ||
        !std::isfinite(seconds) || seconds < 0)
      return false;
  }
  warmUp.launches = static_cast<int>(launches);
  warmUp.seconds = seconds;
  return true;
}

/// The warm-up one M ran: its launch count and its time, measured with HIP
/// events from before the first launch to after the last.
struct WarmUpRun {
  int launches = 0;
  double seconds = 0;
};

/// Runs the warm-up launches (|launch| takes the launch index): at least
/// warmUp.launches, and in batches until the time measured with |start| and
/// |stop| reaches warmUp.seconds. The first batch of a timed warm-up has
/// probeLaunches launches; each later batch is sized from the time per launch
/// measured so far. While the clocks ramp, that estimate runs long and a
/// batch falls short of the floor, so the loop measures again rather than
/// trusting it. maximumLaunches caps the warm-up (the sweep's
/// WARMUP_LAUNCH_CAP, Schedules/sweep/config.py).
template <typename Launch>
WarmUpRun warmUpLaunches(const WarmUp &warmUp, Launch &&launch, int32_t &status,
                         hipEvent_t start, hipEvent_t stop) {
  constexpr int probeLaunches = 20;
  constexpr int maximumLaunches = 1000000;
  WarmUpRun done;
  int batch = warmUp.seconds > 0 ? probeLaunches : warmUp.launches;
  HIP_OK(hipEventRecord(start, packed_test::stream));
  while (true) {
    for (int i = 0; i < batch; ++i)
      status |= launch(done.launches++);
    HIP_OK(hipEventRecord(stop, packed_test::stream));
    HIP_OK(hipEventSynchronize(stop));
    float ms = 0;
    HIP_OK(hipEventElapsedTime(&ms, start, stop));
    done.seconds = ms / 1000.0;
    const bool countReached = done.launches >= warmUp.launches;
    if ((countReached && done.seconds >= warmUp.seconds) ||
        done.launches >= maximumLaunches)
      return done;
    const double perLaunch =
        std::max(done.seconds / std::max(done.launches, 1), 1e-9);
    const double forTime =
        std::ceil(std::max(warmUp.seconds - done.seconds, 0.0) / perLaunch);
    const double forCount = warmUp.launches - done.launches;
    const double needed = std::max({forTime, forCount, 1.0});
    batch = static_cast<int>(
        std::min<double>(needed, maximumLaunches - done.launches));
  }
}

/// The PCI bus id of HIP device 0 (domain:bus:device.function), or an empty
/// string when the runtime does not report one.
std::string pciBusId() {
  char id[32] = {};
  if (hipDeviceGetPCIBusId(id, sizeof(id), 0) != hipSuccess)
    return "";
  return id;
}

template <typename T> std::vector<T> readValues(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  std::vector<char> raw((std::istreambuf_iterator<char>(in)),
                        std::istreambuf_iterator<char>());
  std::vector<T> values(raw.size() / sizeof(T));
  std::memcpy(values.data(), raw.data(), values.size() * sizeof(T));
  return values;
}

int run(char **argv, int argc) {
  Compiled compiled;
  Encoding encoding;
  Layout layout;
  if (!loadCompiled(argv[2], argv[3], compiled) ||
      !lookupEncoding(argv[4], encoding, layout)) {
    std::fprintf(stderr, "cannot load the image, grid or encoding\n");
    return 2;
  }
  const bool f16 = std::string(argv[5]) == "f16";
  const int64_t n = std::atoll(argv[6]), k = std::atoll(argv[7]);
  const std::string label = std::string(argv[4]) + " " + argv[5];

  HIP_OK(hipSetDevice(0));
  HIP_OK(hipStreamCreate(&packed_test::stream));
  auto *state = static_cast<RuntimeState *>(calloc(1, sizeof(RuntimeState)));
  std::mt19937 random(1234);
  std::uniform_real_distribution<float> value(-1.0f, 1.0f);
  int failures = 0;
  for (int arg = 8; arg < argc; ++arg) {
    const int64_t m = std::atoll(argv[arg]);
    auto weights = randomWeights(encoding, layout, n, k, random);
    std::vector<double> decoded, weightMagnitude;
    decode(encoding, layout, weights, n, k, decoded, weightMagnitude);
    std::vector<double> activation(m * k);
    for (auto &a : activation)
      a = toF16(value(random));
    auto y = launch(state, arg, compiled, storeActivations(activation, f16),
                    weights, m, n, f16 ? 2 : 4);
    if (!y) {
      ++failures;
      continue;
    }
    // Bound: rounding a decoded weight to F16, or applying the scales after
    // the block's integer dot product, moves each product by at most 2^-11 of
    // the magnitude of its terms; the bound allows 2^-10, twice that. F32
    // accumulation adds far less. A wrong decode, or a missed or repeated
    // block, row or column, is far outside.
    std::vector<double> reference(m * n), bound(m * n);
    for (int64_t row = 0; row < m; ++row) {
      for (int64_t col = 0; col < n; ++col) {
        double sum = 0, magnitude = 0;
        for (int64_t i = 0; i < k; ++i) {
          sum += activation[row * k + i] * decoded[col * k + i];
          magnitude +=
              std::fabs(activation[row * k + i]) * weightMagnitude[col * k + i];
        }
        reference[row * n + col] = sum;
        bound[row * n + col] = std::ldexp(magnitude, -10);
      }
    }
    failures += !compare(*y, reference, bound, f16, label.c_str(), n, k, m);
  }
  packed_test::releaseSlots();
  free(state);
  HIP_OK(hipStreamDestroy(packed_test::stream));
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

int runFiles(char **argv, int argc) {
  Compiled compiled;
  if (!loadCompiled(argv[2], argv[3], compiled)) {
    std::fprintf(stderr, "cannot load the image or grid\n");
    return 2;
  }
  const bool f16 = std::string(argv[4]) == "f16";
  const int64_t n = std::atoll(argv[5]), k = std::atoll(argv[6]);
  const std::string directory = argv[7];
  const std::string label = directory.substr(directory.rfind('/') + 1);
  auto weights = readValues<uint8_t>(directory + "/weights.bin");

  HIP_OK(hipSetDevice(0));
  HIP_OK(hipStreamCreate(&packed_test::stream));
  auto *state = static_cast<RuntimeState *>(calloc(1, sizeof(RuntimeState)));
  int failures = 0;
  for (int arg = 8; arg < argc; ++arg) {
    const int64_t m = std::atoll(argv[arg]);
    const std::string suffix = "_" + std::string(argv[arg]);
    auto activationF32 = readValues<float>(directory + "/a" + suffix + ".f32");
    auto reference = readValues<double>(directory + "/ref" + suffix + ".f64");
    auto bound = readValues<double>(directory + "/bound" + suffix + ".f64");
    if (weights.empty() || activationF32.size() != size_t(m * k) ||
        reference.size() != size_t(m * n) || bound.size() != reference.size()) {
      std::fprintf(stderr, "FAIL: %s M=%lld: missing or short inputs\n",
                   label.c_str(), static_cast<long long>(m));
      ++failures;
      continue;
    }
    std::vector<double> activation(activationF32.begin(), activationF32.end());
    auto y = launch(state, arg, compiled, storeActivations(activation, f16),
                    weights, m, n, f16 ? 2 : 4);
    if (!y) {
      ++failures;
      continue;
    }
    failures += !compare(*y, reference, bound, f16, label.c_str(), n, k, m);
  }
  packed_test::releaseSlots();
  free(state);
  HIP_OK(hipStreamDestroy(packed_test::stream));
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

int timeFiles(char **argv, int argc) {
  Compiled compiled;
  if (!loadCompiled(argv[2], argv[3], compiled)) {
    std::fprintf(stderr, "cannot load the image or grid\n");
    return 2;
  }
  const bool f16 = std::string(argv[4]) == "f16";
  const size_t element = f16 ? 2 : 4;
  const int64_t n = std::atoll(argv[5]), k = std::atoll(argv[6]);
  const std::string directory = argv[7];
  WarmUp warmUp;
  const bool warmUpParsed = parseWarmUp(argv[8], warmUp);
  const int samples = std::atoi(argv[9]);
  const int64_t coldBytes = std::atoll(argv[10]);
  const std::string label = directory.substr(directory.rfind('/') + 1);
  auto weights = readValues<uint8_t>(directory + "/weights.bin");
  if (weights.empty() || samples <= 0 || !warmUpParsed) {
    std::fprintf(stderr, "missing weights or bad counts\n");
    return 2;
  }

  HIP_OK(hipSetDevice(0));
  const std::string pciBus = pciBusId();
  HIP_OK(hipStreamCreate(&packed_test::stream));
  auto *state = static_cast<RuntimeState *>(calloc(1, sizeof(RuntimeState)));
  // Copies of the weights, so consecutive launches read different memory.
  const int64_t copies = std::max<int64_t>(
      1, std::min<int64_t>(4096, coldBytes / int64_t(weights.size()) + 1));
  std::vector<void *> deviceWeights(copies);
  for (void *&copy : deviceWeights) {
    HIP_OK(hipMalloc(&copy, weights.size()));
    HIP_OK(
        hipMemcpy(copy, weights.data(), weights.size(), hipMemcpyHostToDevice));
  }
  hipEvent_t start, stop;
  HIP_OK(hipEventCreate(&start));
  HIP_OK(hipEventCreate(&stop));
  int failures = 0;
  // The next weight copy to launch on, carried from one M to the next.
  int64_t nextCopy = 0;
  for (int arg = 11; arg < argc; ++arg) {
    const int64_t m = std::atoll(argv[arg]);
    const std::string suffix = "_" + std::string(argv[arg]);
    auto activationF32 = readValues<float>(directory + "/a" + suffix + ".f32");
    auto reference = readValues<double>(directory + "/ref" + suffix + ".f64");
    auto bound = readValues<double>(directory + "/bound" + suffix + ".f64");
    if (activationF32.size() != size_t(m * k) ||
        reference.size() != size_t(m * n) || bound.size() != reference.size()) {
      std::fprintf(stderr, "FAIL: %s M=%lld: missing or short inputs\n",
                   label.c_str(), static_cast<long long>(m));
      ++failures;
      continue;
    }
    std::vector<double> activation(activationF32.begin(), activationF32.end());
    auto a = storeActivations(activation, f16);
    // An idle gap separates this M's dispatches in a kernel trace.
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    auto y = launch(state, arg, compiled, a, weights, m, n, element);
    if (!y || !compare(*y, reference, bound, f16, label.c_str(), n, k, m)) {
      ++failures;
      continue;
    }
    void *da, *dy;
    HIP_OK(hipMalloc(&da, a.size()));
    HIP_OK(hipMalloc(&dy, m * n * element));
    HIP_OK(hipMemcpy(da, a.data(), a.size(), hipMemcpyHostToDevice));
    auto run = [&](int64_t i) {
      return wrap_packed_matmul(
          state, arg, compiled.image.data(), compiled.bytes,
          reinterpret_cast<void *>(compiled.grid), da,
          deviceWeights[(nextCopy + i) % copies], dy, m, m);
    };
    int32_t status = 0;
    const WarmUpRun warmUpRun =
        warmUpLaunches(warmUp, run, status, start, stop);
    const int warmups = warmUpRun.launches;
    std::vector<double> times;
    for (int i = 0; i < samples; ++i) {
      HIP_OK(hipEventRecord(start, packed_test::stream));
      status |= run(warmups + i);
      HIP_OK(hipEventRecord(stop, packed_test::stream));
      HIP_OK(hipEventSynchronize(stop));
      float ms = 0;
      HIP_OK(hipEventElapsedTime(&ms, start, stop));
      times.push_back(1000.0 * ms);
    }
    const int64_t firstCopy = nextCopy % copies;
    nextCopy += warmups + samples;
    HIP_OK(hipFree(da));
    HIP_OK(hipFree(dy));
    if (status != 0 || packed_test::errorFlag != 0) {
      std::fprintf(stderr, "FAIL: %s M=%lld: timed launch failed\n",
                   label.c_str(), static_cast<long long>(m));
      ++failures;
      continue;
    }
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    std::printf("{\"case\": \"%s\", \"m\": %lld, \"median_us\": %.3f, "
                "\"samples_us\": [",
                label.c_str(), static_cast<long long>(m),
                sorted[sorted.size() / 2]);
    for (size_t i = 0; i < times.size(); ++i)
      std::printf("%s%.3f", i ? ", " : "", times[i]);
    std::printf("], \"protocol\": %d, \"warmups\": %d, \"warmup_seconds\": "
                "%.4f, \"warmup_floor_seconds\": %.4f, \"samples\": %d, "
                "\"weight_copies\": %lld, "
                "\"first_copy\": %lld, \"weight_bytes\": %lld, "
                "\"activation_bytes\": %lld, \"output_bytes\": %lld, "
                "\"pci_bus_id\": \"%s\", "
                "\"timing\": \"hip-events-including-host-launch\"}\n",
                measurementProtocol, warmups, warmUpRun.seconds, warmUp.seconds,
                samples, static_cast<long long>(copies),
                static_cast<long long>(firstCopy),
                static_cast<long long>(weights.size()),
                static_cast<long long>(a.size()),
                static_cast<long long>(m * n * element), pciBus.c_str());
  }
  for (void *copy : deviceWeights)
    HIP_OK(hipFree(copy));
  HIP_OK(hipEventDestroy(start));
  HIP_OK(hipEventDestroy(stop));
  packed_test::releaseSlots();
  free(state);
  HIP_OK(hipStreamDestroy(packed_test::stream));
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

/// Outputs that are NaN or Inf.
int64_t countNonFinite(const std::vector<uint8_t> &y, size_t element) {
  int64_t count = 0;
  for (size_t i = 0; i + element <= y.size(); i += element) {
    double value;
    if (element == 2) {
      value = readF16(&y[i]);
    } else {
      float f;
      std::memcpy(&f, &y[i], sizeof(f));
      value = f;
    }
    count += !std::isfinite(value);
  }
  return count;
}

int timeSampled(char **argv, int argc) {
  Compiled compiled;
  if (!loadCompiled(argv[2], argv[3], compiled)) {
    std::fprintf(stderr, "cannot load the image or grid\n");
    return 2;
  }
  const bool f16 = std::string(argv[4]) == "f16";
  const size_t element = f16 ? 2 : 4;
  const int64_t n = std::atoll(argv[5]), k = std::atoll(argv[6]);
  const std::string directory = argv[7], tag = argv[8];
  WarmUp warmUp;
  const bool warmUpParsed = parseWarmUp(argv[9], warmUp);
  const int samples = std::atoi(argv[10]);
  const int64_t coldBytes = std::atoll(argv[11]);
  auto weights = readValues<uint8_t>(directory + "/weights.bin");
  if (weights.empty() || samples <= 0 || !warmUpParsed) {
    std::fprintf(stderr, "missing weights or bad counts\n");
    return 2;
  }
  HIP_OK(hipSetDevice(0));
  const std::string pciBus = pciBusId();
  HIP_OK(hipStreamCreate(&packed_test::stream));
  auto *state = static_cast<RuntimeState *>(calloc(1, sizeof(RuntimeState)));
  const int64_t copies = std::max<int64_t>(
      1, std::min<int64_t>(4096, coldBytes / int64_t(weights.size()) + 1));
  std::vector<void *> deviceWeights(copies);
  for (void *&copy : deviceWeights) {
    HIP_OK(hipMalloc(&copy, weights.size()));
    HIP_OK(
        hipMemcpy(copy, weights.data(), weights.size(), hipMemcpyHostToDevice));
  }
  hipEvent_t start, stop;
  HIP_OK(hipEventCreate(&start));
  HIP_OK(hipEventCreate(&stop));
  int failures = 0;
  // The rotation continues across Ms, so every launch of a shape reads a
  // different copy than the one before it.
  int64_t next = 0;
  for (int arg = 12; arg < argc; ++arg) {
    const int64_t m = std::atoll(argv[arg]);
    const std::string suffix = "_" + std::string(argv[arg]);
    auto activationF32 = readValues<float>(directory + "/a" + suffix + ".f32");
    auto indices = readValues<int64_t>(directory + "/idx" + suffix + ".i64");
    if (activationF32.size() != size_t(m * k) || indices.empty()) {
      std::fprintf(stderr, "FAIL: M=%lld: missing or short inputs\n",
                   static_cast<long long>(m));
      ++failures;
      continue;
    }
    std::vector<double> activation(activationF32.begin(), activationF32.end());
    auto a = storeActivations(activation, f16);
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    auto y = launch(state, arg, compiled, a, weights, m, n, element);
    if (!y) {
      ++failures;
      continue;
    }
    const int64_t nonFinite = countNonFinite(*y, element);
    if (nonFinite != 0) {
      std::printf("{\"m\": %lld, \"protocol\": %d, \"nonfinite\": %lld, "
                  "\"error\": \"non-finite output\"}\n",
                  static_cast<long long>(m), measurementProtocol,
                  static_cast<long long>(nonFinite));
      std::fflush(stdout);
      ++failures;
      continue;
    }
    std::vector<float> kept;
    for (int64_t index : indices) {
      if (index < 0 || index >= m * n) {
        std::fprintf(stderr, "FAIL: M=%lld: sample index out of range\n",
                     static_cast<long long>(m));
        return 2;
      }
      const uint8_t *at = &(*y)[index * element];
      if (f16) {
        kept.push_back(static_cast<float>(readF16(at)));
      } else {
        float value;
        std::memcpy(&value, at, sizeof(value));
        kept.push_back(value);
      }
    }
    {
      std::ofstream out(directory + "/y" + suffix + "." + tag + ".f32",
                        std::ios::binary);
      out.write(reinterpret_cast<const char *>(kept.data()),
                kept.size() * sizeof(float));
    }
    y.reset();
    void *da, *dy;
    HIP_OK(hipMalloc(&da, a.size()));
    HIP_OK(hipMalloc(&dy, m * n * element));
    HIP_OK(hipMemcpy(da, a.data(), a.size(), hipMemcpyHostToDevice));
    auto run = [&]() {
      return wrap_packed_matmul(state, arg, compiled.image.data(),
                                compiled.bytes,
                                reinterpret_cast<void *>(compiled.grid), da,
                                deviceWeights[next++ % copies], dy, m, m);
    };
    int32_t status = 0;
    const WarmUpRun warmUpRun = warmUpLaunches(
        warmUp, [&](int) { return run(); }, status, start, stop);
    const int warmups = warmUpRun.launches;
    std::vector<double> times;
    for (int i = 0; i < samples; ++i) {
      HIP_OK(hipEventRecord(start, packed_test::stream));
      status |= run();
      HIP_OK(hipEventRecord(stop, packed_test::stream));
      HIP_OK(hipEventSynchronize(stop));
      float ms = 0;
      HIP_OK(hipEventElapsedTime(&ms, start, stop));
      times.push_back(1000.0 * ms);
    }
    HIP_OK(hipFree(da));
    HIP_OK(hipFree(dy));
    if (status != 0 || packed_test::errorFlag != 0) {
      std::fprintf(stderr, "FAIL: M=%lld: timed launch failed\n",
                   static_cast<long long>(m));
      ++failures;
      continue;
    }
    std::vector<double> sorted = times;
    std::sort(sorted.begin(), sorted.end());
    std::printf("{\"m\": %lld, \"median_us\": %.3f, \"samples_us\": [",
                static_cast<long long>(m), sorted[sorted.size() / 2]);
    for (size_t i = 0; i < times.size(); ++i)
      std::printf("%s%.3f", i ? ", " : "", times[i]);
    std::printf("], \"protocol\": %d, \"warmups\": %d, \"warmup_seconds\": "
                "%.4f, \"warmup_floor_seconds\": %.4f, \"samples\": %d, "
                "\"weight_copies\": %lld, \"kept\": %zu, \"nonfinite\": 0, "
                "\"pci_bus_id\": \"%s\"}\n",
                measurementProtocol, warmups, warmUpRun.seconds, warmUp.seconds,
                samples, static_cast<long long>(copies), kept.size(),
                pciBus.c_str());
    std::fflush(stdout);
  }
  for (void *copy : deviceWeights)
    HIP_OK(hipFree(copy));
  HIP_OK(hipEventDestroy(start));
  HIP_OK(hipEventDestroy(stop));
  packed_test::releaseSlots();
  free(state);
  HIP_OK(hipStreamDestroy(packed_test::stream));
  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

/// The dispatch the launcher selects at M (packed_matmul.cpp): the only one
/// whose grid tuple is nonzero. Returns its index, or -1 with |problem| set.
template <typename Image>
int selectDispatch(const Image *image, const std::vector<uint64_t> &results,
                   int64_t m, std::string &problem) {
  int selected = -1;
  for (unsigned i = 0; i < image->dispatches()->size(); ++i) {
    const uint64_t *tuple =
        results.data() + image->dispatches()->Get(i)->grid_result();
    if (!tuple[0] || !tuple[1] || !tuple[2])
      continue;
    if (selected >= 0) {
      problem = "M=" + std::to_string(m) + " selects two dispatches";
      return -1;
    }
    selected = static_cast<int>(i);
  }
  if (selected < 0)
    problem = "M=" + std::to_string(m) + " selects no dispatch";
  return selected;
}

/// The launcher's selection at each M (packed_matmul.cpp), on the CPU.
int selectGrids(char **argv, int argc) {
  Compiled compiled;
  if (!loadCompiled(argv[2], argv[3], compiled)) {
    std::fprintf(stderr, "cannot load the image or grid function\n");
    return 2;
  }
  const auto *image =
      hip::packed::verifyImage(compiled.image.data(), compiled.bytes);
  if (!image) {
    std::fprintf(stderr, "the image fails the runtime's checks\n");
    return 2;
  }
  std::vector<uint64_t> results(image->result_count());
  for (int i = 4; i < argc; ++i) {
    const int64_t m = std::atoll(argv[i]);
    if (compiled.grid(&m, 1, results.data(), results.size()) != 0) {
      std::fprintf(stderr, "the grid function refused M=%lld\n",
                   static_cast<long long>(m));
      return 2;
    }
    std::string problem;
    const int selected = selectDispatch(image, results, m, problem);
    if (selected < 0) {
      std::fprintf(stderr, "%s\n", problem.c_str());
      return 2;
    }
    const auto *dispatch = image->dispatches()->Get(selected);
    const uint64_t *tuple = results.data() + dispatch->grid_result();
    const uint32_t workgroup[3] = {dispatch->workgroup()->Get(0),
                                   dispatch->workgroup()->Get(1),
                                   dispatch->workgroup()->Get(2)};
    if (!hip::packed::launchFits(tuple, workgroup))
      std::printf("%lld over\n", static_cast<long long>(m));
    else
      std::printf("%lld %llu %llu %llu %s\n", static_cast<long long>(m),
                  static_cast<unsigned long long>(tuple[0]),
                  static_cast<unsigned long long>(tuple[1]),
                  static_cast<unsigned long long>(tuple[2]),
                  dispatch->entry()->c_str());
  }
  return 0;
}

/// The launch the launcher makes at each M, as JSON lines (predict mode).
int predictLaunches(char **argv, int argc) {
  Compiled compiled;
  if (!loadCompiled(argv[2], argv[3], compiled)) {
    std::fprintf(stderr, "cannot load the image or grid function\n");
    return 2;
  }
  const auto *image =
      hip::packed::verifyImage(compiled.image.data(), compiled.bytes);
  if (!image) {
    std::fprintf(stderr, "the image fails the runtime's checks\n");
    return 2;
  }
  int failures = 0;
  std::vector<uint64_t> results(image->result_count());
  for (int i = 4; i < argc; ++i) {
    const int64_t m = std::atoll(argv[i]);
    if (compiled.grid(&m, 1, results.data(), results.size()) != 0) {
      std::printf("{\"m\": %lld, \"error\": \"the grid function refused M\"}\n",
                  static_cast<long long>(m));
      ++failures;
      continue;
    }
    std::string problem;
    const int selected = selectDispatch(image, results, m, problem);
    if (selected < 0) {
      std::printf("{\"m\": %lld, \"error\": \"%s\"}\n",
                  static_cast<long long>(m), problem.c_str());
      ++failures;
      continue;
    }
    const auto *dispatch = image->dispatches()->Get(selected);
    const uint64_t *tuple = results.data() + dispatch->grid_result();
    const uint32_t workgroup[3] = {dispatch->workgroup()->Get(0),
                                   dispatch->workgroup()->Get(1),
                                   dispatch->workgroup()->Get(2)};
    if (!hip::packed::launchFits(tuple, workgroup)) {
      std::printf("{\"m\": %lld, \"error\": \"grid over the launch "
                  "limits\"}\n",
                  static_cast<long long>(m));
      ++failures;
      continue;
    }
    // Which code object launches (FNV-1a 64 over its bytes).
    uint64_t codeHash = 1469598103934665603ull;
    for (uint8_t byte : *dispatch->code_object())
      codeHash = (codeHash ^ byte) * 1099511628211ull;
    std::printf("{\"m\": %lld, \"entry\": \"%s\", \"dispatch\": %d, "
                "\"grid\": [%llu, %llu, %llu], \"workgroup\": [%u, %u, %u], "
                "\"code_hash\": \"%016llx\"}\n",
                static_cast<long long>(m), dispatch->entry()->c_str(), selected,
                static_cast<unsigned long long>(tuple[0]),
                static_cast<unsigned long long>(tuple[1]),
                static_cast<unsigned long long>(tuple[2]), workgroup[0],
                workgroup[1], workgroup[2],
                static_cast<unsigned long long>(codeHash));
  }
  return failures ? 1 : 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc >= 5 && std::string(argv[1]) == "grid")
    return selectGrids(argv, argc);
  if (argc >= 5 && std::string(argv[1]) == "predict")
    return predictLaunches(argv, argc);
  if (argc == 2 && std::string(argv[1]) == "protocol") {
    std::printf("{\"protocol\": %d}\n", measurementProtocol);
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "device") {
    // No GPU is a skip (exit 77) for the tests that ask; any other error
    // fails them.
    int devices = 0;
    const hipError_t counted = hipGetDeviceCount(&devices);
    if (counted != hipSuccess && counted != hipErrorNoDevice) {
      std::fprintf(stderr, "HIP initialization failed: %s\n",
                   hipGetErrorString(counted));
      return 2;
    }
    if (counted == hipErrorNoDevice || devices == 0) {
      std::fprintf(stderr, "skipped: no HIP device\n");
      return 77;
    }
    hipDeviceProp_t props{};
    HIP_OK(hipGetDeviceProperties(&props, 0));
    auto profile = hip::runtime::queryPackedDeviceProfile(0);
#ifdef _WIN32
    // An older HIP runtime (the display driver's) loaded instead of TheRock's
    // is a skip; any other failed query fails the test.
    if (profile.error == hip::runtime::kNoComputeUnitQuery) {
      int version = 0;
      (void)hipRuntimeGetVersion(&version);
      std::fprintf(stderr, "skipped: HIP runtime %d: %s\n", version,
                   profile.error);
      return 77;
    }
#endif
    if (profile.error) {
      profile.reportError(0);
      return 2;
    }
    std::printf("%.*s %u\n",
                static_cast<int>(std::strcspn(props.gcnArchName, ":")),
                props.gcnArchName, profile.computeUnits);
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "pci") {
    int devices = 0;
    const hipError_t counted = hipGetDeviceCount(&devices);
    if (counted == hipErrorNoDevice ||
        (counted == hipSuccess && devices == 0)) {
      std::fprintf(stderr, "skipped: no HIP device\n");
      return 77;
    }
    const std::string id = counted == hipSuccess ? pciBusId() : "";
    if (id.empty()) {
      std::fprintf(stderr, "no PCI bus id for HIP device 0\n");
      return 2;
    }
    std::printf("%s\n", id.c_str());
    return 0;
  }
  if (argc >= 9 && std::string(argv[1]) == "run")
    return run(argv, argc);
  if (argc >= 9 && std::string(argv[1]) == "run-files")
    return runFiles(argv, argc);
  if (argc >= 12 && std::string(argv[1]) == "time-files")
    return timeFiles(argv, argc);
  if (argc >= 13 && std::string(argv[1]) == "time-sampled")
    return timeSampled(argv, argc);
  std::fprintf(stderr,
               "usage: see the header of test_loom_packed_device.cpp\n");
  return 2;
}
