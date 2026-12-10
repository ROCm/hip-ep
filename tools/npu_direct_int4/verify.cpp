// Direct Q4G128 numerical and component-latency check for XDNA2.
// Compile with REFERENCE_BFP to test the current prepacked program.
// Run through verify.py to compare fixtures and a model weight slice.

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "atb.hpp"
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

#ifdef TILE_ORDERED_Q4
void StageTileOrdered(const uint8_t *q, const uint16_t *metadata, bool symmetric,
                      void *xrt_mapping);
#endif

namespace {

constexpr int kOpcode = 3;
constexpr std::size_t kBytesPer8 = 9;  // bfp16ebs8: 1 exp byte + 8 mantissa bytes

std::size_t BytesRows(std::uint32_t rows, std::uint32_t cols) {
  return static_cast<std::size_t>(rows) * cols / 8 * kBytesPer8;
}

void Die(const char* msg) {
  std::fprintf(stderr, "ERROR: %s\n", msg);
  std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 9) {
    std::fprintf(stderr,
                 "usage: %s <xclbin> <insts> <tokens> <k> <n> <reps> "
                 "check <output.bfp>\n",
                 argv[0]);
    return 2;
  }
  const char* xclbin_path = argv[1];
  const char* insts_path = argv[2];
  const std::uint32_t tokens = static_cast<std::uint32_t>(std::stoul(argv[3]));
  const std::uint32_t k = static_cast<std::uint32_t>(std::stoul(argv[4]));
  const std::uint32_t n = static_cast<std::uint32_t>(std::stoul(argv[5]));
  if (tokens != 4096 || k != 5120 || n != 1024)
    Die("only M=4096, K=5120, N=1024 is supported");

  try {
    xrt::device device(0);
    const std::string xb_path(xclbin_path);
    xrt::xclbin xclbin{xb_path};
    device.register_xclbin(xclbin);
    xrt::hw_context ctx(device, xclbin.get_uuid());
    const std::string kname = xclbin.get_kernels().empty()
                                  ? std::string("MLIR_AIE")
                                  : xclbin.get_kernels().at(0).get_name();
    xrt::kernel kernel(ctx, kname);
    std::printf("kernel: %s\n", kname.c_str());

    // Instruction stream (cacheable, arg group 1).
    std::ifstream file(insts_path, std::ios::binary | std::ios::ate);
    if (!file) {
      Die("cannot read insts");
    }
    const auto size = static_cast<std::size_t>(file.tellg());
    file.seekg(0);
    std::vector<char> words(size);
    file.read(words.data(), static_cast<std::size_t>(size));
    const std::uint32_t word_count =
        static_cast<std::uint32_t>(size / sizeof(std::int32_t));
    xrt::bo insts(device, size, XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
    std::memcpy(insts.map<void*>(), words.data(), size);
    insts.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    // Operands (host-only, arg group 3).
    const std::size_t a_bytes = BytesRows(tokens, k);
#ifdef REFERENCE_BFP
    const std::size_t b_bytes = BytesRows(k, n);
#elif defined(TILE_ORDERED_Q4)
    const std::size_t b_bytes = size_t(k) * n / 2 + size_t(k / 64) * n * 4;
#else
    const std::size_t b_bytes = size_t(k) * n / 2;
#endif
    const size_t groups = k / 128, metadata_count = size_t(n) * groups;
    xrt::bo Meta(device, metadata_count * 8, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(6));
    const std::size_t c_bytes = BytesRows(tokens, n);
    const int ga = kernel.group_id(3);
    xrt::bo A(device, a_bytes, XRT_BO_FLAGS_HOST_ONLY, ga);
    xrt::bo B(device, b_bytes, XRT_BO_FLAGS_HOST_ONLY, ga);
    xrt::bo C(device, c_bytes, XRT_BO_FLAGS_HOST_ONLY, ga);
    std::memset(A.map<void*>(), 0, a_bytes);
    std::memset(B.map<void*>(), 0, b_bytes);
    std::memset(C.map<void*>(), 0, c_bytes);
    std::printf("shape tokens=%u k=%u n=%u  A=%.1f MB B=%.1f MB C=%.1f MB\n",
                tokens, k, n, a_bytes / 1e6, b_bytes / 1e6, c_bytes / 1e6);

    std::vector<float> A_f(std::size_t(tokens) * k);
    std::vector<float> W_f(std::size_t(n) * k);
    {
        std::uint32_t s = 12345;
        auto rnd = [&s]() {  // xorshift, uniform [-1, 1)
          s ^= s << 13;
          s ^= s >> 17;
          s ^= s << 5;
          return static_cast<float>(s >> 8) / 8388608.0f - 1.0f;
        };
        for (auto& v : A_f) v = rnd();
      if (std::getenv("NPU_Q4_EXACT")) {
        std::fill(A_f.begin(), A_f.end(), 0.0f);
        const size_t columns[] = {0, 1, 127, 128};
        for (size_t row = 0; row < tokens; ++row)
          A_f[row * k + columns[row % 4]] = 1.0f;
      }
      atb::PackA(A_f.data(), tokens, k,
                 static_cast<std::uint8_t*>(A.map<void*>()));
      auto *q = static_cast<uint8_t *>(B.map<void *>());
      auto *metadata = static_cast<uint16_t *>(Meta.map<void *>());
      for (size_t row = 0; row < n; ++row) {
        for (size_t g = 0; g < groups; ++g) {
          // Powers of two are exactly representable in FP16 and BFP.
          unsigned exponent = 7 + ((row + g) % 4);
          uint16_t scale = uint16_t(exponent << 10);
          float sf = float(1u << (exponent - 7)) / 256.0f;
          unsigned zero = std::getenv("NPU_Q4_SYMMETRIC") ? 8 : 3 + ((row + 2 * g) % 9);
          // Encode the positive integer zero as IEEE FP16.
          unsigned ze = 0, zf = zero;
          while (zf > 1) { zf >>= 1; ++ze; }
          uint16_t zh = uint16_t(((ze + 15) << 10) | ((zero - (1u << ze)) << (10 - ze)));
          size_t index = row * groups + g;
          metadata[2 * index] = metadata[2 * metadata_count + 2 * index] = scale;
          metadata[2 * index + 1] = metadata[2 * metadata_count + 2 * index + 1] = zh;
          for (size_t kk = 0; kk < 128; kk += 2) {
            unsigned lo = (kk / 2 + row + g) & 15;
            unsigned hi = (15 - lo + g) & 15;
            q[row * (k / 2) + g * 64 + kk / 2] = uint8_t(lo | (hi << 4));
            W_f[row * k + g * 128 + kk] = (float(lo) - zero) * sf;
            W_f[row * k + g * 128 + kk + 1] = (float(hi) - zero) * sf;
          }
        }
      }
      if (const char *prefix = std::getenv("NPU_Q4_WEIGHT_PREFIX")) {
        auto load = [prefix](const char *suffix, void *dst, size_t bytes) {
          std::ifstream input(std::string(prefix) + suffix, std::ios::binary);
          if (!input.read(static_cast<char *>(dst), bytes))
            throw std::runtime_error("Cannot read representative model slice");
        };
        std::vector<uint16_t> scales(metadata_count), zeros(metadata_count);
        load(".q4", q, size_t(k) * n / 2);
        load(".scale", scales.data(), metadata_count * 2);
        load(".zero", zeros.data(), metadata_count * 2);
        auto fp16 = [](uint16_t value) {
          const int exponent = (value >> 10) & 31;
          const int fraction = value & 1023;
          float result = exponent ? std::ldexp(float(1024 + fraction), exponent - 25)
                                  : std::ldexp(float(fraction), -24);
          return value & 0x8000 ? -result : result;
        };
        for (size_t index = 0; index < metadata_count; ++index) {
          metadata[2 * index] = metadata[2 * metadata_count + 2 * index] = scales[index];
          metadata[2 * index + 1] = metadata[2 * metadata_count + 2 * index + 1] = zeros[index];
        }
        for (size_t row = 0; row < n; ++row)
          for (size_t kk = 0; kk < k; ++kk) {
            uint8_t byte = q[row * (k / 2) + kk / 2];
            int nibble = (kk & 1) ? byte >> 4 : byte & 15;
            size_t group = row * groups + kk / 128;
            W_f[row * k + kk] = (float(nibble) - fp16(zeros[group])) * fp16(scales[group]);
          }
      }
#ifdef REFERENCE_BFP
      atb::PackB(W_f.data(), n, k, static_cast<uint8_t *>(B.map<void *>()));
#elif defined(TILE_ORDERED_Q4)
      std::vector<uint16_t> planar(2 * metadata_count);
      for (size_t i = 0; i < metadata_count; ++i) {
        planar[i] = metadata[2 * i];
        planar[metadata_count + i] = metadata[2 * i + 1];
      }
      StageTileOrdered(q, planar.data(), std::getenv("NPU_Q4_SYMMETRIC") != nullptr, q);
#endif
      A.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      const auto sync_start = std::chrono::steady_clock::now();
      B.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      std::printf("STAGE weight_sync_ms=%.3f\n", std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - sync_start).count());
      Meta.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    }

    {

      for (int trial = 0; trial < 5; ++trial) {
      const auto compute_start = std::chrono::steady_clock::now();
#ifdef REFERENCE_BFP
      auto run = kernel(kOpcode, insts, word_count, A, B, C);
#else
      auto run = kernel(kOpcode, insts, word_count, A, B, C, Meta);
#endif
      if (run.wait(std::chrono::seconds(20)) != ERT_CMD_STATE_COMPLETED)
        Die("NPU launch did not complete");
      std::printf("COMPUTE ms=%.3f\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - compute_start).count());
      }
      C.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::ofstream output(argc >= 9 ? argv[8] : "direct-output.bfp", std::ios::binary);
      output.write(static_cast<const char *>(C.map<void *>()), c_bytes);
      output.close();
      std::vector<float> ref(std::size_t(tokens) * n);
#ifdef _OPENMP
#pragma omp parallel for
#endif
      for (int m = 0; m < int(tokens); ++m)
        for (int nn = 0; nn < int(n); ++nn) {
          double acc = 0;
          const float* a = A_f.data() + std::size_t(m) * k;
          const float* w = W_f.data() + std::size_t(nn) * k;
          for (std::uint32_t kk = 0; kk < k; ++kk)
            acc += double(a[kk]) * w[kk];
          ref[std::size_t(m) * n + nn] = float(acc);
        }
      // runtime_k C layout: 512x128 tiles row-major, 2x2 super-blocks inside
      // (matches the fork's NpuDecodeOutputKernel).
      std::vector<float> C_f(std::size_t(tokens) * n);
      atb::DecodeC(static_cast<std::uint8_t*>(C.map<void*>()), C_f.data(),
                   tokens, n);
      double se = 0, sr = 0;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = C_f[i] - ref[i];
        se += d * d;
        sr += double(ref[i]) * ref[i];
      }
      const double rel_fro = std::sqrt(se / sr);
      std::printf("CHECK rel_fro=%.8f\n", rel_fro);
      // The Python verifier compares the complete output with the current
      // BFP kernel. The exact fixture additionally requires zero error.
      return std::getenv("NPU_Q4_EXACT") && rel_fro != 0.0 ? 1 : 0;
    }

  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    return 1;
  }
}
