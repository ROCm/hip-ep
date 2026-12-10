// Standalone HIP pack/copy probe for the tile-ordered NPU program.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace {
constexpr int kRows = 1024, kReduction = 5120, kGroups = kReduction / 128;
constexpr int kKTile = 64, kNTile = 128, kWords = kNTile * kKTile / 4;
constexpr int kTileWords = kWords + 2 * kNTile;
constexpr size_t kPayloadBytes = (kRows / kNTile) * (kReduction / kKTile) * kTileWords * 2;

__global__ void reorder(const uint8_t *q, const uint16_t *scales,
                        const uint16_t *zeros, uint16_t *out) {
  const int pair = blockIdx.x / (2 * (kReduction / kKTile));
  const int k_tile = blockIdx.x / 2 % (kReduction / kKTile);
  const int first_row = (2 * pair + (blockIdx.x % 2)) * kNTile;
  out += blockIdx.x * kTileWords;
  for (int word = threadIdx.x; word < kWords; word += blockDim.x) {
    const int lane = word % 64;
    const int quad = word / 64;
    const int row = first_row + (quad / 4) * 16 + lane / 8;
    const int k = k_tile * kKTile + (quad % 4) * 16 + lane % 8;
    const auto *src = q + row * (kReduction / 2) + k / 2;
    const int shift = 4 * (k % 2);
    const int next_rows = 8 * (kReduction / 2);
    out[word] = ((src[0] >> shift) & 15) |
                (((src[next_rows] >> shift) & 15) << 4) |
                (((src[4] >> shift) & 15) << 8) |
                (((src[next_rows + 4] >> shift) & 15) << 12);
  }
  const int row = threadIdx.x;
  const int group = (first_row + row) * kGroups + k_tile / 2;
  out[kWords + row] = scales[group];
  out[kWords + kNTile + row] = zeros ? zeros[group] : 0x4800;
}

void check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
}

struct DeviceBuffer {
  explicit DeviceBuffer(size_t bytes) { check(hipMalloc(&data, bytes)); }
  ~DeviceBuffer() { (void)hipFree(data); }
  void *data = nullptr;
};
} // namespace

void StageTileOrdered(const uint8_t *q, const uint16_t *metadata, bool symmetric,
                      void *xrt_mapping) {
  constexpr size_t q_bytes = kRows * kReduction / 2;
  constexpr size_t meta_bytes = kRows * kGroups * sizeof(uint16_t);
  DeviceBuffer packed(kPayloadBytes), input(q_bytes), scales(meta_bytes), zeros(meta_bytes);
  check(hipMemcpy(input.data, q, q_bytes, hipMemcpyHostToDevice));
  check(hipMemcpy(scales.data, metadata, meta_bytes, hipMemcpyHostToDevice));
  if (!symmetric)
    check(hipMemcpy(zeros.data, metadata + kRows * kGroups, meta_bytes, hipMemcpyHostToDevice));
  check(hipHostRegister(xrt_mapping, kPayloadBytes, 0));
  try {
    for (int trial = 0; trial < 5; ++trial) {
      using Clock = std::chrono::steady_clock;
      const auto start = Clock::now();
      reorder<<<(kRows / kNTile) * (kReduction / kKTile), kNTile>>>(
          static_cast<const uint8_t *>(input.data), static_cast<const uint16_t *>(scales.data),
          symmetric ? nullptr : static_cast<const uint16_t *>(zeros.data),
          static_cast<uint16_t *>(packed.data));
      check(hipGetLastError());
      check(hipMemcpyAsync(xrt_mapping, packed.data, kPayloadBytes, hipMemcpyDeviceToHost));
      check(hipStreamSynchronize(nullptr));
      std::printf("STAGE pack_copy_ms=%.3f hip_reorder_bytes=%zu\n",
                  std::chrono::duration<double, std::milli>(Clock::now() - start).count(),
                  kPayloadBytes);
    }
  } catch (...) {
    (void)hipStreamSynchronize(nullptr);
    (void)hipHostUnregister(xrt_mapping);
    throw;
  }
  check(hipHostUnregister(xrt_mapping));
}
