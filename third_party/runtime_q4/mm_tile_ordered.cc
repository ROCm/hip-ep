// Experimental lane-ordered Q4G128 stream for XDNA2 prefill.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#define matmul_vectorized_bfp16 matmul_prepacked_bfp16
#include "../runtime_k/mm_bfp_mixed.cc"
#undef matmul_vectorized_bfp16

namespace {
alignas(aie::vector_decl_align) uint8_t unpacked_bytes[64 * 128 / 8 * 9];
auto *const unpacked_weights = reinterpret_cast<bfp16ebs8 *>(unpacked_bytes);

// Convert all finite binary16 values exactly, including subnormals. Select
// the IEEE exponent for infinities and NaNs as well.
aie::vector<float, 16> fp16_values(const uint16_t *source) {
  const auto bits = aie::unpack(aie::load_v<16>(source));
  const auto exponent = aie::bit_and(bits, aie::broadcast<uint32_t, 16>(0x7c00));
  const auto fraction = aie::bit_and(bits, aie::broadcast<uint32_t, 16>(0x03ff));
  const auto sign = aie::upshift(aie::bit_and(bits, aie::broadcast<uint32_t, 16>(0x8000)), 16);
  const auto positive = aie::upshift(aie::bit_and(bits, aie::broadcast<uint32_t, 16>(0x7fff)), 13);
  const auto normal = aie::add(positive, uint32_t{112 << 23});
  const auto special = aie::bit_or(aie::upshift(fraction, 13), aie::broadcast<uint32_t, 16>(0x7f800000));
  const auto subnormal = aie::to_float(fraction, 24).cast_to<uint32>();
  const auto finite = aie::select(normal, subnormal, aie::eq(exponent, uint32_t{0}));
  return aie::bit_or(aie::select(finite, special, aie::eq(exponent, uint32_t{0x7c00})), sign)
      .cast_to<float>();
}

aie::vector<float, 64> repeat_rows(aie::vector<float, 8> rows) {
  const auto pairs = aie::interleave_zip(rows, rows, 1);
  const auto twice = aie::concat(pairs.first, pairs.second);
  const auto quads = aie::interleave_zip(twice, twice, 1);
  const auto four_times = aie::concat(quads.first, quads.second);
  const auto octets = aie::interleave_zip(four_times, four_times, 1);
  return aie::concat(octets.first, octets.second);
}

template <unsigned Shift>
void emit_block(aie::block_vector_output_buffer_stream<bfp16ebs8, 64> &out,
                aie::vector<uint16, 64> packed, aie::vector<float, 64> zero,
                aie::vector<float, 64> scale) {
  // Mask before shifting so convergent rounding cannot change the nibble.
  const auto masked = aie::bit_and(packed, aie::broadcast<uint16, 64>(15u << Shift));
  const auto nibbles = aie::downshift(masked, Shift);
  const auto centered = aie::sub(aie::to_float(nibbles), zero);
  out.push(aie::mul(centered, scale).template to_vector<bfp16ebs8>());
}
} // namespace

extern "C" void matmul_vectorized_bfp16(bfp16ebs8 *a, const uint8_t *packed,
                                        bfp16ebs8 *c, int32_t kcnt, int32_t side) {
#ifdef TILE_ORDERED_DMA_CONTROL
  // Keep the same DMA and FIFO schedule, but repeat the first decoded B
  // tile. The control measures service time only and has different outputs.
  static bool unpacked_once = false;
  const bool unpack_tile = !unpacked_once;
  unpacked_once = true;
#else
  const bool unpack_tile = g_counter == 0;
#endif
  if (unpack_tile) {
    ::aie::set_rounding(::aie::rounding_mode::conv_even);
    const auto *tile = reinterpret_cast<const uint16_t *>(packed + side * 4608);
    const auto *scales = tile + 2048;
    const auto *zeros = scales + 128;
    aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(unpacked_weights);
    for (int columns = 0; columns < 8; ++columns) {
      const auto s = fp16_values(scales + columns * 16);
      const auto z = fp16_values(zeros + columns * 16);
      const auto s0 = repeat_rows(s.extract<8>(0));
      const auto s1 = repeat_rows(s.extract<8>(1));
      const auto z0 = repeat_rows(z.extract<8>(0));
      const auto z1 = repeat_rows(z.extract<8>(1));
      for (int pair = 0; pair < 4; ++pair) {
        const auto words = aie::load_v<64>(tile + (columns * 4 + pair) * 64);
        emit_block<0>(out, words, z0, s0);
        emit_block<4>(out, words, z1, s1);
        emit_block<8>(out, words, z0, s0);
        emit_block<12>(out, words, z1, s1);
      }
    }
  }
  matmul_prepacked_bfp16(a, unpacked_weights, c, kcnt);
}
