// Experimental direct Q4G128 input for XDNA2 prefill.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#define matmul_vectorized_bfp16 matmul_prepacked_bfp16
#include "../runtime_k/mm_bfp_mixed.cc"
#undef matmul_vectorized_bfp16
alignas(aie::vector_decl_align) uint8_t unpacked_bytes[64 * 128 / 8 * 9];
static bfp16ebs8 *const unpacked_weights = reinterpret_cast<bfp16ebs8 *>(unpacked_bytes);
static float fp16_value(uint16_t bits) {
  const unsigned exp = (bits >> 10) & 31;
  const unsigned frac = bits & 1023;
  if (exp == 0) {
    float value = float(frac) * 0x1p-24f;
    return bits & 0x8000 ? -value : value;
  }
  union { uint32_t bits; float value; } result;
  result.bits = ((bits & 0x8000u) << 16) | ((exp + 112) << 23) | (frac << 13);
  if (exp == 31)
    result.bits = ((bits & 0x8000u) << 16) | 0x7f800000u | (frac << 13);
  return result.value;
}
extern "C" void matmul_vectorized_bfp16(bfp16ebs8 *a, const uint8_t *q,
                                        bfp16ebs8 *c, int32_t kcnt, int32_t side) {
  const uint16_t *meta = reinterpret_cast<const uint16_t *>(q + 8192) + side * 256;
  q += side * 4096;
  ::aie::set_rounding(::aie::rounding_mode::conv_even);
  if (g_counter == 0) {
    alignas(aie::vector_decl_align) float rows[8 * 64];
    for (int block = 0; block < 16; ++block) {
      for (int row = 0; row < 8; ++row) {
        const int index = block * 8 + row;
        auto packed = aie::load_v<32>(q + index * 32);
        auto nibbles = aie::vector_cast<uint4>(packed);
        auto widened = aie::unpack(aie::unpack(nibbles));
        auto values = aie::to_float(widened);
        auto centered = aie::sub(values, aie::broadcast<float, 64>(fp16_value(meta[index * 2 + 1])));
        auto scaled = aie::mul(centered, fp16_value(meta[index * 2]));
        aie::store_v(rows + row * 64, scaled.template to_vector<float>());
      }
      for (int group = 0; group < 8; ++group) {
        aie::vector<float, 64> values;
        for (int row = 0; row < 8; ++row)
          values.insert(row, aie::load_v<8>(rows + row * 64 + group * 8));
        aie::accum<accfloat, 64> converted(values);
        // BFP stream order is sbc, sbr, bis, then the 8x8 block.
        int ordinal = ((block / 2) * 8 + group) * 2 + block % 2;
        aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(
            reinterpret_cast<bfp16ebs8 *>(unpacked_bytes + ordinal * 72));
        out.push(converted.template to_vector<bfp16ebs8>());
      }
    }
  }
  matmul_prepacked_bfp16(a, unpacked_weights, c, kcnt);
}
