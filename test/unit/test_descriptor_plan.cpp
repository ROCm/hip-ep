/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_descriptor_plan.h"

#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

void testRmsNormPlanner() {
  hip_ep::KernelLaunchPlan p{};
  // gfx1151 narrow wave-per-row fast path on width 128, outer >= 8.
  CHECK(hip_ep::plan_rms_norm(16, 128, 1, 1e-6f, HIP_DTYPE_FLOAT16, 16,
                              "gfx1151", p));
  CHECK(std::strcmp(p.symbol, "hipep_native_rms_norm_narrow_128_f16") == 0);
  CHECK(p.grid_x == 2u && p.block_x == 256u && p.num_scalars == 3u);

  // Non-gfx115x stays on the generic vec2 kernel.
  CHECK(hip_ep::plan_rms_norm(16, 128, 1, 1e-6f, HIP_DTYPE_FLOAT16, 16,
                              "gfx1100", p));
  CHECK(std::strcmp(p.symbol, "hipep_native_rms_norm_vec2_f16") == 0);
  CHECK(p.grid_x == 16u && p.num_scalars == 4u);

  // Reject invalid extents and unsupported dtypes.
  CHECK(!hip_ep::plan_rms_norm(0, 128, 1, 1e-6f, HIP_DTYPE_FLOAT16, 16,
                               "gfx1151", p));
  CHECK(!hip_ep::plan_rms_norm(1, 128, 0, 1e-6f, HIP_DTYPE_FLOAT16, 16,
                               "gfx1151", p));
  CHECK(!hip_ep::plan_rms_norm(1, 128, 1, 1e-6f, HIP_DTYPE_INT32, 16, "gfx1151",
                               p));
}

void testSkipRmsNormPlanner() {
  hip_ep::KernelLaunchPlan p{};
  // Register-resident 1024-wide row (norm4=256 <= 256 -> v1_b256) with in-place
  // residual update.
  CHECK(hip_ep::plan_skip_rms_norm(1, 1024, 1e-6f, HIP_DTYPE_FLOAT16,
                                   /*inplace_skip_sum=*/true, 16, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_skip_rms_norm_row_inplace_f16_v1_b256") == 0);
  CHECK(p.grid_x == 1u && p.block_x == 256u && p.num_scalars == 2u);

  // 2048-wide row (norm4=512 -> v1_b512), non-inplace.
  CHECK(hip_ep::plan_skip_rms_norm(4, 2048, 1e-5f, HIP_DTYPE_FLOAT16,
                                   /*inplace_skip_sum=*/false, 16, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_skip_rms_norm_row_f16_v1_b512") ==
        0);
  CHECK(p.grid_x == 4u && p.block_x == 512u);

  // Wide row > 8192 falls back to two-pass kernel when non-inplace, and is
  // declined for inplace_skip_sum.
  CHECK(hip_ep::plan_skip_rms_norm(2, 16384, 1e-5f, HIP_DTYPE_FLOAT16, false,
                                   16, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_skip_rms_norm_vec2_f16") == 0);
  CHECK(!hip_ep::plan_skip_rms_norm(2, 16384, 1e-5f, HIP_DTYPE_FLOAT16, true,
                                    16, p));
}

void testSwigluPlanner() {
  hip_ep::KernelLaunchPlan p{};
  CHECK(hip_ep::plan_swiglu(3072, HIP_DTYPE_FLOAT16, false, 16, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_swiglu_vec8_f16") == 0);
  CHECK(p.grid_x == 2u && p.block_x == 256u && p.scalars[0].i64 == 384);

  // Odd count uses scalar entry point.
  CHECK(hip_ep::plan_swiglu(3075, HIP_DTYPE_FLOAT16, true, 16, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_swiglu_prom_f16") == 0);
  CHECK(p.scalars[0].i64 == 3075);
}

void testCastSliceGatherRopePlanners() {
  hip_ep::KernelLaunchPlan p{};
  char symBuf[48]{};
  CHECK(
      hip_ep::plan_cast(1024, HIP_DTYPE_FLOAT32, HIP_DTYPE_FLOAT16, p, symBuf));
  CHECK(std::strcmp(p.symbol, "hipep_native_cast_f32_f16") == 0);
  CHECK(p.grid_x == 4u && p.block_x == 256u);
  CHECK(!hip_ep::plan_cast(1024, HIP_DTYPE_FLOAT16, HIP_DTYPE_FLOAT16, p,
                           symBuf));

  const int64_t inShape[3] = {1, 1, 4096};
  const int64_t outShape[3] = {1, 1, 1024};
  const int64_t starts[3] = {0, 0, 2048};
  const int64_t steps[3] = {1, 1, 1};
  CHECK(hip_ep::plan_slice(3, inShape, outShape, starts, steps, 2, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_slice_b2") == 0);
  CHECK(p.num_scalars == 34u && p.grid_x == 4u);

  CHECK(hip_ep::plan_gather(1, 32000, 1024, 5, 2, 8, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_gather_b2_i64") == 0);
  CHECK(p.num_scalars == 5u && p.scalars[4].i64 == 5120);

  CHECK(hip_ep::plan_rope(1, 1, 16, 128, 128, 4096, false, true, false,
                          HIP_DTYPE_FLOAT16, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_rope_half_f16") == 0);
  CHECK(p.num_scalars == 8u && p.grid_x == 8u);
}

void testMatmulNbitsAndGqaPlanners() {
  hip_ep::KernelLaunchPlan p{};
  CHECK(hip_ep::plan_matmul_nbits_gemv_u4(1, 4096, 1024, 32, false, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_matmul_nbits_gemv_u4_f16_bs64_tn4") == 0);
  CHECK(p.grid_x == 1024u && p.block_x == 64u);

  CHECK(hip_ep::plan_matmul_nbits_gemv_u4(1, 151936, 1024, 32, true, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_matmul_nbits_gemv_u4_f16_bs128_tn8_bias") ==
        0);
  CHECK(p.block_x == 128u && p.grid_x == (151936u + 7u) / 8u);

  hip_ep::KernelLaunchPlan kv{}, dec{}, red{};
  uint64_t partialsBytes = 0;
  CHECK(hip_ep::plan_gqa_decode(1, 16, 8, 128, 4096, 4096, -1, 0.0883883f,
                                false, false, HIP_DTYPE_FLOAT16, kv, dec, red,
                                partialsBytes));
  CHECK(std::strcmp(kv.symbol, "hipep_native_kv_update_f16") == 0);
  CHECK(std::strcmp(dec.symbol,
                    "hipep_native_gqa_flash_decode_d128_hpg2_f16") == 0);
  CHECK(std::strcmp(red.symbol,
                    "hipep_native_gqa_flash_decode_reduce_d128_f16") == 0);
  CHECK(dec.block_x == 64u && dec.grid_x == 8u && dec.grid_y == 8u);
  CHECK(red.block_x == 128u && red.grid_x == 16u);
  CHECK(partialsBytes == 1ull * 16 * 8 * 130 * sizeof(float));
}

} // namespace

int main() {
  testRmsNormPlanner();
  testSkipRmsNormPlanner();
  testSwigluPlanner();
  testCastSliceGatherRopePlanners();
  testMatmulNbitsAndGqaPlanners();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  return 0;
}
