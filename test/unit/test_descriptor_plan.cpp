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
  hip_ep::KernelLaunchPlan p;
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
  hip_ep::KernelLaunchPlan p;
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
  hip_ep::KernelLaunchPlan p;
  CHECK(hip_ep::plan_swiglu(3072, HIP_DTYPE_FLOAT16, false, 16, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_swiglu_vec8_f16") == 0);
  CHECK(p.grid_x == 2u && p.block_x == 256u && p.scalars[0].i64 == 384);

  // Odd count uses scalar entry point.
  CHECK(hip_ep::plan_swiglu(3075, HIP_DTYPE_FLOAT16, true, 16, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_swiglu_prom_f16") == 0);
  CHECK(p.scalars[0].i64 == 3075);
}

void testCastSliceGatherRopePlanners() {
  hip_ep::KernelLaunchPlan p;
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
  hip_ep::KernelLaunchPlan p;
  CHECK(hip_ep::plan_matmul_nbits_gemv_u4(1, 4096, 1024, 32, false, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_matmul_nbits_gemv_u4_f16_bs64_tn4") == 0);
  CHECK(p.grid_x == 1024u && p.block_x == 64u);

  CHECK(hip_ep::plan_matmul_nbits_gemv_u4(1, 151936, 1024, 32, true, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_matmul_nbits_gemv_u4_f16_bs128_tn8_bias") ==
        0);
  CHECK(p.block_x == 128u && p.grid_x == (151936u + 7u) / 8u);

  hip_ep::KernelLaunchPlan kv, dec, red;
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

void testKQuantMoeTokenMajorGqaAndScatterNdPlanners() {
  hip_ep::KernelLaunchPlan p;
  char symBuf[64]{};
  uint64_t q8Bytes = 0;

  CHECK(hip_ep::plan_quantize_q8_1(1, 256, p, &q8Bytes));
  CHECK(std::strcmp(p.symbol, "hipep_native_quantize_q8_1") == 0);
  CHECK(q8Bytes == 8u * 36u && p.scalars[1].i32 == 1);

  CHECK(hip_ep::plan_rms_norm_q8_1(4, 256, 256, 1e-5f, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_rms_norm_q8_1") == 0);
  CHECK(p.grid_x == 4u && p.block_x == 256u);

  CHECK(hip_ep::plan_kquant_get_rows("q4_K", 8, 32000, 256, p, symBuf));
  CHECK(std::strcmp(p.symbol, "hipep_native_kquant_get_rows_q4_k") == 0);
  CHECK(p.grid_y == 8u && p.block_x == 64u);

  // Single-row Q4_K picks `_r1` integer-sum specialization; multi-row picks
  // base.
  CHECK(hip_ep::plan_kquant_matmul_q8_1("q4_k", 1, 256, 256, p, symBuf));
  CHECK(std::strcmp(p.symbol, "hipep_native_kquant_mmvq_q4_k_r1") == 0);
  CHECK(hip_ep::plan_kquant_matmul_q8_1("q4_k", 8, 256, 256, p, symBuf));
  CHECK(std::strcmp(p.symbol, "hipep_native_kquant_mmvq_q4_k") == 0);

  // Cross-format Q4_K + Q6_K SwiGLU.
  CHECK(hip_ep::plan_kquant_swiglu_q8_1("q4_k", "q6_k", 1, 512, 256, 0, p,
                                        symBuf));
  CHECK(std::strcmp(p.symbol, "hipep_native_kquant_swiglu_q4_k_q6_k_r1") == 0);

  // MoE routing + routed SwiGLU + weighted-sum down projection.
  hip_ep::KernelLaunchPlan idsPlan, wtsPlan;
  CHECK(hip_ep::plan_moe_route(4, 8, 2, 0, false, 1e-5f, false, 1.0f, false,
                               idsPlan, wtsPlan));
  CHECK(std::strcmp(idsPlan.symbol, "hipep_native_moe_route_ids") == 0);
  CHECK(std::strcmp(wtsPlan.symbol, "hipep_native_moe_route_weights") == 0);

  // Routed MoE lane selection: K=256 (8 groups) picks `_l8`, K=1536 (48 groups)
  // picks `_l16`, and K=2048 (64 groups) picks full-wave base.
  CHECK(hip_ep::plan_kquant_mul_mat_id_swiglu_q8_1(
      "q4_k", 1, 1, 2, 8, 256, 256, 1.0f, 0.0f, 0.0f, 0, p, symBuf));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_kquant_mul_mat_id_swiglu_q8_1_q4_k_r1_l8") ==
        0);
  CHECK(hip_ep::plan_kquant_mul_mat_id_swiglu_q8_1(
      "q2_k", 1, 1, 8, 512, 2688, 1536, 1.0f, 0.0f, 0.0f, 0, p, symBuf));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_kquant_mul_mat_id_swiglu_q8_1_q2_k_l16") ==
        0);
  CHECK(hip_ep::plan_kquant_mul_mat_id_swiglu_q8_1(
      "q4_k", 1, 1, 2, 8, 256, 2048, 1.0f, 0.0f, 0.0f, 0, p, symBuf));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_kquant_mul_mat_id_swiglu_q8_1_q4_k_r1") == 0);
  CHECK(hip_ep::plan_kquant_mul_mat_id_wsum_q8_1("q6_k", 1, 2, 8, 256, 256, p,
                                                 symBuf));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_kquant_mul_mat_id_wsum_q8_1_q6_k_l8") == 0);
  CHECK(hip_ep::plan_kquant_mul_mat_id_wsum_q8_1("q6_k", 1, 2, 8, 256, 4096, p,
                                                 symBuf));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_kquant_mul_mat_id_wsum_q8_1_q6_k") == 0);

  // Fused MMVQ parts (decode M=1) + RowProgram + Tiled MMQ (prefill M >= 9).
  const int64_t partNs[2] = {6144, 1024};
  CHECK(hip_ep::plan_kquant_matmul_q8_1_parts("q2_k", 1, partNs, 2, 3584, p,
                                              symBuf));
  CHECK(std::strcmp(p.symbol, "hipep_native_kquant_mmvq_parts2_q2_k") == 0);
  CHECK(p.block_x == 32u && p.grid_x == 7168u);

  CHECK(hip_ep::plan_row_program(1, 3584, 9, 2, 2, 4, 2, 0, 1, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_row_program_p4_r4") == 0);
  CHECK(p.block_x == 896u && p.grid_x == 1u);

  hip_ep::KernelLaunchPlan packPlan, mmqPlan;
  uint64_t mmqScratch = 0;
  CHECK(hip_ep::plan_kquant_mmq("q2_k", 1, 72, 6144, 3584, packPlan, mmqPlan,
                                mmqScratch, symBuf));
  CHECK(std::strcmp(packPlan.symbol, "hipep_native_kquant_pack_mmq_q8_1_d4") ==
        0);
  CHECK(std::strcmp(mmqPlan.symbol, "hipep_native_kquant_mmq_q2_k_j32") == 0);
  CHECK(mmqPlan.block_x == 32u && mmqPlan.block_y == 4u);

  CHECK(hip_ep::plan_kquant_swiglu_mmq("q4_k", "q4_k", 1, 72, 3584, 3584, 0,
                                       packPlan, mmqPlan, mmqScratch, symBuf));
  CHECK(std::strcmp(packPlan.symbol, "hipep_native_kquant_pack_mmq_q8_1_ds4") ==
        0);
  CHECK(std::strcmp(mmqPlan.symbol, "hipep_native_kquant_mmq_glu_q4_k_j64") ==
        0);

  // Token-major GQA + ScatterND none (out-of-place vs fused f32->f16 in-place).
  CHECK(hip_ep::plan_token_major_gqa(1, 8, 4, 2, 256, 64, 1, false, 0, 0.125f,
                                     p));
  CHECK(std::strcmp(p.symbol, "hipep_native_token_major_gqa_d64") == 0);
  CHECK(p.grid_x == 4u && p.grid_y == 8u && p.block_x == 128u);

  const int64_t strides[1] = {128};
  const int64_t dims[1] = {256};
  CHECK(hip_ep::plan_scatter_nd_none(32768, 8, 128, 1, strides, dims, 2, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_scatter_nd_none_b16") == 0);
  CHECK(p.grid_x == 128u);
  CHECK(hip_ep::plan_scatter_nd_none(32768, 1, 128, 1, strides, dims, 2, p,
                                     /*is_inplace=*/true,
                                     /*f32_to_f16=*/true));
  CHECK(std::strcmp(p.symbol, "hipep_native_scatter_nd_none_f32_to_f16") == 0);
  CHECK(p.grid_x == 1u);

  // Pass 1-3 GGUF gap-closing planners: Q8 epilogues, mixed parts3, fused MoE
  // route, single-dispatch QK-norm+RoPE+KV-scatter, and routed-MoE MMQ.
  const int64_t qkvNs[3] = {6144, 1024, 1024};
  CHECK(hip_ep::plan_kquant_matmul_q8_1_parts3_mixed("q2_k", "q2_k", "q4_k", 1,
                                                     qkvNs, 3584, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_kquant_mmvq_parts3_q2_k_q2_k_q4_k") == 0);
  CHECK(p.grid_x == 8192u && p.block_x == 32u);

  CHECK(hip_ep::plan_moe_route_fused(1, 512, 8, 0, false, 6.1e-5f, false, 1.0f,
                                     false, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_moe_route_fused") == 0);
  CHECK(p.grid_x == 1u && p.block_x == 32u);

  CHECK(hip_ep::plan_token_major_gqa(1, 1, 48, 8, 512, 128, 1, false, 0,
                                     0.0883883f, p, /*q8_out=*/true));
  CHECK(std::strcmp(p.symbol, "hipep_native_token_major_gqa_q8_d128") == 0);
  CHECK(p.scalars[p.num_scalars - 1].i32 == 1);

  CHECK(hip_ep::plan_token_major_gqa(1, 71, 48, 8, 512, 128, 1, false, 0,
                                     0.0883883f, p, /*q8_out=*/true));
  CHECK(p.scalars[p.num_scalars - 1].i32 == 0);

  CHECK(hip_ep::plan_qk_norm_rope_kv_scatter(1, 48, 8, 512, 128, true, 128,
                                             1e-5f, 1e-5f, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_qk_norm_rope_kv_scatter_d128") ==
        0);
  CHECK(p.grid_x == 64u && p.grid_y == 1u && p.block_x == 32u);

  CHECK(hip_ep::plan_qk_norm_rope_kv_scatter(71, 48, 8, 4096, 128, false, 0,
                                             1e-5f, 1e-5f, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_qk_norm_norope_kv_scatter_d128") ==
        0);
  CHECK(p.grid_x == 64u && p.grid_y == 71u && p.block_x == 32u);

  hip_ep::KernelLaunchPlan routesPlan, tilesPlan, moePackPlan, moeMmqPlan;
  hip_ep::KQuantMmqMoeScratchSizes moeSc{};
  CHECK(hip_ep::plan_kquant_mmq_moe("q2_k", 71, 1, 8, 512, 2688, 1536, true, 0,
                                    routesPlan, tilesPlan, moePackPlan,
                                    moeMmqPlan, moeSc, symBuf));
  CHECK(std::strcmp(moeMmqPlan.symbol,
                    "hipep_native_kquant_mmq_moe_glu_q2_k_j16") == 0);
  CHECK(hip_ep::plan_kquant_moe_wsum_f32(71, 8, 1536, p, /*q8_out=*/true));
  CHECK(std::strcmp(p.symbol, "hipep_native_kquant_moe_wsum_q8_1") == 0);
}

void testVisionDiffusionPlanners() {
  hip_ep::KernelLaunchPlan p;

  // 16B-widened YOLO C2f channel slice: [1, 64, 80, 80] -> [1, 32, 80, 80] fp16.
  const int64_t slIn[4] = {1, 64, 80, 80};
  const int64_t slOut[4] = {1, 32, 80, 80};
  const int64_t slStart[4] = {0, 32, 0, 0};
  const int64_t slStep[4] = {1, 1, 1, 1};
  CHECK(hip_ep::plan_slice(4, slIn, slOut, slStart, slStep, 2, p,
                           /*min_align_bytes=*/256));
  CHECK(std::strcmp(p.symbol, "hipep_native_slice_b16") == 0);
  CHECK(p.grid_x == 100u && p.scalars[0].i64 == 2);

  // GridSample bilinear border fp16.
  CHECK(hip_ep::plan_grid_sample(1, 64, 32, 32, 64, 64, /*mode=*/1,
                                 /*padding_mode=*/1, /*align_corners=*/0,
                                 HIP_DTYPE_FLOAT16, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_grid_sample_bilinear_border_f16") == 0);

  // GroupNorm register row path (NCHW aligned) + fused NHWC fallback.
  CHECK(hip_ep::plan_group_norm(1, 320, 32 * 32, 32, /*channels_last=*/0,
                                HIP_GROUP_NORM_ACT_SILU, 0.0f, 1e-5f,
                                HIP_DTYPE_FLOAT16, /*has_residual=*/false, 256,
                                p));
  CHECK(std::strcmp(p.symbol, "hipep_native_group_norm_row_f16_b512_c4") == 0);
  CHECK(p.grid_x == 32u && p.block_x == 512u);

  CHECK(hip_ep::plan_group_norm(1, 32, 17, 8, /*channels_last=*/1,
                                HIP_GROUP_NORM_ACT_NONE, 0.0f, 1e-5f,
                                HIP_DTYPE_FLOAT32, /*has_residual=*/true, 256,
                                p));
  CHECK(std::strcmp(p.symbol, "hipep_native_group_norm_fused_res_f32") == 0);

  // MultiHeadAttention BSND flash prefill.
  CHECK(hip_ep::plan_multi_head_attention_bsnd(2, 16, 256, 256, 64, 0.125f, 0,
                                               256, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_mha_bsnd_d64_bkv64_f16") == 0);
  CHECK(p.grid_x == 4u && p.grid_y == 16u && p.grid_z == 2u &&
        p.block_x == 128u);

  // Conv depthwise + direct.
  CHECK(hip_ep::plan_conv(HIP_DTYPE_FLOAT16, 2, 1, 96, 96, 56, 56, 1, 56, 56, 1,
                          7, 7, 1, 1, 1, 1, 3, 3, 0, 1, 1, 1, 96, true, p));
  CHECK(std::strcmp(p.symbol,
                    "hipep_native_conv_depthwise_bias_b256_t4_f16") == 0);

  // Multi-input 16B-coalesced Concat8.
  const int64_t catW[4] = {32 * 80 * 80, 32 * 80 * 80, 32 * 80 * 80,
                           32 * 80 * 80};
  CHECK(hip_ep::plan_concat8(4, catW, 1, 2, 256, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_concat8_b16_i32") == 0);

  // Resize 16B-vectorized nearest + linear.
  CHECK(hip_ep::plan_resize(HIP_DTYPE_FLOAT16, 2, 2, 1, 128, 40, 40, 1, 80, 80,
                            1, /*mode=*/0, /*coord_transform=*/1,
                            /*nearest_mode=*/2, 2.0f, 2.0f, 0.0f, 256, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_resize_nearest_rows_b2_v8") == 0);

  // Pad fast merged 4x kernel.
  const int64_t padIn[4] = {1, 64, 32, 32};
  const int64_t padOut[4] = {1, 64, 34, 34};
  const int64_t padLow[4] = {0, 0, 1, 1};
  CHECK(hip_ep::plan_pad(4, padIn, padOut, padLow, 2, /*pad_mode=*/1,
                         /*has_fill_buffer=*/false, 0, p));
  CHECK(std::strcmp(p.symbol, "hipep_native_pad_fast_m1_b2") == 0);
}

} // namespace

int main() {
  testRmsNormPlanner();
  testSkipRmsNormPlanner();
  testSwigluPlanner();
  testCastSliceGatherRopePlanners();
  testMatmulNbitsAndGqaPlanners();
  testKQuantMoeTokenMajorGqaAndScatterNdPlanners();
  testVisionDiffusionPlanners();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  return 0;
}
