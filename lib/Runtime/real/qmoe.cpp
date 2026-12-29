/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "../debug_log.h"
#include "../hipdnn_ep_runtime.h"
#include "../op_profile.h"
#include "error_check_macros.h"
#include "hip_custom_kernels.h"
#include "qmoe_expert_cache.h"
#include "runtime_types.h"
#include "zp_unpack_cache.h"

#include <algorithm>
#include <cstdio>
#include <string>

#define HIP_CHECK(cmd) HIP_CHECK_GOTO(cmd, cleanup)

namespace {
struct TileClass {
  int64_t lo, hi, rows;
  bool tiled;
};

struct QMoEScratchLayout {
  int64_t fusion_inter{};
  int64_t k_blocks_fc1{};
  int64_t k_blocks_fc2{};
  int64_t routed_rows{};
  bool grouped{};
  bool fused_decode{};
  bool geglu_fused{};
  int num_tile_classes{};
  size_t off_expert_indices{};
  size_t off_expert_weights{};
  size_t off_fc1_buf{};
  size_t off_act_buf{};
  size_t off_fc2_buf{};
  size_t off_expert_counts{};
  size_t off_expert_offsets{};
  size_t off_sorted_token_ids{};
  size_t off_sorted_weights{};
  size_t off_pair_to_sorted{};
  size_t off_row_groups{};
  size_t off_row_group_count{};
  size_t off_fc1_queue_head{};
  size_t off_fc2_queue_head{};
  size_t off_a_qb_in{};
  size_t off_a_scale_in{};
  size_t off_a_qb_mid{};
  size_t off_a_scale_mid{};
  size_t off_a_sum_in{};
  size_t off_a_sum_mid{};
  size_t off_tile_lists{};
  size_t off_num_tiles{};
  size_t off_row_scale{};
  size_t off_expert_lists{};
  size_t sz_order_ids{};
  size_t off_order_ids{};
  size_t total_scratch{};
  TileClass tile_classes[HIP_QMOE_MAX_ROW_TILE_CLASSES]{};
  int64_t max_class_tiles[HIP_QMOE_MAX_ROW_TILE_CLASSES]{};
  size_t tile_list_off[HIP_QMOE_MAX_ROW_TILE_CLASSES]{};
  QMoEScratchLayout(const QMoEScratchShape &shape, int64_t num_experts,
                    bool offload);
};

// The 64- and 128-row tile classes start above this average routed-row
// count. Use the same boundary when evaluating the maximum layout.
int64_t lastSmallGroupedChunk(const QMoEScratchShape &shape) {
  constexpr int64_t kSmallExpertBytes = int64_t{3} << 19;
  const int64_t intermediate =
      shape.swiglu || shape.geglu ? 2 * shape.intermediate : shape.intermediate;
  const int64_t expertBytes = intermediate * shape.hidden * shape.bits / 8;
  const int64_t minAvg = expertBytes < kSmallExpertBytes ? 64 : 16;
  return minAvg * shape.routing_experts / shape.top_k;
}

QMoEScratchLayout::QMoEScratchLayout(const QMoEScratchShape &shape,
                                     int64_t num_experts, bool offload) {
  const int64_t num_tokens = shape.tokens, hidden_size = shape.hidden;
  const int64_t inter_size = shape.intermediate, k = shape.top_k;
  const int64_t expert_weight_bits = shape.bits, block_size = shape.block;
  const int64_t elem_size = shape.element_bytes;
  const bool swiglu = shape.swiglu, symmetric = shape.symmetric;
  fusion_inter = (swiglu || shape.geglu) ? 2 * inter_size : inter_size;
  k_blocks_fc1 = (hidden_size + block_size - 1) / block_size;
  k_blocks_fc2 = (inter_size + block_size - 1) / block_size;
  routed_rows = num_tokens * k;

  // Grouped prefill: fc1/fc2 run over device-built row-tile lists, one launch
  // per tile class, instead of the ragged persistent GEMM. Experts are tiled
  // by row count: up to 16, 32 and 64 rows as one direct-B small-M tile of
  // that height, and above kGroupedTallRows the LDS-staged WMMA tile, which
  // reads the expert's weights once per 128 rows at full Matrix Core rate
  // (symmetric weights only; zero-point experts keep 64-row direct-B tiles).
  // gfx1151, gpt-oss-120b routing of a 2k prompt in 512-token chunks: 11.8 vs
  // 24.4 ms per layer for the 16/32-row classes over the ragged GEMM. Shapes
  // the small-M kernel cannot run use the ragged GEMM; a class its kernel
  // cannot run folds into the class below.
  constexpr int64_t kGroupedTallRows = 64;
  // Each class is one launch even when empty, since the host does not see the
  // expert counts, and a taller tile only pays off once it is mostly full or
  // saves enough weight reads. So the 64- and 128-row classes run only above
  // an average of kGroupedTallMinAvgRows routed rows per expert, and for
  // experts whose fc1 weights are under kGroupedSmallExpertBytes only above
  // kGroupedTallMinAvgRowsSmall; otherwise those experts stay in the 32-row
  // class.
  const bool many_rows = num_tokens > lastSmallGroupedChunk(shape);
  auto grouped_fits = [&](int64_t tile_rows) {
    return hip_matmul_nbits_wmma_smallm_grouped_supported(
               -1, tile_rows, fusion_inter, hidden_size, expert_weight_bits,
               block_size, elem_size) &&
           hip_matmul_nbits_wmma_smallm_grouped_supported(
               -1, tile_rows, hidden_size, inter_size, expert_weight_bits,
               block_size, elem_size);
  };
  // The row-tile builder stages (classes + 1) ints per expert in 64 KB of LDS.
  grouped = num_tokens > 1 && grouped_fits(16) && grouped_fits(32) &&
            (HIP_QMOE_MAX_ROW_TILE_CLASSES + 1) * num_experts * 4 <= 65536;
  const bool wide = grouped && many_rows && grouped_fits(64);
  const bool tall =
      grouped && many_rows && symmetric &&
      hip_matmul_nbits_wmma_tiled_grouped_supported(fusion_inter, hidden_size,
                                                    expert_weight_bits,
                                                    block_size, elem_size) &&
      hip_matmul_nbits_wmma_tiled_grouped_supported(
          hidden_size, inter_size, expert_weight_bits, block_size, elem_size);
  // Tile classes: (lo, hi] expert row counts (hi < 0: unbounded), tile height
  // and whether the class runs the LDS-staged tile.
  num_tile_classes = 0;
  if (grouped) {
    const int64_t tall_lo = tall ? kGroupedTallRows : -1;
    tile_classes[num_tile_classes++] = {0, 16, 16, false};
    tile_classes[num_tile_classes++] = {16, wide ? 32 : tall_lo, 32, false};
    if (wide)
      tile_classes[num_tile_classes++] = {32, tall_lo, 64, false};
    if (tall)
      tile_classes[num_tile_classes++] = {
          kGroupedTallRows, -1, HIP_MATMUL_NBITS_TILED_GROUPED_ROWS, true};
  }
  // List capacities (see hip_qmoe_build_row_tile_classes).
  for (int c = 0; c < num_tile_classes; c++) {
    const TileClass &tc = tile_classes[c];
    const int64_t experts = std::min(num_experts, routed_rows / (tc.lo + 1));
    max_class_tiles[c] = tc.hi >= 0 && tc.hi <= tc.rows
                             ? experts
                             : routed_rows / tc.rows + experts;
  }

  // Per-state grow-on-demand scratch in place of 8 hipMalloc/8 hipFree per
  // call. Sub-buffers are 64-byte aligned (matches GPU pool alignment, gives
  // each sub-buffer its own cache line). The buffer grows when num_tokens /
  // sizes exceed the cached capacity, never shrinks; freed in state cleanup.
  auto align_up_64 = [](size_t s) -> size_t { return (s + 63) & ~size_t(63); };
  size_t sz_expert_indices = align_up_64(num_tokens * k * sizeof(int32_t));
  size_t sz_expert_weights = align_up_64(num_tokens * k * elem_size);
  size_t sz_fc1_buf = align_up_64(routed_rows * fusion_inter * elem_size);
  // Fused decode (num_tokens == 1) reuses act_buf and fc2_buf as the [k,
  // inter] activation slots and [k, hidden] per-expert output slots needed
  // by hip_qmoe_decode_fused (gather/scatter happen inline inside the
  // kernel, indexed by expert_indices). For num_tokens > 1 the multi-pass
  // path uses [num_tokens, ...] sizing. Take the max so the per-state
  // scratch is never under-sized regardless of which path runs. The fused
  // gated decode paths use fp32 slots.
  const int64_t act_slots = std::max<int64_t>(routed_rows, k);
  fused_decode = num_tokens <= hipdnn_ep_qmoe_fused_max_tokens() && swiglu;
  geglu_fused =
      shape.geglu && !offload && num_tokens == 1 && k <= num_experts &&
      hip_qmoe_decode_geglu_supports_shape(hidden_size, inter_size, k) &&
      expert_weight_bits == 4 && block_size == 32 && elem_size == 2 &&
      !shape.has_bias && symmetric;
  const int64_t fused_slots =
      (fused_decode || geglu_fused) ? num_tokens * k : 0;
  size_t sz_act_buf = align_up_64(
      std::max(static_cast<size_t>(act_slots * inter_size * elem_size),
               static_cast<size_t>(fused_slots * inter_size) * sizeof(float)));
  size_t sz_fc2_buf = align_up_64(
      std::max(static_cast<size_t>(act_slots * hidden_size * elem_size),
               static_cast<size_t>(fused_slots * hidden_size) * sizeof(float)));
  // Per sorted row fc2-input scale written by hip_qmoe_swiglu (prefill).
  size_t sz_row_scale = align_up_64(routed_rows * sizeof(float));
  // Device bucket outputs: per-expert counts/offsets, sorted routed pairs,
  // inverse pair mapping, adaptive <=64-row task descriptors, and two queues.
  size_t sz_expert_counts = align_up_64(num_experts * sizeof(int32_t));
  size_t sz_expert_offsets = align_up_64((num_experts + 1) * sizeof(int32_t));
  size_t sz_sorted_token_ids = align_up_64(num_tokens * k * sizeof(int32_t));
  size_t sz_sorted_weights = align_up_64(num_tokens * k * elem_size);
  size_t sz_pair_to_sorted = align_up_64(routed_rows * sizeof(int32_t));
  size_t sz_row_groups = align_up_64(routed_rows * 4 * sizeof(int32_t));
  size_t sz_row_group_count = align_up_64(sizeof(int32_t));
  size_t sz_fc1_queue_head = align_up_64(sizeof(uint32_t));
  size_t sz_fc2_queue_head = align_up_64(sizeof(uint32_t));
  // dp4a decode scratch (fused decode only, env-gated): int8-quantized
  // activations + per-group fp32 scales for the fc1 input ([hidden]) and the
  // fc2 slot activations ([k, inter]). Sized unconditionally (a few KB) so the
  // offset layout is identical whether or not dp4a runs; the fp path ignores
  // them. k_blocks_fc1 == n_blk_in, k_blocks_fc2 == n_blk_mid.
  // A fused burst quantizes all of its tokens at once, so these scale with
  // num_tokens.
  size_t sz_a_qb_in = align_up_64(num_tokens * hidden_size * sizeof(int8_t));
  size_t sz_a_scale_in = align_up_64(num_tokens * k_blocks_fc1 * sizeof(float));
  size_t sz_a_qb_mid =
      align_up_64(num_tokens * k * inter_size * sizeof(int8_t));
  size_t sz_a_scale_mid =
      align_up_64(num_tokens * k * k_blocks_fc2 * sizeof(float));
  // W2A8 decode: int8 sums per 64-element chunk of the same activations.
  size_t sz_a_sum_in =
      align_up_64(num_tokens * (hidden_size / 64) * sizeof(int32_t));
  size_t sz_a_sum_mid =
      align_up_64(num_tokens * k * (inter_size / 64) * sizeof(int32_t));
  // Grouped prefill only: the row-tile lists (3 int32 per tile) and their
  // device-side lengths.
  size_t sz_tile_lists = 0;
  for (int c = 0; c < num_tile_classes; c++) {
    tile_list_off[c] = sz_tile_lists;
    sz_tile_lists += align_up_64(max_class_tiles[c] * 3 * sizeof(int32_t));
  }
  size_t sz_num_tiles =
      grouped ? align_up_64(num_tile_classes * sizeof(int32_t)) : 0;

  // Expert-major dp4a bursts keep a list of distinct experts and their slots.
  size_t sz_expert_lists =
      align_up_64((1 + 10 * num_tokens * k) * sizeof(int32_t));

  off_expert_indices = 0;
  off_expert_weights = off_expert_indices + sz_expert_indices;
  off_fc1_buf = off_expert_weights + sz_expert_weights;
  // Grouped prefill consumes every FC1 row before FC2 writes any row.
  // Keep this alias in the layout used by both admission and execution.
  const bool share_fc = grouped && !fused_decode;
  const size_t fc1_span =
      share_fc ? std::max(sz_fc1_buf, sz_fc2_buf) : sz_fc1_buf;
  off_act_buf = off_fc1_buf + fc1_span;
  const size_t end_act_buf = off_act_buf + sz_act_buf;
  off_fc2_buf = share_fc ? off_fc1_buf : end_act_buf;
  off_expert_counts = end_act_buf + (share_fc ? 0 : sz_fc2_buf);
  off_expert_offsets = off_expert_counts + sz_expert_counts;
  off_sorted_token_ids = off_expert_offsets + sz_expert_offsets;
  off_sorted_weights = off_sorted_token_ids + sz_sorted_token_ids;
  off_pair_to_sorted = off_sorted_weights + sz_sorted_weights;
  off_row_groups = off_pair_to_sorted + sz_pair_to_sorted;
  off_row_group_count = off_row_groups + sz_row_groups;
  off_fc1_queue_head = off_row_group_count + sz_row_group_count;
  off_fc2_queue_head = off_fc1_queue_head + sz_fc1_queue_head;
  off_a_qb_in = off_fc2_queue_head + sz_fc2_queue_head;
  off_a_scale_in = off_a_qb_in + sz_a_qb_in;
  off_a_qb_mid = off_a_scale_in + sz_a_scale_in;
  off_a_scale_mid = off_a_qb_mid + sz_a_qb_mid;
  off_a_sum_in = off_a_scale_mid + sz_a_scale_mid;
  off_a_sum_mid = off_a_sum_in + sz_a_sum_in;
  off_tile_lists = off_a_sum_mid + sz_a_sum_mid;
  off_num_tiles = off_tile_lists + sz_tile_lists;
  off_row_scale = off_num_tiles + sz_num_tiles;
  off_expert_lists = off_row_scale + sz_row_scale;
  // Routed expert ids kept for the prefill reduce's order once the hook has
  // rewritten d_expert_indices to slot rows.
  sz_order_ids =
      offload && !fused_decode ? align_up_64(routed_rows * sizeof(int32_t)) : 0;
  off_order_ids = off_expert_lists + sz_expert_lists;
  total_scratch = off_order_ids + sz_order_ids;
}
} // namespace

size_t QMoEScratchShape::bytes(int64_t experts, bool offload) const {
  return QMoEScratchLayout(*this, experts, offload).total_scratch;
}

// A short fused burst can have a larger fp32 activation/output footprint
// than the next prefill length. Within each dispatch range the row-sized
// spans grow monotonically. Include single-token GeGLU as a separate case.
size_t QMoEScratchShape::peakBytes(int64_t experts, bool offload) const {
  size_t peak = bytes(experts, offload);
  const auto consider = [&](int64_t boundary) {
    if (boundary > 0 && boundary < tokens) {
      auto query = *this;
      query.tokens = boundary;
      peak = std::max(peak, query.bytes(experts, offload));
    }
  };
  consider(1);
  consider(hipdnn_ep_qmoe_fused_max_tokens());
  consider(lastSmallGroupedChunk(*this));
  return peak;
}

static int hipdnn_ep_qmoe_run(
    RuntimeState *state, const void *input, const void *router_probs,
    const void *router_weights, const void *fc1_weights, const void *fc1_scales,
    const void *fc1_bias, const void *fc2_weights, const void *fc2_scales,
    const void *fc2_bias, const void *fc3_weights, const void *fc3_scales,
    const void *fc3_bias, const void *fc1_zero_points,
    const void *fc2_zero_points, const void *fc3_zero_points, void *output,
    int64_t num_tokens, int64_t hidden_size, int64_t inter_size,
    int64_t num_experts, int64_t k, int64_t expert_weight_bits,
    int64_t block_size, int64_t swiglu_fusion, int64_t activation_type,
    float activation_alpha, float activation_beta, float swiglu_limit,
    int64_t normalize_routing_weights, int64_t elem_size,
    const void *correction_bias, int64_t routing_type,
    float routed_scaling_factor, float routing_norm_eps,
    const QMoEExpertHook *hook) {
  OP_PROFILE(
      "qmoe",
      [&] {
        char b[64];
        snprintf(b, sizeof(b), "%lldx%lldx%lld,e=%lld", (long long)num_tokens,
                 (long long)hidden_size, (long long)inter_size,
                 (long long)num_experts);
        return std::string(b);
      },
      state);
  if (!state || !input || !router_probs || !output) {
    fprintf(stderr, "error: wrap_qmoe: null argument\n");
    return -1;
  }

  const bool swiglu = activation_type == HIPDNN_EP_QMOE_ACTIVATION_SWIGLU;
  const bool geglu = activation_type == HIPDNN_EP_QMOE_ACTIVATION_GEGLU;
  const bool relu2 = activation_type == HIPDNN_EP_QMOE_ACTIVATION_RELU2;
  if (!hip_ep::isQMoEActivationSupported(activation_type, swiglu_fusion)) {
    fprintf(stderr,
            "error: wrap_qmoe: unsupported swiglu_fusion=%lld "
            "activation_type=%lld\n",
            (long long)swiglu_fusion, (long long)activation_type);
    return -1;
  }

  const bool sigmoid_bias = routing_type == HIPDNN_EP_QMOE_ROUTING_SIGMOID_BIAS;
  if ((routing_type != HIPDNN_EP_QMOE_ROUTING_SOFTMAX && !sigmoid_bias) ||
      (sigmoid_bias && (!correction_bias || router_weights))) {
    fprintf(stderr,
            "error: wrap_qmoe: invalid routing_type=%lld (correction_bias=%s, "
            "router_weights=%s)\n",
            (long long)routing_type, correction_bias ? "yes" : "null",
            router_weights ? "yes" : "null");
    return -1;
  }

  if (fc3_weights || fc3_scales || fc3_bias || fc3_zero_points) {
    fprintf(stderr, "error: wrap_qmoe: fc3 (unfused SwiGLU) not supported, "
                    "use swiglu_fusion=1\n");
    return -1;
  }

  RUNTIME_DEBUG_LOG("[REAL] wrap_qmoe(tokens=%lld, hidden=%lld, inter=%lld, "
                    "experts=%lld, k=%lld, bits=%lld, block=%lld, elem=%lld)\n",
                    (long long)num_tokens, (long long)hidden_size,
                    (long long)inter_size, (long long)num_experts, (long long)k,
                    (long long)expert_weight_bits, (long long)block_size,
                    (long long)elem_size);

  // Routing picks among the model's experts; everything after it indexes the
  // hook's slot rows instead.
  const int64_t routing_experts = num_experts;
  if (hook) {
    if (fc1_zero_points || fc2_zero_points || hook->num_slots < num_experts) {
      fprintf(stderr, "wrap_qmoe: expert offload needs no zero points and at "
                      "least num_experts slots\n");
      return -1;
    }
    num_experts = hook->num_slots;
  }

  void *stream = hipdnn_ep_state_get_stream(state);
  if (!stream) {
    fprintf(stderr, "error: wrap_qmoe: null stream\n");
    return -1;
  }

  int result = 0;

  const QMoEScratchShape shape{num_tokens,
                               hidden_size,
                               inter_size,
                               k,
                               expert_weight_bits,
                               block_size,
                               elem_size,
                               routing_experts,
                               swiglu,
                               geglu,
                               !fc1_zero_points && !fc2_zero_points,
                               fc1_bias || fc2_bias};
  // Routing, offload and reduction reuse the same stream and scratch layout.
  const QMoEScratchLayout layout(shape, num_experts, hook != nullptr);
  if (const int status =
          hipdnn_ep_state_ensure_workspace(state, layout.total_scratch);
      status != 0) {
    RUNTIME_DEBUG_LOG("wrap_qmoe: ensure_workspace(%zu) failed\n",
                      layout.total_scratch);
    return status;
  }
  char *scratch_base =
      static_cast<char *>(hipdnn_ep_state_get_workspace(state));
  void *d_expert_indices = scratch_base + layout.off_expert_indices;
  void *d_expert_weights = scratch_base + layout.off_expert_weights;
  void *d_fc1_buf = scratch_base + layout.off_fc1_buf;
  void *d_act_buf = scratch_base + layout.off_act_buf;
  void *d_fc2_buf = scratch_base + layout.off_fc2_buf;
  int32_t *d_expert_counts =
      reinterpret_cast<int32_t *>(scratch_base + layout.off_expert_counts);
  int32_t *d_expert_offsets =
      reinterpret_cast<int32_t *>(scratch_base + layout.off_expert_offsets);
  int32_t *d_sorted_token_ids =
      reinterpret_cast<int32_t *>(scratch_base + layout.off_sorted_token_ids);
  char *d_sorted_weights = scratch_base + layout.off_sorted_weights;
  int32_t *d_pair_to_sorted =
      reinterpret_cast<int32_t *>(scratch_base + layout.off_pair_to_sorted);
  int32_t *d_row_groups =
      reinterpret_cast<int32_t *>(scratch_base + layout.off_row_groups);
  int32_t *d_row_group_count =
      reinterpret_cast<int32_t *>(scratch_base + layout.off_row_group_count);
  uint32_t *d_fc1_queue_head =
      reinterpret_cast<uint32_t *>(scratch_base + layout.off_fc1_queue_head);
  uint32_t *d_fc2_queue_head =
      reinterpret_cast<uint32_t *>(scratch_base + layout.off_fc2_queue_head);
  void *d_a_qb_in = scratch_base + layout.off_a_qb_in;
  void *d_a_scale_in = scratch_base + layout.off_a_scale_in;
  void *d_a_qb_mid = scratch_base + layout.off_a_qb_mid;
  void *d_a_scale_mid = scratch_base + layout.off_a_scale_mid;
  void *d_a_sum_in = scratch_base + layout.off_a_sum_in;
  void *d_a_sum_mid = scratch_base + layout.off_a_sum_mid;
  void *d_tile_lists[HIP_QMOE_MAX_ROW_TILE_CLASSES] = {};
  for (int c = 0; c < layout.num_tile_classes; c++)
    d_tile_lists[c] =
        scratch_base + layout.off_tile_lists + layout.tile_list_off[c];
  int32_t *d_num_tiles =
      reinterpret_cast<int32_t *>(scratch_base + layout.off_num_tiles);
  // relu2 activations are stored unscaled, so only SwiGLU has row scales.
  void *d_row_scale = swiglu ? scratch_base + layout.off_row_scale : nullptr;
  void *d_order_ids =
      layout.sz_order_ids ? scratch_base + layout.off_order_ids : nullptr;

  RUNTIME_DEBUG_LOG("[REAL] wrap_qmoe: %s routing(tokens=%lld, experts=%lld, "
                    "k=%lld, normalize=%lld, router_weights=%s)\n",
                    sigmoid_bias ? "sigmoid_bias" : "topk",
                    (long long)num_tokens, (long long)routing_experts,
                    (long long)k, (long long)normalize_routing_weights,
                    router_weights ? "yes" : "no");
  if (sigmoid_bias) {
    OP_ROCTX_MARK("hip_ep.op.qmoe.route.sigmoid_bias");
    HIP_CHECK(hip_qmoe_sigmoid_bias_routing(
        stream, router_probs, correction_bias, d_expert_indices,
        d_expert_weights, num_tokens, routing_experts, k,
        normalize_routing_weights, routed_scaling_factor, routing_norm_eps,
        elem_size));
  } else {
    OP_ROCTX_MARK("hip_ep.op.qmoe.route.topk");
    HIP_CHECK(hip_qmoe_topk_routing(stream, router_probs, router_weights,
                                    d_expert_indices, d_expert_weights,
                                    num_tokens, routing_experts, k,
                                    normalize_routing_weights, elem_size));
  }

  if (hook) {
    const void *pools[6] = {};
    if (hook->prepare(hook->ctx, d_expert_indices, d_order_ids, num_tokens, k,
                      pools) != 0) {
      fprintf(stderr, "wrap_qmoe: expert offload prepare failed\n");
      return -1;
    }
    fc1_weights = pools[0];
    fc1_scales = pools[1];
    fc1_bias = pools[2];
    fc2_weights = pools[3];
    fc2_scales = pools[4];
    fc2_bias = pools[5];
  }

  if (layout.geglu_fused) {
    OP_ROCTX_MARK("hip_ep.op.qmoe.decode.geglu_fused");
    HIP_CHECK(hip_qmoe_decode_geglu(
        stream, input, d_expert_indices, d_expert_weights, fc1_weights,
        fc1_scales, fc2_weights, fc2_scales, d_fc2_buf, d_act_buf, output,
        hidden_size, inter_size, k, activation_alpha, activation_beta,
        swiglu_limit));
    return 0;
  }

  // Fused path: one token's MoE collapses to three back-to-back kernel
  // launches (FC1+SwiGLU, FC2, weighted reduce) with zero D2H,
  // hipStreamSynchronize, or host-side bucketing. d_act_buf is reused as the
  // [k, inter] activation slots, d_fc2_buf as the [k, hidden] per-expert
  // output slots (gather/scatter happen inline via expert_indices).
  //
  // A burst up to hipdnn_ep_qmoe_fused_max_tokens() is served a token at a
  // time (speculative verify widths); wider bursts take the grouped path
  // below. Each iteration is independent -- one token's k experts reduced
  // into that token's output row -- and iterations are serialized on the
  // stream, so the k-slot buffers are reused across iterations.
  if (layout.fused_decode) {
    // 2-bit experts: W2A8 dp4a, the whole burst in one set of launches.
    const bool dp4a_u2 =
        expert_weight_bits == 2 && hipdnn_ep_matmul_dp4a_enabled() &&
        hipdnn_ep_qmoe_dp4a_u2_enabled() && elem_size == 2 &&
        block_size >= 64 && block_size <= 512 &&
        hidden_size % block_size == 0 && inter_size % block_size == 0;
    if (dp4a_u2) {
      OP_ROCTX_MARK("hip_ep.op.qmoe.decode.dp4a_u2");
      // HIPDNN_EP_QMOE_BURST=0 gives each token its own launches, as on the
      // 4-bit path.
      const int64_t step = hipdnn_ep_qmoe_burst_enabled() ? num_tokens : 1;
      for (int64_t t = 0; t < num_tokens; t += step) {
        HIP_CHECK(hip_qmoe_decode_fused_dp4a_u2(
            stream,
            static_cast<const char *>(input) + t * hidden_size * elem_size,
            static_cast<const char *>(d_expert_indices) +
                t * k * sizeof(int32_t),
            static_cast<const char *>(d_expert_weights) + t * k * elem_size,
            fc1_weights, fc1_scales, fc1_zero_points, fc1_bias, fc2_weights,
            fc2_scales, fc2_zero_points, fc2_bias, d_fc2_buf, d_act_buf,
            static_cast<char *>(output) + t * hidden_size * elem_size,
            d_a_qb_in, d_a_scale_in, d_a_sum_in, d_a_qb_mid, d_a_scale_mid,
            d_a_sum_mid, hidden_size, inter_size, k, block_size,
            activation_alpha, activation_beta, swiglu_limit, step));
      }
      return 0;
    }
    // W4A8 dp4a decode variant (env-gated). Requires fp16 and 32-aligned
    // block_size / hidden / inter (all true for the MoE targets: block_size
    // 32, hidden/inter multiples of 32). Quantizes the shared input + the k
    // slot activations to int8 once, then runs the fc1/fc2 GEMVs via sudot4.
    // Falls through to the fp fused path otherwise.
    const bool dp4a_ok = expert_weight_bits == 4 &&
                         hipdnn_ep_matmul_dp4a_enabled() && elem_size == 2 &&
                         block_size > 0 && (block_size % 32 == 0) &&
                         (hidden_size % 32 == 0) && (inter_size % 32 == 0);
    RUNTIME_DEBUG_LOG("[REAL] wrap_qmoe: fused decode%s path (tokens=%lld, "
                      "k=%lld)\n",
                      dp4a_ok ? " dp4a" : "", (long long)num_tokens,
                      (long long)k);
    // dp4a serves the whole burst in one set of launches (T*k slots in
    // flight instead of k), which keeps more of the GPU busy per launch.
    if (dp4a_ok && hipdnn_ep_qmoe_burst_enabled()) {
      OP_ROCTX_MARK("hip_ep.op.qmoe.decode.dp4a_burst");
      HIP_CHECK(hip_qmoe_decode_fused_dp4a_experts(
          stream, input, d_expert_indices, d_expert_weights, fc1_weights,
          fc1_scales, fc1_zero_points, fc1_bias, fc2_weights, fc2_scales,
          fc2_zero_points, fc2_bias, d_fc2_buf, d_act_buf, output, d_a_qb_in,
          d_a_scale_in, d_a_qb_mid, d_a_scale_mid, hidden_size, inter_size, k,
          block_size, activation_alpha, activation_beta, swiglu_limit,
          elem_size, num_tokens, scratch_base + layout.off_expert_lists,
          hipdnn_ep_qmoe_expert_major()));
      return 0;
    }
    OP_ROCTX_MARK(dp4a_ok ? "hip_ep.op.qmoe.decode.dp4a"
                          : "hip_ep.op.qmoe.decode.fp");
    for (int64_t t = 0; t < num_tokens; t++) {
      const void *in_t =
          static_cast<const char *>(input) + t * hidden_size * elem_size;
      void *out_t = static_cast<char *>(output) + t * hidden_size * elem_size;
      const void *idx_t =
          static_cast<const char *>(d_expert_indices) + t * k * sizeof(int32_t);
      const void *wts_t =
          static_cast<const char *>(d_expert_weights) + t * k * elem_size;
      if (dp4a_ok) {
        HIP_CHECK(hip_qmoe_decode_fused_dp4a(
            stream, in_t, idx_t, wts_t, fc1_weights, fc1_scales,
            fc1_zero_points, fc1_bias, fc2_weights, fc2_scales, fc2_zero_points,
            fc2_bias, d_fc2_buf, d_act_buf, out_t, d_a_qb_in, d_a_scale_in,
            d_a_qb_mid, d_a_scale_mid, hidden_size, inter_size, k, block_size,
            activation_alpha, activation_beta, swiglu_limit, elem_size, 1));
      } else {
        HIP_CHECK(hip_qmoe_decode_fused(
            stream, in_t, idx_t, wts_t, fc1_weights, fc1_scales,
            fc1_zero_points, fc1_bias, fc2_weights, fc2_scales, fc2_zero_points,
            fc2_bias, d_fc2_buf, d_act_buf, out_t, hidden_size, inter_size, k,
            expert_weight_bits, block_size, activation_alpha, activation_beta,
            swiglu_limit, elem_size));
      }
    }
    return 0;
  }

  // The com.amd fused relu2 decode has no zero points or bias; those take the
  // general path below, which also handles a single token.
  if (num_tokens == 1 && relu2 && !fc1_zero_points && !fc2_zero_points &&
      !fc1_bias && !fc2_bias &&
      hip_qmoe_amd_decode_fused_supported(hidden_size, inter_size, block_size,
                                          expert_weight_bits, elem_size)) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_qmoe: relu2 fused decode path (k=%lld)\n",
                      (long long)k);
    OP_ROCTX_MARK("hip_ep.op.qmoe.decode.relu2");
    HIP_CHECK(hip_qmoe_amd_decode_fused(
        stream, input, d_expert_indices, d_expert_weights, fc1_weights,
        fc1_scales, fc2_weights, fc2_scales, d_act_buf, d_fc2_buf, output,
        hidden_size, inter_size, k, expert_weight_bits, block_size, elem_size));
    return 0;
  }

  // Device-driven prefill path. The bucket launch creates every descriptor
  // consumed below and resets two independent persistent queues. FC1 gathers
  // source token rows through d_sorted_token_ids; FC2 consumes the contiguous
  // sorted activation rows. No expert metadata is copied to the host.
  {
    auto activate = [&]() -> int {
      OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.act");
      if (swiglu)
        return hip_qmoe_swiglu(stream, d_fc1_buf, d_act_buf, d_row_scale,
                               layout.routed_rows, inter_size, activation_alpha,
                               activation_beta, swiglu_limit, elem_size);
      if (geglu)
        return hip_qmoe_geglu(stream, d_fc1_buf, d_act_buf, layout.routed_rows,
                              inter_size, activation_alpha, activation_beta,
                              swiglu_limit, elem_size);
      return hip_qmoe_amd_relu2(stream, d_fc1_buf, d_act_buf,
                                layout.routed_rows, inter_size, elem_size);
    };

    // The small-M kernel and the 2-bit ragged GEMM read the packed zero points
    // directly; only the 4-bit ragged GEMM needs them unpacked.
    const void *fc1_pre_zp_u8 =
        expert_weight_bits == 2 ? fc1_zero_points : nullptr;
    const void *fc2_pre_zp_u8 =
        expert_weight_bits == 2 ? fc2_zero_points : nullptr;
    if (!layout.grouped && expert_weight_bits == 4 &&
        (fc1_zero_points || fc2_zero_points)) {
      hipdnn_ep_real::ZpUnpackCache *zpc =
          hipdnn_ep_real::get_or_create_zp_cache(state);
      if (!zpc) {
        fprintf(stderr,
                "error: wrap_qmoe: failed to create zero-point cache\n");
        return -1;
      }
      if (fc1_zero_points) {
        fc1_pre_zp_u8 = hipdnn_ep_real::lookup_or_unpack_zp_u8(
            *zpc, stream, fc1_zero_points,
            static_cast<int>(num_experts * layout.fusion_inter),
            static_cast<int>(layout.k_blocks_fc1));
        if (!fc1_pre_zp_u8) {
          result = -1;
          goto cleanup;
        }
      }
      if (fc2_zero_points) {
        fc2_pre_zp_u8 = hipdnn_ep_real::lookup_or_unpack_zp_u8(
            *zpc, stream, fc2_zero_points,
            static_cast<int>(num_experts * hidden_size),
            static_cast<int>(layout.k_blocks_fc2));
        if (!fc2_pre_zp_u8) {
          result = -1;
          goto cleanup;
        }
      }
    }

    constexpr int64_t row_group_size = 64;
    // Scaled SwiGLU rows need the bias after the rescale, so the reduce adds
    // it instead of the fc2 GEMM.
    const void *fc2_gemm_bias = d_row_scale ? nullptr : fc2_bias;
    const void *fc2_reduce_bias = d_row_scale ? fc2_bias : nullptr;
    RUNTIME_DEBUG_LOG(
        "[REAL] wrap_qmoe: device %s prefill rows=%lld experts=%lld\n",
        layout.grouped ? "grouped" : "ragged", (long long)layout.routed_rows,
        (long long)num_experts);
    // Bucketing zeroes the sorted-id tail left by routing slots that name no
    // expert, so the fixed-size gather below stays in bounds.
    OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.bucket");
    HIP_CHECK(hip_qmoe_bucket_tokens_ragged(
        stream, d_expert_indices, d_expert_weights, d_expert_counts,
        d_expert_offsets, d_sorted_token_ids, d_sorted_weights,
        d_pair_to_sorted, d_row_groups, d_row_group_count, d_fc1_queue_head,
        d_fc2_queue_head, num_tokens, num_experts, k, row_group_size,
        elem_size));

    if (layout.grouped) {
      OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.row_tiles");
      {
        int64_t lo[HIP_QMOE_MAX_ROW_TILE_CLASSES];
        int64_t hi[HIP_QMOE_MAX_ROW_TILE_CLASSES];
        int64_t rows[HIP_QMOE_MAX_ROW_TILE_CLASSES];
        for (int c = 0; c < layout.num_tile_classes; c++) {
          lo[c] = layout.tile_classes[c].lo;
          hi[c] = layout.tile_classes[c].hi;
          rows[c] = layout.tile_classes[c].rows;
        }
        HIP_CHECK(hip_qmoe_build_row_tile_classes(
            stream, d_expert_counts, num_experts, layout.num_tile_classes, lo,
            hi, rows, d_tile_lists, d_num_tiles));
      }
      // fc1 reads its rows straight from the input through the sorted token
      // ids; fc2 reads the activation rows, already in expert order.
      auto grouped_fc = [&](const void *a, const void *a_row_ids, const void *w,
                            const void *s, const void *zp, const void *b,
                            void *out, int64_t n, int64_t kdim) -> int {
        for (int c = 0; c < layout.num_tile_classes; c++) {
          const TileClass &tc = layout.tile_classes[c];
          const int rc =
              tc.tiled
                  ? hip_matmul_nbits_wmma_tiled_grouped(
                        stream, a, a_row_ids, w, s, b, d_expert_offsets,
                        d_tile_lists[c], d_num_tiles + c, out,
                        layout.max_class_tiles[c], n, kdim, expert_weight_bits,
                        block_size, elem_size)
                  : hip_matmul_nbits_wmma_smallm_grouped(
                        stream, -1, a, a_row_ids, w, s, zp, /*zp_packed_u4=*/1,
                        b, d_expert_offsets, d_tile_lists[c], d_num_tiles + c,
                        out, layout.max_class_tiles[c], tc.rows, n, kdim,
                        expert_weight_bits, block_size, elem_size);
          if (rc != 0)
            return rc;
        }
        return 0;
      };
      OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.fc1");
      HIP_CHECK(grouped_fc(input, d_sorted_token_ids, fc1_weights, fc1_scales,
                           fc1_zero_points, fc1_bias, d_fc1_buf,
                           layout.fusion_inter, hidden_size));
      HIP_CHECK(activate());
      OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.fc2");
      HIP_CHECK(grouped_fc(d_act_buf, nullptr, fc2_weights, fc2_scales,
                           fc2_zero_points, fc2_gemm_bias, d_fc2_buf,
                           hidden_size, inter_size));
      OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.reduce");
      HIP_CHECK(hip_qmoe_reduce_sorted_pairs(
          stream, d_fc2_buf, d_pair_to_sorted, d_expert_indices, d_order_ids,
          d_expert_weights, d_row_scale, fc2_reduce_bias, output, num_tokens,
          hidden_size, k, elem_size));
      return 0;
    }

    OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.fc1_ragged");
    HIP_CHECK(hip_qmoe_ragged_matmul_nbits(
        stream, input, d_sorted_token_ids, d_row_groups, d_row_group_count,
        d_fc1_queue_head, fc1_weights, fc1_scales, fc1_pre_zp_u8, fc1_bias,
        d_fc1_buf, layout.routed_rows, num_experts, layout.fusion_inter,
        hidden_size, expert_weight_bits, block_size, elem_size));

    HIP_CHECK(activate());

    OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.fc2_ragged");
    HIP_CHECK(hip_qmoe_ragged_matmul_nbits(
        stream, d_act_buf, /*input_row_ids=*/nullptr, d_row_groups,
        d_row_group_count, d_fc2_queue_head, fc2_weights, fc2_scales,
        fc2_pre_zp_u8, fc2_gemm_bias, d_fc2_buf, layout.routed_rows,
        num_experts, hidden_size, inter_size, expert_weight_bits, block_size,
        elem_size));

    OP_ROCTX_MARK("hip_ep.op.qmoe.prefill.reduce");
    HIP_CHECK(hip_qmoe_reduce_sorted_pairs(
        stream, d_fc2_buf, d_pair_to_sorted, d_expert_indices, d_order_ids,
        d_expert_weights, d_row_scale, fc2_reduce_bias, output, num_tokens,
        hidden_size, k, elem_size));
    return 0;
  }

cleanup:
  if (result == 0) {
    RUNTIME_DEBUG_LOG("[REAL] wrap_qmoe: completed successfully\n");
  }
  return result;
}

static int flagFailure(RuntimeState *state, int status) {
  if (status != 0) {
    hipdnn_ep_state_set_error_flag(state, status);
  }
  return status;
}

int wrap_qmoe(RuntimeState *state, const void *input, const void *router_probs,
              const void *router_weights, const void *fc1_weights,
              const void *fc1_scales, const void *fc1_bias,
              const void *fc2_weights, const void *fc2_scales,
              const void *fc2_bias, const void *fc3_weights,
              const void *fc3_scales, const void *fc3_bias,
              const void *fc1_zero_points, const void *fc2_zero_points,
              const void *fc3_zero_points, void *output, int64_t num_tokens,
              int64_t hidden_size, int64_t inter_size, int64_t num_experts,
              int64_t k, int64_t expert_weight_bits, int64_t block_size,
              int64_t swiglu_fusion, int64_t activation_type,
              float activation_alpha, float activation_beta, float swiglu_limit,
              int64_t normalize_routing_weights, int64_t elem_size,
              const void *correction_bias, int64_t routing_type,
              float routed_scaling_factor, float routing_norm_eps,
              const hipdnn_qmoe_offload_t *offload) {
  // Both cache admission and execution use these dimensions to size scratch.
  if (expert_weight_bits != 2 && expert_weight_bits != 4) {
    fprintf(stderr, "error: wrap_qmoe: expert_weight_bits must be 2 or 4\n");
    return offload ? flagFailure(state, -1) : -1;
  }
  if (block_size < 32 || (block_size & (block_size - 1)) != 0) {
    fprintf(stderr, "error: wrap_qmoe: block_size must be a power of two and "
                    "at least 32\n");
    return offload ? flagFailure(state, -1) : -1;
  }
  if (hidden_size <= 0 || inter_size <= 0 || num_experts <= 0 || k <= 0 ||
      num_tokens <= 0 || elem_size <= 0) {
    fprintf(
        stderr,
        "error: wrap_qmoe: invalid sizes (tokens=%lld hidden=%lld inter=%lld "
        "experts=%lld k=%lld elem=%lld)\n",
        (long long)num_tokens, (long long)hidden_size, (long long)inter_size,
        (long long)num_experts, (long long)k, (long long)elem_size);
    return offload ? flagFailure(state, -1) : -1;
  }
  auto run = [&](const void *const tables[6], const QMoEExpertHook *hook) {
    return hipdnn_ep_qmoe_run(
        state, input, router_probs, router_weights, tables[0], tables[1],
        tables[2], tables[3], tables[4], tables[5], fc3_weights, fc3_scales,
        fc3_bias, fc1_zero_points, fc2_zero_points, fc3_zero_points, output,
        num_tokens, hidden_size, inter_size, num_experts, k, expert_weight_bits,
        block_size, swiglu_fusion, activation_type, activation_alpha,
        activation_beta, swiglu_limit, normalize_routing_weights, elem_size,
        correction_bias, routing_type, routed_scaling_factor, routing_norm_eps,
        hook);
  };
  if (!offload) {
    const void *const tables[6] = {fc1_weights, fc1_scales, fc1_bias,
                                   fc2_weights, fc2_scales, fc2_bias};
    return run(tables, nullptr);
  }
  const QMoEScratchShape shape{
      num_tokens,
      hidden_size,
      inter_size,
      k,
      expert_weight_bits,
      block_size,
      elem_size,
      num_experts,
      activation_type == HIPDNN_EP_QMOE_ACTIVATION_SWIGLU,
      activation_type == HIPDNN_EP_QMOE_ACTIVATION_GEGLU,
      !fc1_zero_points && !fc2_zero_points,
      offload->constants[2] >= 0 || offload->constants[5] >= 0};
  using Run = decltype(run);
  const int rc = qmoe_expert_cache_run(
      state, offload, num_experts, shape,
      [](void *ctx, const void *const tables[6], const QMoEExpertHook *hook) {
        return (*static_cast<Run *>(ctx))(tables, hook);
      },
      &run);
  return flagFailure(state, rc);
}
