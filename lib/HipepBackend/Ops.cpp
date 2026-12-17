/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Ops.h"

#include "Graph.h"

#include "hip/Dialect/IR/HipKQuant.h"
#include "hip/Frontend/Ggml/GgmlTensor.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <sstream>
#include <string>

namespace {
// a * b for positive a and b, false on int64_t overflow (portable: MSVC has no
// __builtin_mul_overflow).
bool mulPositive(int64_t a, int64_t b, int64_t &out) {
  if (a > std::numeric_limits<int64_t>::max() / b)
    return false;
  out = a * b;
  return true;
}
} // namespace

namespace hipep_backend {
namespace {

bool isDenseType(int32_t type) {
  const std::string name = hip::ggml::typeName(type).value_or("");
  return name == "f32" || name == "f16" || name == "i32" || name == "i64";
}

/// A weight the native packed-weight kernels multiply by as llama.cpp stored
/// it.
bool isKQuantType(int32_t type) {
  const std::optional<std::string> name = hip::ggml::typeName(type);
  return name && mlir::hip::kquant::parseGgmlTypeName(*name).has_value();
}

bool isView(const std::string &op) {
  return op == "VIEW" || op == "RESHAPE" || op == "PERMUTE" ||
         op == "TRANSPOSE";
}

/// HIPEP_BACKEND_VISION=1: a vision encoder's operations are compiled (read
/// on each query, as HIPEP_BACKEND_OPS is not: a test turns it on and off).
bool visionOps() {
  const char *value = std::getenv("HIPEP_BACKEND_VISION");
  return value != nullptr && std::strcmp(value, "1") == 0;
}

const std::set<std::string> &supportedOps() {
  static const std::set<std::string> ops = [] {
    std::set<std::string> all = {
        "ADD",
        "MUL",
        "RMS_NORM",
        "MUL_MAT",
        "ROPE",
        "GLU",
        "GET_ROWS",
        "FLASH_ATTN_EXT",
        "SET_ROWS",
        "VIEW",
        "RESHAPE",
        "PERMUTE",
        "TRANSPOSE",
        // A mixture of experts' routing.
        "SOFT_MAX",
        "ARGSORT",
        "TOP_K",
        "SUM_ROWS",
        "SUB",
        "DIV",
        "SCALE",
        "CLAMP",
        // Its experts' products, and their biases.
        "MUL_MAT_ID",
        "ADD_ID",
        // DeepSeek-V4's and Qwen3.8's hyper-connections.
        "DSV4_HC_PRE",
        "DSV4_HC_POST",
        // Sparse attention's indexer and mask (Qwen3.8, DeepSeek-V4).
        "LIGHTNING_INDEXER",
        "TOP_K_MASK",
        // Logits padded by a row (llama.cpp's backend sampling).
        "PAD",
        // Recurrent layers (Qwen3.5's gated delta rule) and their states.
        "UNARY",
        "CONT",
        "REPEAT",
        "CPY",
        "FILL",
        "CONCAT",
        "SSM_CONV",
        "GATED_DELTA_NET",
        // A recurrent state's snapshot slots, in order (speculative decoding).
        "ARANGE",
        // A Mamba-2 layer's scan.
        "SSM_SCAN",
        // Elementwise functions GGML spells as operations of their own, and
        // the pooling of whole rows (attention temperature tuning, a Mamba
        // block's squared ReLU).
        "SQR",
        "SQRT",
        "LOG",
        "POOL_1D",
    };
    // A vision encoder's operations, opt-in (HIPEP_BACKEND_VISION=1): the
    // encoder is faster than on ggml-hip only with its attention
    // (hip.mha_flash_prefill), its F16 projections in F16 and its unread
    // result exported, which are separate changes. A layer norm without its
    // affine part (GGML spells the scale and the bias as MUL and ADD), a
    // patch embedding's unfold and a position table's bilinear resize
    // (conditions below).
    all.insert({"NORM", "IM2COL", "UPSCALE"});
    const char *filter = std::getenv("HIPEP_BACKEND_OPS");
    if (filter == nullptr || *filter == 0)
      return all;
    std::set<std::string> narrowed;
    std::istringstream names(filter);
    for (std::string name; std::getline(names, name, ',');)
      if (all.count(name) != 0)
        narrowed.insert(name);
    return narrowed;
  }();
  return ops;
}

} // namespace

bool supports(const hipep_backend_split_desc &desc, bool wave64) {
  if (!compatibilityError(desc).empty() || desc.n_tensors == 0)
    return false;
  const hipep_backend_tensor_desc &node = tensorAt(desc, desc.n_tensors - 1);
  const std::string op = node.op ? node.op : "";
  // A leaf in its buffers (a weight) computes nothing.
  if (op == "NONE")
    return true;
  if (supportedOps().count(op) == 0)
    return false;
  if (op == "FLASH_ATTN_EXT" && node.src[3] < 0 && wave64)
    return false;
  if ((op == "NORM" || op == "IM2COL" || op == "UPSCALE") && !visionOps())
    return false;
  // A write into storage the op does not own is a state the split carries:
  // a cache's rows (SET_ROWS into a view of it), a recurrent state copied
  // into it or zeroed.
  if (node.view_src >= 0 && !isView(op) && op != "SET_ROWS" && op != "CPY" &&
      op != "FILL")
    return false;
  if (!isDenseType(node.type))
    return false;
  // One plane of picks' rows, and of a mask row or one a row.
  if (op == "TOP_K_MASK" && node.src[0] >= 0 &&
      (node.ne[2] != 1 || node.ne[3] != 1 ||
       (tensorAt(desc, static_cast<size_t>(node.src[0])).ne[1] != 1 &&
        tensorAt(desc, static_cast<size_t>(node.src[0])).ne[1] != node.ne[1])))
    return false;
  // Only GGML's zero padding: the circular one wraps around.
  if (op == "PAD" && node.op_params[8] != 0)
    return false;
  // F32 only, as the lowerings take them (FILL F16 too: an attention mask).
  const std::string nodeType = hip::ggml::typeName(node.type).value_or("");
  const auto sourceType = [&](int i) -> std::string {
    return node.src[i] < 0
               ? ""
               : hip::ggml::typeName(
                     tensorAt(desc, static_cast<size_t>(node.src[i])).type)
                     .value_or("");
  };
  if ((op == "UNARY" || op == "SQR" || op == "SQRT" || op == "LOG" ||
       op == "POOL_1D" || op == "NORM") &&
      nodeType != "f32")
    return false;
  if (op == "NORM" && sourceType(0) != "f32")
    return false;
  if (op == "FILL" && nodeType != "f32" && nodeType != "f16")
    return false;
  // The functions hip-ep has: GGML_UNARY_OP_ABS, SGN, NEG, TANH, RELU,
  // SIGMOID, GELU, SILU, EXP, SOFTPLUS, GELU_ERF, FLOOR and CEIL.
  if (op == "UNARY") {
    static const std::set<int32_t> kinds = {0,  1,  2,  4,  6,  7, 8,
                                            10, 13, 15, 16, 18, 19};
    if (kinds.count(node.op_params[0]) == 0)
      return false;
  }
  // Unpadded windows that tile dimension zero (GGML_OP_POOL_MAX or _AVG,
  // kernel, stride, padding).
  if (op == "POOL_1D" && node.src[0] >= 0) {
    const int32_t kernel = node.op_params[1];
    if (kernel <= 0 || node.op_params[2] != kernel || node.op_params[3] != 0 ||
        tensorAt(desc, static_cast<size_t>(node.src[0])).ne[0] % kernel != 0)
      return false;
  }
  // An unfold whose windows tile the input: 2-D, strides equal to the
  // kernel's extents, no padding or dilation (op params s0, s1, p0, p1, d0,
  // d1, is_2D). Kernel [KW, KH, C, OC], input [W, H, C, N] of F32 or F16,
  // result [C * KH * KW, W / KW, H / KH, N] of F16 or F32: GGML's window grid,
  // as the lowering requires it.
  if (op == "IM2COL") {
    if (node.src[0] < 0 || node.src[1] < 0)
      return false;
    const hipep_backend_tensor_desc &kernel =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    const hipep_backend_tensor_desc &input =
        tensorAt(desc, static_cast<size_t>(node.src[1]));
    const int32_t *p = node.op_params;
    int64_t window = 0;
    if (p[6] != 1 || p[0] != kernel.ne[0] || p[1] != kernel.ne[1] ||
        p[2] != 0 || p[3] != 0 || p[4] != 1 || p[5] != 1 ||
        (nodeType != "f16" && nodeType != "f32") ||
        (sourceType(1) != "f16" && sourceType(1) != "f32") ||
        kernel.ne[0] <= 0 || kernel.ne[1] <= 0 || kernel.ne[2] <= 0 ||
        kernel.ne[2] != input.ne[2] || input.ne[0] < kernel.ne[0] ||
        input.ne[1] < kernel.ne[1] ||
        !mulPositive(kernel.ne[0], kernel.ne[1], window) ||
        !mulPositive(window, kernel.ne[2], window) ||
        node.ne[0] != window || node.ne[1] != input.ne[0] / kernel.ne[0] ||
        node.ne[2] != input.ne[1] / kernel.ne[1] || node.ne[3] != input.ne[3])
      return false;
  }
  // Bilinear with aligned corners and no antialiasing
  // (GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS), of F32, over
  // dimensions 0 and 1 only.
  if (op == "UPSCALE") {
    if (node.src[0] < 0 || node.op_params[0] != (1 | (1 << 8)) ||
        nodeType != "f32" || sourceType(0) != "f32")
      return false;
    const hipep_backend_tensor_desc &input =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    if (input.ne[2] != node.ne[2] || input.ne[3] != node.ne[3])
      return false;
  }
  // F16 activations by one dense matrix, widened (in GGML graphs F16
  // activations reach MUL_MAT as an unfold's columns: ggml_conv_*).
  if (op == "MUL_MAT" && sourceType(1) == "f16") {
    if (!visionOps() || node.src[0] < 0 || node.src[1] < 0)
      return false;
    const hipep_backend_tensor_desc &weight =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    if ((sourceType(0) != "f16" && sourceType(0) != "f32") ||
        weight.ne[2] != 1 || weight.ne[3] != 1 || nodeType != "f32")
      return false;
  }
  // GGML_ROPE_TYPE_VISION, as the lowering takes it: its pairs span the row,
  // the first section a positive count and the second none or more (each
  // within the pairs), no YaRN, no past, legacy context or offsets, no
  // frequency factors, one batch, and one vector of i32 positions, four per
  // row (op params: n_past 0, n_dims 1, mode 2, legacy context 3, ext_factor
  // 7 as a float, sections 11-14, n_offs 15).
  if (op == "ROPE" && node.op_params[2] == 24) {
    if (!visionOps() || node.src[0] < 0 || node.src[1] < 0 || node.src[2] >= 0)
      return false;
    const hipep_backend_tensor_desc &rows =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    if (sourceType(0) != "f32" || nodeType != "f32" ||
        rows.ne[0] != node.ne[0] || rows.ne[1] != node.ne[1] ||
        rows.ne[2] != node.ne[2] || rows.ne[3] != node.ne[3] ||
        node.op_params[13] < 0 || node.op_params[14] < 0)
      return false;
    const hipep_backend_tensor_desc &positions =
        tensorAt(desc, static_cast<size_t>(node.src[1]));
    const int64_t pairs = node.op_params[1];
    float extension = 0.0f;
    std::memcpy(&extension, &node.op_params[7], sizeof(extension));
    if (pairs <= 0 || node.ne[0] % 2 != 0 || node.ne[0] / 2 != pairs ||
        node.op_params[11] <= 0 || node.op_params[12] < 0 ||
        node.op_params[11] > pairs || node.op_params[12] > pairs ||
        extension != 0.0f || node.op_params[0] != 0 || node.op_params[3] != 0 ||
        node.op_params[15] != 0 || node.ne[3] != 1 || sourceType(1) != "i32" ||
        node.ne[2] > std::numeric_limits<int64_t>::max() / 4 ||
        positions.ne[0] != 4 * node.ne[2] || positions.ne[1] != 1 ||
        positions.ne[2] != 1 || positions.ne[3] != 1)
      return false;
  }
  // F32 and F16 copies between them, and F32 to I32 and back (ggml_cast).
  if (op == "CPY" && node.src[0] >= 0) {
    const std::string from =
        hip::ggml::typeName(
            tensorAt(desc, static_cast<size_t>(node.src[0])).type)
            .value_or("");
    const std::string to = hip::ggml::typeName(node.type).value_or("");
    if (!(from == to || (from == "f32" && (to == "f16" || to == "i32")) ||
          (to == "f32" && (from == "f16" || from == "i32"))))
      return false;
  }
  // A packed table's rows: one table, read where it was loaded, and a vector
  // of indices.
  if (op == "GET_ROWS" && node.src[0] >= 0 && node.src[1] >= 0) {
    const hipep_backend_tensor_desc &table =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    const hipep_backend_tensor_desc &indices =
        tensorAt(desc, static_cast<size_t>(node.src[1]));
    // Otherwise F32 rows, or I32 or F16 ones by one vector of indices
    // (GET_ROWS lowers no other dense type).
    const std::string tableType = hip::ggml::typeName(table.type).value_or("");
    if (!isKQuantType(table.type) && tableType != "f32" &&
        ((tableType != "i32" && tableType != "f16") || table.ne[2] != 1 ||
         table.ne[3] != 1 || indices.ne[1] != 1 || indices.ne[2] != 1 ||
         indices.ne[3] != 1))
      return false;
    if (isKQuantType(table.type) &&
        (std::string(table.op ? table.op : "") != "NONE" ||
         table.view_src >= 0 || table.ne[2] != 1 || table.ne[3] != 1 ||
         indices.ne[1] != 1 || indices.ne[2] != 1 || indices.ne[3] != 1))
      return false;
  }
  // One decay a head (Mamba-2), one state snapshot, and a state row the
  // kernel's wave carries (at most 8 floats a lane).
  if (op == "SSM_SCAN" && node.src[0] >= 0 && node.src[3] >= 0) {
    if (tensorAt(desc, static_cast<size_t>(node.src[3])).ne[0] != 1 ||
        node.op_params[0] != 1 ||
        tensorAt(desc, static_cast<size_t>(node.src[0])).ne[0] > 256)
      return false;
  }
  // A gate per value head, not per channel (KDA), and the kernel's widths.
  if (op == "GATED_DELTA_NET" && node.src[3] >= 0 && node.src[2] >= 0) {
    const hipep_backend_tensor_desc &value =
        tensorAt(desc, static_cast<size_t>(node.src[2]));
    if (tensorAt(desc, static_cast<size_t>(node.src[3])).ne[0] != 1 ||
        (value.ne[0] != 32 && value.ne[0] != 64 && value.ne[0] != 128 &&
         value.ne[0] != 256))
      return false;
  }
  for (int i = 0; i < 10; ++i) {
    const int32_t s = node.src[i];
    if (s < 0 || static_cast<size_t>(s) >= desc.n_tensors)
      continue;
    // A packed weight MUL_MAT (or MUL_MAT_ID, by experts) multiplies by: the
    // native kernels read its blocks where llama.cpp loaded them.
    const int32_t type = tensorAt(desc, static_cast<size_t>(s)).type;
    // A bf16 weight (a multi-token prediction layer's gates) is widened.
    const bool bf16Weight = i == 0 && op == "MUL_MAT" &&
                            hip::ggml::typeName(type).value_or("") == "bf16";
    // A packed table's rows (GET_ROWS), decoded.
    if (!isDenseType(type) && !bf16Weight &&
        !(i == 0 &&
          (op == "MUL_MAT" || op == "MUL_MAT_ID" || op == "GET_ROWS") &&
          isKQuantType(type)))
      return false;
  }
  return true;
}

} // namespace hipep_backend
