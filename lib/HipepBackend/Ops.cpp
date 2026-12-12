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
#include <set>
#include <sstream>
#include <string>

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

bool supports(const hipep_backend_split_desc &desc) {
  if (!compatibilityError(desc).empty() || desc.n_tensors == 0)
    return false;
  const hipep_backend_tensor_desc &node = tensorAt(desc, desc.n_tensors - 1);
  const std::string op = node.op ? node.op : "";
  // A leaf in its buffers (a weight) computes nothing.
  if (op == "NONE")
    return true;
  if (supportedOps().count(op) == 0)
    return false;
  // A write into storage the op does not own is a state the split carries:
  // a cache's rows (SET_ROWS into a view of it), a recurrent state copied
  // into it or zeroed.
  if (node.view_src >= 0 && !isView(op) && op != "SET_ROWS" && op != "CPY" &&
      op != "FILL")
    return false;
  if (!isDenseType(node.type))
    return false;
  // F32 rows, or I32 or F16 ones by one vector of indices (GET_ROWS lowers no
  // other dense type).
  if (op == "GET_ROWS" && node.src[0] >= 0 && node.src[1] >= 0) {
    const hipep_backend_tensor_desc &table =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    const hipep_backend_tensor_desc &indices =
        tensorAt(desc, static_cast<size_t>(node.src[1]));
    const std::string tableType = hip::ggml::typeName(table.type).value_or("");
    if (tableType != "f32" &&
        ((tableType != "i32" && tableType != "f16") || table.ne[2] != 1 ||
         table.ne[3] != 1 || indices.ne[1] != 1 || indices.ne[2] != 1 ||
         indices.ne[3] != 1))
      return false;
  }
  // One plane of picks' rows, and of a mask row or one a row.
  if (op == "TOP_K_MASK" && node.src[0] >= 0 &&
      (node.ne[2] != 1 || node.ne[3] != 1 ||
       (tensorAt(desc, static_cast<size_t>(node.src[0])).ne[1] != 1 &&
        tensorAt(desc, static_cast<size_t>(node.src[0])).ne[1] != node.ne[1])))
    return false;
  // Only GGML's zero padding: the circular one wraps around.
  if (op == "PAD" && node.op_params[8] != 0)
    return false;
  // F32 only, as the lowerings take them.
  if ((op == "UNARY" || op == "FILL" || op == "SQR" || op == "SQRT" ||
       op == "LOG" || op == "POOL_1D") &&
      hip::ggml::typeName(node.type).value_or("") != "f32"
  // The functions hip-ep has: GGML_UNARY_OP_NEG, TANH, SIGMOID, SILU, EXP,
  // SOFTPLUS and ABS.
  // F32 only, as the lowerings take them (FILL F16 too: an attention mask).
  const std::string nodeType = hip::ggml::typeName(node.type).value_or("");
  if (op == "UNARY" && nodeType != "f32"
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
    // Otherwise F32 rows (GET_ROWS lowers no other dense type).
    if (!isKQuantType(table.type) &&
        hip::ggml::typeName(table.type).value_or("") != "f32")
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
