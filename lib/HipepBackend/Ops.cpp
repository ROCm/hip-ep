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
        // Sparse attention's indexer and mask (Qwen3.8, DeepSeek-V4).
        "LIGHTNING_INDEXER",
        "TOP_K_MASK",
        // Its experts' products, and their biases.
        "MUL_MAT_ID",
        "ADD_ID",
        // DeepSeek-V4's and Qwen3.8's hyper-connections.
        "DSV4_HC_PRE",
        "DSV4_HC_POST",
        // Logits padded by a row (llama.cpp's backend sampling).
        "PAD",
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
  // only a cache's rows (SET_ROWS into a view of it).
  if (node.view_src >= 0 && !isView(op) && op != "SET_ROWS")
    return false;
  if (!isDenseType(node.type))
    return false;
  // One plane of picks' rows, and of a mask row or one a row.
  if (op == "TOP_K_MASK" && node.src[0] >= 0 &&
      (node.ne[2] != 1 || node.ne[3] != 1 ||
       (tensorAt(desc, static_cast<size_t>(node.src[0])).ne[1] != 1 &&
        tensorAt(desc, static_cast<size_t>(node.src[0])).ne[1] != node.ne[1])))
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
  // Only GGML's zero padding: the circular one wraps around.
  if (op == "PAD" && node.op_params[8] != 0)
    return false;
  for (int i = 0; i < 10; ++i) {
    const int32_t s = node.src[i];
    if (s < 0 || static_cast<size_t>(s) >= desc.n_tensors)
      continue;
    const int32_t type = tensorAt(desc, static_cast<size_t>(s)).type;
    // The experts' products lower only by packed K-quant experts of f32
    // activations (MulMatIdToHip); a node the compiler refuses costs its
    // whole run.
    if (op == "MUL_MAT_ID" && i < 2) {
      const bool lowered =
          i == 0 ? isKQuantType(type)
                 : hip::ggml::typeName(type).value_or("") == "f32";
      if (!lowered)
        return false;
      continue;
    }
    // A packed weight MUL_MAT multiplies by: the native kernels read its
    // blocks where llama.cpp loaded them.
    if (!isDenseType(type) &&
        !(i == 0 && op == "MUL_MAT" && isKQuantType(type)))
      return false;
  }
  return true;
}

} // namespace hipep_backend
