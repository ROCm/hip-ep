/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Ops.h"

#include "Graph.h"

#include "hip/Conversion/GgmlToHip/PackedMatmulAdmission.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Dialect/IR/HipKQuant.h"
#include "hip/Frontend/Ggml/GgmlTensor.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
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

/// A weight MUL_MAT multiplies by as llama.cpp stored it: the formats the
/// native kernels read (HIP_KQUANT_FORMATS), and the block encodings the
/// compiler lowers through hip.matmul_packed on this device
/// (|packedEncodings|).
bool isMultiplicableWeightType(int32_t type,
                               const llvm::StringSet<> &packedEncodings) {
  if (isKQuantType(type))
    return true;
  return packedEncodings.contains(hip::ggml::typeName(type).value_or(""));
}

/// Why a MUL_MAT by a packed weight that only a compiler backend reads (no
/// native kernel does) would not lower to hip.matmul_packed; null when
/// it would. Uses the lowering's own checks (PackedMatmulAdmission.h), so a
/// node admitted here never fails its split.
std::optional<llvm::StringRef>
packedMatmulRefusal(const hipep_backend_split_desc &desc,
                    const hipep_backend_tensor_desc &node,
                    const llvm::StringSet<> &packedEncodings) {
  if (node.src[0] < 0 || node.src[1] < 0 ||
      static_cast<size_t>(node.src[0]) >= desc.n_tensors ||
      static_cast<size_t>(node.src[1]) >= desc.n_tensors)
    return "missing operand";
  const hipep_backend_tensor_desc &weight =
      tensorAt(desc, static_cast<size_t>(node.src[0]));
  const hipep_backend_tensor_desc &activations =
      tensorAt(desc, static_cast<size_t>(node.src[1]));
  const std::string encoding = hip::ggml::typeName(weight.type).value_or("");
  const auto block = mlir::hip::getBlockEncoding(encoding);
  mlir::hip::PackedMatmulOperands operands;
  operands.encoding = encoding;
  // GGML_OP_MUL_MAT: op_params[0] is the precision (GGML_PREC_DEFAULT = 0),
  // op_params[1] the hint.
  operands.defaultPrecision = node.op_params[0] == 0;
  operands.hint = node.op_params[1];
  llvm::copy(weight.ne, operands.weight.begin());
  llvm::copy(activations.ne, operands.activations.begin());
  operands.weightIsModelConstant = weight.role == HIPEP_BACKEND_ROLE_WEIGHT;
  operands.weightRowsDense =
      block && weight.view_src < 0 && weight.nb[0] == block->blockBytes &&
      weight.nb[1] ==
          static_cast<uint64_t>(weight.ne[0] / block->blockElements) *
              block->blockBytes;
  const bool f32 =
      hip::ggml::typeName(activations.type).value_or("") == "f32" &&
      hip::ggml::typeName(node.type).value_or("") == "f32";
  operands.activationsDenseF32 =
      f32 && activations.nb[0] == 4 &&
      activations.nb[1] == static_cast<uint64_t>(activations.ne[0]) * 4 &&
      node.nb[0] == 4 && node.nb[1] == static_cast<uint64_t>(node.ne[0]) * 4;
  return mlir::hip::packedMatmulRefusal(
      operands, [&](llvm::StringRef e) { return packedEncodings.contains(e); });
}

/// HIPEP_BACKEND_LOG=1 prints why a node is refused.
void logRefusal(const hipep_backend_tensor_desc &node, llvm::StringRef reason) {
  const char *log = std::getenv("HIPEP_BACKEND_LOG");
  if (log != nullptr && std::strcmp(log, "0") != 0)
    std::fprintf(stderr, "hipep_backend: %s %s refused: %.*s\n",
                 node.op ? node.op : "?", node.name ? node.name : "",
                 static_cast<int>(reason.size()), reason.data());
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
  const std::vector<std::string> encodings =
      mlir::hip::getPackedMatmulEncodings();
  llvm::StringSet<> packedEncodings;
  packedEncodings.insert(encodings.begin(), encodings.end());
  return supports(desc, packedEncodings);
}

bool supports(const hipep_backend_split_desc &desc,
              const llvm::StringSet<> &packedEncodings) {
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
  // The HIP lowering takes no MUL_MAT with another precision or a hint
  // (MulMatToHip), whatever its weight.
  if (op == "MUL_MAT") {
    if (std::optional<llvm::StringRef> reason =
            mlir::hip::mulMatParameterRefusal(node.op_params[0] == 0,
                                              node.op_params[1])) {
      logRefusal(node, *reason);
      return false;
    }
  }
  // A product by a packed weight only a compiler backend reads: only where
  // the lowering takes it. The native kernels keep their own checks.
  if (op == "MUL_MAT" && node.src[0] >= 0 &&
      static_cast<size_t>(node.src[0]) < desc.n_tensors) {
    const int32_t type = tensorAt(desc, static_cast<size_t>(node.src[0])).type;
    if (!isDenseType(type) && !isKQuantType(type)) {
      if (std::optional<llvm::StringRef> reason =
              packedMatmulRefusal(desc, node, packedEncodings)) {
        logRefusal(node, *reason);
        return false;
      }
    }
    // A product in a native format that a compiler backend also lowers goes
    // to it first, and with a row count known only at run time its compiled
    // code serves every later graph that fits. The backend admits each graph
    // here, so its row count must stay within what the backend's launches
    // fit; the native kernels' own checks do not bound it.
    if (isKQuantType(type) &&
        packedEncodings.contains(hip::ggml::typeName(type).value_or("")) &&
        node.src[1] >= 0 && static_cast<size_t>(node.src[1]) < desc.n_tensors) {
      const int64_t rows =
          tensorAt(desc, static_cast<size_t>(node.src[1])).ne[1];
      const int64_t columns =
          tensorAt(desc, static_cast<size_t>(node.src[0])).ne[1];
      if (std::optional<llvm::StringRef> reason =
              mlir::hip::packedMatmulRowRefusal(rows, columns)) {
        logRefusal(node, *reason);
        return false;
      }
    }
  }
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
    // A packed weight MUL_MAT multiplies by: the kernels read its blocks
    // where llama.cpp loaded them.
    if (!isDenseType(type) &&
        !(i == 0 && op == "MUL_MAT" &&
          isMultiplicableWeightType(type, packedEncodings)))
      return false;
  }
  return true;
}

} // namespace hipep_backend
