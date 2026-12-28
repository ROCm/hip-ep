/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "Ops.h"

#include "Graph.h"

#include "hip/Conversion/GgmlToHip/PackedMatmulAdmission.h"
#include "hip/Dialect/Hip/IR/HipKQuant.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Frontend/Ggml/GgmlTensor.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringSet.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>

namespace hipep_backend {
namespace {

bool isBF16Type(int32_t type) {
  return hip::ggml::typeName(type).value_or("") == "bf16";
}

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
  // GGML_OP_MUL_MAT: op_params[0] is the accumulation's precision,
  // op_params[1] the hint and op_params[3] the activations' precision.
  operands.accumulation = node.op_params[0];
  operands.activationPrecision = node.op_params[3];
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
        // A vision encoder's: its layer norms, its patches, its position
        // embeddings fitted to the image, its pooling.
        "NORM",
        "IM2COL",
        "UPSCALE",
        "POOL_2D",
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
        // Elementwise functions GGML spells as operations of their own, and
        // the pooling of whole rows (attention temperature tuning, a Mamba
        // block's squared ReLU).
        "SQR",
        "SQRT",
        "LOG",
        "POOL_1D",
        // A Mamba-2 layer's scan.
        "SSM_SCAN",
        // A depthwise convolution of one kernel row.
        "CONV_2D_DW",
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
  // F32 rows, or I32 or F16 ones by one vector of indices (GET_ROWS lowers no
  // other dense type).
  if (op == "GET_ROWS" && node.src[0] >= 0 && node.src[1] >= 0) {
    const hipep_backend_tensor_desc &table =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    const hipep_backend_tensor_desc &indices =
        tensorAt(desc, static_cast<size_t>(node.src[1]));
    const std::string tableType = hip::ggml::typeName(table.type).value_or("");
    if (!isKQuantType(table.type) && tableType != "f32" &&
        ((tableType != "i32" && tableType != "f16") || table.ne[2] != 1 ||
         table.ne[3] != 1 || indices.ne[1] != 1 || indices.ne[2] != 1 ||
         indices.ne[3] != 1))
      return false;
  }
  // A product's quantization scales (ggml_mul_mat_ext, ggml_mul_mat_id_ext):
  // F32 and dense, which the emitter multiplies the product by (the weight's)
  // or leaves out (the input's, which cancels).
  if (op == "MUL_MAT" || op == "MUL_MAT_ID") {
    for (int i = op == "MUL_MAT" ? 2 : 3; i < (op == "MUL_MAT" ? 4 : 5); ++i) {
      if (node.src[i] < 0 || static_cast<size_t>(node.src[i]) >= desc.n_tensors)
        continue;
      const hipep_backend_tensor_desc &scale =
          tensorAt(desc, static_cast<size_t>(node.src[i]));
      if (hip::ggml::typeName(scale.type).value_or("") != "f32" ||
          scale.nb[0] != 4 ||
          scale.nb[1] != static_cast<uint64_t>(scale.ne[0]) * 4) {
        logRefusal(node, "a scale that is not dense F32");
        return false;
      }
    }
  }
  // Sources ggml 1.3 adds, which no lowering reads: an attention's bias
  // (ggml_flash_attn_ext_set_bias) and a gated delta rule's replay of pending
  // tokens (ggml_gated_delta_net_ext).
  static const std::map<std::string, int> kFirstUnreadSource = {
      {"MUL_MAT", 4},
      {"MUL_MAT_ID", 5},
      {"FLASH_ATTN_EXT", 6},
      {"GATED_DELTA_NET", 6},
  };
  if (auto it = kFirstUnreadSource.find(op); it != kFirstUnreadSource.end()) {
    for (int i = it->second; i < 10; ++i) {
      if (node.src[i] >= 0) {
        logRefusal(node, "a source the lowering does not read");
        return false;
      }
    }
  }
  // Only GGML's zero padding: the circular one wraps around.
  if (op == "PAD" && node.op_params[8] != 0)
    return false;
  // The precisions and hint the HIP lowering takes: a product it can compute
  // keeping what they ask for (MulMatProducts.h, the table the lowering
  // picks its product by).
  if ((op == "MUL_MAT" || op == "MUL_MAT_ID") && node.src[0] >= 0 &&
      static_cast<size_t>(node.src[0]) < desc.n_tensors) {
    using mlir::hip::MulMatWeight;
    const std::string weight =
        hip::ggml::typeName(
            tensorAt(desc, static_cast<size_t>(node.src[0])).type)
            .value_or("");
    const MulMatWeight kind = weight == "f32"    ? MulMatWeight::F32
                              : weight == "f16"  ? MulMatWeight::F16
                              : weight == "bf16" ? MulMatWeight::BF16
                                                 : MulMatWeight::Quantized;
    if (std::optional<llvm::StringRef> reason =
            mlir::hip::mulMatRefusal(kind, node.op_params[0], node.op_params[3],
                                     op == "MUL_MAT" ? node.op_params[1] : 0)) {
      logRefusal(node, *reason);
      return false;
    }
  }
  // A product by a packed weight only a compiler backend reads: only where
  // the lowering takes it. The native kernels keep their own checks.
  if (op == "MUL_MAT" && node.src[0] >= 0 &&
      static_cast<size_t>(node.src[0]) < desc.n_tensors) {
    const int32_t type = tensorAt(desc, static_cast<size_t>(node.src[0])).type;
    if (!isDenseType(type) && !isKQuantType(type) && !isBF16Type(type)) {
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
  // F32 only, as the lowerings take them (FILL F16 too: an attention mask).
  const std::string nodeType = hip::ggml::typeName(node.type).value_or("");
  if ((op == "UNARY" || op == "SQR" || op == "SQRT" || op == "LOG" ||
       op == "POOL_1D" || op == "NORM" || op == "POOL_2D" || op == "UPSCALE" ||
       op == "CONV_2D_DW") &&
      nodeType != "f32")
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
  // A bilinear interpolation of dimensions zero and one (corners aligned or
  // not), the others carried: hip.resize.
  if (op == "UPSCALE" && node.src[0] >= 0) {
    const hipep_backend_tensor_desc &input =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    constexpr int32_t kBilinear = 1, kAlignCorners = 1 << 8;
    if ((node.op_params[0] & ~kAlignCorners) != kBilinear ||
        input.ne[2] != node.ne[2] || input.ne[3] != node.ne[3])
      return false;
  }
  // A 2-D im2col of windows that tile the image (a vision encoder's
  // patches: stride the kernel, no padding or dilation), into F32 or F16.
  if (op == "IM2COL" && node.src[0] >= 0 && node.src[1] >= 0) {
    const hipep_backend_tensor_desc &kernel =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    const hipep_backend_tensor_desc &image =
        tensorAt(desc, static_cast<size_t>(node.src[1]));
    const std::string from = hip::ggml::typeName(image.type).value_or("");
    if (node.op_params[6] != 1 || node.op_params[0] != kernel.ne[0] ||
        node.op_params[1] != kernel.ne[1] || node.op_params[2] != 0 ||
        node.op_params[3] != 0 || node.op_params[4] != 1 ||
        node.op_params[5] != 1 || (from != "f32" && from != "f16") ||
        (nodeType != "f32" && nodeType != "f16"))
      return false;
  }
  // One f32 or f16 kernel row over an f32 input, unit strides and no padding
  // (stride, padding and dilation pairs), over channels in GGML's [W, H, C, N]
  // order.
  if (op == "CONV_2D_DW") {
    if (node.src[0] < 0 || node.src[1] < 0)
      return false;
    const hipep_backend_tensor_desc &kernel =
        tensorAt(desc, static_cast<size_t>(node.src[0]));
    const std::string kernelType =
        hip::ggml::typeName(kernel.type).value_or("");
    if ((kernelType != "f32" && kernelType != "f16") ||
        hip::ggml::typeName(
            tensorAt(desc, static_cast<size_t>(node.src[1])).type)
                .value_or("") != "f32") {
      logRefusal(node, "a kernel of neither f32 nor f16, or an input not f32");
      return false;
    }
    if (kernel.ne[1] != 1 || node.op_params[0] != 1 || node.op_params[1] != 1 ||
        node.op_params[2] != 0 || node.op_params[3] != 0 ||
        node.op_params[4] <= 0 || node.nb[0] != 4) {
      logRefusal(node, "not one kernel row, unit strides, no padding and "
                       "channels apart");
      return false;
    }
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
    // A bf16 weight (a multi-token prediction layer's gates) is widened.
    const bool bf16Weight = i == 0 && op == "MUL_MAT" && isBF16Type(type);
    // A packed weight MUL_MAT multiplies by, and a packed table's rows
    // (GET_ROWS) are decoded from: the kernels read its blocks where
    // llama.cpp loaded them.
    if (!isDenseType(type) && !bf16Weight &&
        !(i == 0 && op == "MUL_MAT" &&
          isMultiplicableWeightType(type, packedEncodings)) &&
        !(i == 0 && op == "GET_ROWS" && isKQuantType(type)))
      return false;
  }
  return true;
}

} // namespace hipep_backend
