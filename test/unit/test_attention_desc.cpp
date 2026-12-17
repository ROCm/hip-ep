/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// describeAttention on every form of hip.multi_head_attention: each field of
// the description for the well-formed forms, and one refusal per validation
// rule. The op is written in generic form, because the custom assembly cannot
// skip an optional operand that precedes a present one.

#include "hip/Dialect/Hip/IR/AttentionDesc.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <optional>
#include <string>
#include <vector>

using mlir::hip::AttentionDesc;

namespace {

constexpr int64_t kDynamic = mlir::ShapedType::kDynamic;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const llvm::Twine &what) {
  ++g_checks;
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

/// The operand types of one hip.multi_head_attention, in operand order. An
/// empty type leaves the operand out.
struct Form {
  std::string query, key, value, bias, keyPaddingMask, attentionBias;
  std::string pastKey, pastValue, pastSequenceLength, cacheIndirection;
  std::string rowIds, colIds;
  std::string output, presentKey, presentValue, qk;
  std::string attrs = "num_heads = 2 : i64";

  static constexpr unsigned kNumInputs = 12;

  std::vector<std::string> operandTypes() const {
    return {query,
            key,
            value,
            bias,
            keyPaddingMask,
            attentionBias,
            pastKey,
            pastValue,
            pastSequenceLength,
            cacheIndirection,
            rowIds,
            colIds,
            output,
            presentKey,
            presentValue,
            qk};
  }

  /// A module with one function that holds the op.
  std::string module() const {
    std::string arguments = "%ctx: !hip.context";
    std::string operands = "%ctx";
    std::string types = "!hip.context";
    std::string segments = "1";
    std::string results;
    const std::vector<std::string> all = operandTypes();
    for (unsigned index = 0; index < all.size(); ++index) {
      const std::string &type = all[index];
      segments += type.empty() ? ", 0" : ", 1";
      if (type.empty())
        continue;
      const std::string name = "%a" + std::to_string(index);
      arguments += ", " + name + ": " + type;
      operands += ", " + name;
      types += ", " + type;
      // A tensor destination has a result; a memref destination does not.
      if (index >= kNumInputs && llvm::StringRef(type).starts_with("tensor"))
        results += (results.empty() ? "" : ", ") + type;
    }
    return "func.func @f(" + arguments +
           ") {\n  \"hip.multi_head_attention\"(" + operands +
           ") {operandSegmentSizes = array<i32: " + segments + ">, " + attrs +
           "} : (" + types + ") -> (" + results + ")\n  return\n}\n";
  }
};

struct Described {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  mlir::hip::MultiHeadAttentionOp op;
  std::optional<AttentionDesc> desc;
  std::string reason;
};

Described describe(mlir::MLIRContext &context, const Form &form) {
  Described result;
  // Not verified: describeAttention also refuses what the op verifier does,
  // and those forms have to reach it.
  result.module = mlir::parseSourceString<mlir::ModuleOp>(
      form.module(), mlir::ParserConfig(&context, /*verifyAfterParse=*/false));
  if (!result.module) {
    result.reason = "the module does not parse";
    return result;
  }
  result.module->walk(
      [&](mlir::hip::MultiHeadAttentionOp op) { result.op = op; });
  if (!result.op) {
    result.reason = "the module holds no hip.multi_head_attention";
    return result;
  }
  mlir::FailureOr<AttentionDesc> desc =
      mlir::hip::describeAttention(result.op, &result.reason);
  if (mlir::succeeded(desc))
    result.desc = *desc;
  return result;
}

/// The form is described; returns the description for the field checks.
Described expectDescribed(mlir::MLIRContext &context, const Form &form,
                          llvm::StringRef name) {
  Described result = describe(context, form);
  check(result.desc.has_value(),
        name + ": described" +
            (result.reason.empty() ? "" : " (" + result.reason + ")"));
  // Keep the field checks that follow well-defined; they then fail one by one.
  if (!result.desc) {
    result.desc = AttentionDesc();
    result.desc->elementType = mlir::NoneType::get(&context);
  }
  return result;
}

/// The form is refused, and the reason names the violated rule.
void expectRefused(mlir::MLIRContext &context, const Form &form,
                   llvm::StringRef name, llvm::StringRef reasonPart) {
  Described result = describe(context, form);
  check(result.op && !result.desc, name + ": refused");
  check(!result.reason.empty() &&
            llvm::StringRef(result.reason).contains(reasonPart),
        name + ": reason \"" + result.reason + "\" names \"" + reasonPart +
            "\"");
}

/// B = 2, S = L = 4, N = 2, D = Dv = 16.
Form selfAttention(const std::string &element = "f32") {
  Form form;
  const std::string type = "tensor<2x4x16x" + element + ">";
  form.query = form.key = form.value = form.output = type;
  return form;
}

/// B = 2, S = 4, L = 6, N = 2, D = 16, Dv = 24.
Form crossAttention() {
  Form form;
  form.query = "tensor<2x4x16xf32>";
  form.key = "tensor<2x6x16xf32>";
  form.value = "tensor<2x6x24xf32>";
  form.output = "tensor<2x4x24xf32>";
  return form;
}

/// One new token on a past of three: B = 2, S = L = 1, P = 3, N = 2, H = 8.
Form decodeStep() {
  Form form;
  form.query = form.key = form.value = form.output = "tensor<2x1x16xf16>";
  form.pastKey = form.pastValue = "tensor<2x2x3x8xf16>";
  form.presentKey = form.presentValue = "tensor<2x2x4x8xf16>";
  return form;
}

/// The same step on a shared buffer of 32 keys.
Form sharedBufferStep() {
  Form form = decodeStep();
  form.pastKey = form.pastValue = "tensor<2x2x32x8xf16>";
  form.presentKey = form.presentValue = "tensor<2x2x32x8xf16>";
  form.pastSequenceLength = "tensor<1xi32>";
  return form;
}

bool isClose(float lhs, float rhs) { return std::fabs(lhs - rhs) < 1e-6f; }

void testSeparate(mlir::MLIRContext &context) {
  Described self = expectDescribed(context, selfAttention(), "self");
  const AttentionDesc &desc = *self.desc;
  check(desc.source == self.op.getOperation(), "self: source");
  check(desc.query == self.op.getQuery() && desc.key == self.op.getKey() &&
            desc.value == self.op.getValue(),
        "self: query, key and value operands");
  check(desc.packing == AttentionDesc::Packing::Separate, "self: packing");
  check(desc.kvLayout == AttentionDesc::Layout::BSD, "self: kv layout");
  // The operation never has the forms of an attention in pieces.
  check(desc.queryLayout == AttentionDesc::Layout::BSD && !desc.keyColumns &&
            !desc.keyPaddingDrops && !desc.scoreScale.value,
        "self: query layout of the operation");
  check(desc.batch == 2 && desc.seqQ == 4 && desc.seqNew == 4, "self: B, S, L");
  check(desc.seqPast == 0 && desc.seqKV() == 4, "self: P and T");
  check(desc.numHeads == 2 && desc.headDimQK == 8 && desc.headDimV == 8,
        "self: heads and head sizes");
  check(isClose(desc.scale, 1.0f / std::sqrt(8.0f)), "self: default scale");
  check(!desc.projectionBias && desc.scoreTerms.empty() &&
            !desc.keyPaddingMask && !desc.rowIds && !desc.colIds,
        "self: no bias and no mask operands");
  check(desc.keyPadding == AttentionDesc::KeyPadding::None,
        "self: no key padding");
  check(desc.maskFilterValue == -10000.0f, "self: default mask filter value");
  check(!desc.causal && !desc.masksFuture(), "self: not causal");
  check(!desc.pastKey && !desc.pastValue && !desc.pastSequenceLength &&
            !desc.cacheIndirection,
        "self: no cache operands");
  check(!desc.sharedBuffer() && desc.sharedBufferLength == 0,
        "self: no shared buffer");
  check(!desc.wantsPresent && !desc.wantsQK, "self: output only");
  check(desc.elementType.isF32(), "self: element type");

  Described cross = expectDescribed(context, crossAttention(), "cross");
  check(cross.desc->batch == 2 && cross.desc->seqQ == 4 &&
            cross.desc->seqNew == 6 && cross.desc->seqKV() == 6,
        "cross: B, S, L, T");
  check(cross.desc->headDimQK == 8 && cross.desc->headDimV == 12,
        "cross: head sizes");
  check(isClose(cross.desc->scale, 1.0f / std::sqrt(8.0f)),
        "cross: default scale follows the Q/K head size");

  Form scaled = selfAttention();
  scaled.attrs += ", scale = 0.5 : f32, mask_filter_value = -3.0 : f32";
  Described explicitScale = expectDescribed(context, scaled, "explicit scale");
  check(explicitScale.desc->scale == 0.5f, "explicit scale: value");
  check(explicitScale.desc->maskFilterValue == -3.0f,
        "explicit scale: mask filter value");

  Described half = expectDescribed(context, selfAttention("f16"), "f16");
  check(half.desc->elementType.isF16(), "f16: element type");
  Described brain = expectDescribed(context, selfAttention("bf16"), "bf16");
  check(brain.desc->elementType.isBF16(), "bf16: element type");

  Form buffers;
  buffers.query = buffers.key = buffers.value = buffers.output =
      "memref<2x4x16xf32>";
  Described memref = expectDescribed(context, buffers, "memref");
  check(memref.desc->batch == 2 && memref.desc->headDimQK == 8 &&
            !memref.desc->wantsPresent,
        "memref: sizes");
}

void testProjectionBias(mlir::MLIRContext &context) {
  Form form = crossAttention();
  form.bias = "tensor<56xf32>";
  Described biased = expectDescribed(context, form, "projection bias");
  check(biased.desc->projectionBias == biased.op.getBias(),
        "projection bias: operand");
  check(biased.desc->scoreTerms.empty(), "projection bias: no attention bias");

  form.bias = "tensor<?xf32>";
  expectDescribed(context, form, "projection bias of dynamic length");
}

void testKeyPadding(mlir::MLIRContext &context) {
  struct Case {
    const char *name;
    const char *type;
    AttentionDesc::KeyPadding layout;
  };
  const Case cases[] = {
      {"lengths", "tensor<2xi32>", AttentionDesc::KeyPadding::Lengths},
      {"lengths and offsets", "tensor<8xi32>",
       AttentionDesc::KeyPadding::LengthsAndOffsets},
      {"per key", "tensor<2x6xi32>", AttentionDesc::KeyPadding::PerKey},
      {"per query and key", "tensor<2x4x6xi32>",
       AttentionDesc::KeyPadding::PerQueryKey},
      {"rank 1 of dynamic length", "tensor<?xi32>",
       AttentionDesc::KeyPadding::Lengths},
      {"per key, dynamic", "tensor<?x?xi32>",
       AttentionDesc::KeyPadding::PerKey},
  };
  for (const Case &entry : cases) {
    Form form = crossAttention();
    form.keyPaddingMask = entry.type;
    const std::string name = std::string("key padding ") + entry.name;
    Described masked = expectDescribed(context, form, name);
    check(masked.desc->keyPadding == entry.layout, name + ": layout");
    check(masked.desc->keyPaddingMask == masked.op.getKeyPaddingMask(),
          name + ": operand");
  }

  // A static mask length cannot pick a layout while the batch is dynamic.
  Form dynamicBatch;
  dynamicBatch.query = dynamicBatch.key = dynamicBatch.value =
      dynamicBatch.output = "tensor<?x4x16xf32>";
  dynamicBatch.keyPaddingMask = "tensor<8xi32>";
  Described lengths =
      expectDescribed(context, dynamicBatch, "key padding, dynamic batch");
  check(lengths.desc->keyPadding == AttentionDesc::KeyPadding::Lengths &&
            lengths.desc->batch == kDynamic,
        "key padding, dynamic batch: reads as lengths");

  // The key count of a mask covers the past.
  Form step = decodeStep();
  step.keyPaddingMask = "tensor<2x4xi32>";
  Described withPast = expectDescribed(context, step, "key padding on a past");
  check(withPast.desc->keyPadding == AttentionDesc::KeyPadding::PerKey,
        "key padding on a past: layout");
}

void testAttentionBias(mlir::MLIRContext &context) {
  for (const char *type :
       {"tensor<2x2x4x6xf32>", "tensor<1x2x4x6xf32>", "tensor<2x1x4x6xf32>",
        "tensor<1x1x4x6xf32>", "tensor<?x?x?x?xf32>"}) {
    Form form = crossAttention();
    form.attentionBias = type;
    const std::string name = std::string("attention bias ") + type;
    Described biased = expectDescribed(context, form, name);
    check(biased.desc->scoreTerms.size() == 1 &&
              biased.desc->scoreTerms[0].value ==
                  biased.op.getAttentionBias() &&
              !biased.desc->scoreScale.value && !biased.desc->projectionBias,
          name + ": the one score term");
    // The term broadcasts to the scores [B, N, S, T].
    check(biased.desc->scoreTerms[0].scoreShape ==
              llvm::SmallVector<int64_t, 5>{2, 2, 4, 6},
          name + ": score shape");
    check(biased.desc->batch == 2, name + ": batch is the query's");
  }
}

void testCausal(mlir::MLIRContext &context) {
  Form form = selfAttention();
  form.attrs += ", unidirectional = 1 : i64";
  Described causal = expectDescribed(context, form, "causal");
  check(causal.desc->causal && causal.desc->masksFuture(),
        "causal: masks the future");

  Form single = decodeStep();
  single.attrs += ", unidirectional = 1 : i64";
  Described oneQuery = expectDescribed(context, single, "causal, one query");
  check(oneQuery.desc->causal && !oneQuery.desc->masksFuture(),
        "causal, one query: nothing to mask");

  Form dynamic;
  dynamic.query = dynamic.key = dynamic.value = dynamic.output =
      "tensor<2x?x16xf32>";
  dynamic.attrs += ", unidirectional = 1 : i64";
  Described anyLength = expectDescribed(context, dynamic, "causal, dynamic S");
  check(anyLength.desc->causal && anyLength.desc->masksFuture(),
        "causal, dynamic S: may mask the future");
}

void testIdMask(mlir::MLIRContext &context) {
  Form form = crossAttention();
  form.rowIds = "tensor<4xi64>";
  form.colIds = "tensor<6xi64>";
  Described masked = expectDescribed(context, form, "id mask");
  check(masked.desc->rowIds == masked.op.getRowIds() &&
            masked.desc->colIds == masked.op.getColIds(),
        "id mask: operands");

  form.rowIds = "tensor<1xi64>";
  expectDescribed(context, form, "id mask, broadcast row ids");
}

void testPacked(mlir::MLIRContext &context) {
  Form qkv;
  qkv.query = "tensor<2x4x2x3x8xf32>";
  qkv.output = "tensor<2x4x16xf32>";
  Described packedQKV = expectDescribed(context, qkv, "packed QKV");
  const AttentionDesc &desc = *packedQKV.desc;
  check(desc.packing == AttentionDesc::Packing::PackedQKV,
        "packed QKV: packing");
  check(desc.query == packedQKV.op.getQuery() && !desc.key && !desc.value,
        "packed QKV: query only");
  check(desc.batch == 2 && desc.seqQ == 4 && desc.seqNew == 4 &&
            desc.seqKV() == 4,
        "packed QKV: B, S, L, T");
  check(desc.numHeads == 2 && desc.headDimQK == 8 && desc.headDimV == 8,
        "packed QKV: heads and head sizes");
  check(isClose(desc.scale, 1.0f / std::sqrt(8.0f)), "packed QKV: scale");

  qkv.bias = "tensor<48xf32>";
  Described biased = expectDescribed(context, qkv, "packed QKV with bias");
  check(static_cast<bool>(biased.desc->projectionBias),
        "packed QKV with bias: operand");

  Form kv;
  kv.query = "tensor<2x4x16xf32>";
  kv.key = "tensor<2x6x2x2x8xf32>";
  kv.output = "tensor<2x4x16xf32>";
  Described packedKV = expectDescribed(context, kv, "packed KV");
  check(packedKV.desc->packing == AttentionDesc::Packing::PackedKV,
        "packed KV: packing");
  check(packedKV.desc->key == packedKV.op.getKey() && !packedKV.desc->value,
        "packed KV: key holds K and V");
  check(packedKV.desc->seqQ == 4 && packedKV.desc->seqNew == 6 &&
            packedKV.desc->headDimQK == 8 && packedKV.desc->headDimV == 8,
        "packed KV: sizes");
}

void testHeadSplit(mlir::MLIRContext &context) {
  Form form;
  form.query = "tensor<2x4x16xf32>";
  form.key = "tensor<2x2x6x8xf32>";
  form.value = "tensor<2x2x6x12xf32>";
  form.output = "tensor<2x4x24xf32>";
  Described split = expectDescribed(context, form, "BNSH");
  const AttentionDesc &desc = *split.desc;
  check(desc.packing == AttentionDesc::Packing::Separate &&
            desc.kvLayout == AttentionDesc::Layout::BNSH,
        "BNSH: layout");
  check(desc.key == split.op.getKey() && desc.value == split.op.getValue(),
        "BNSH: operands");
  check(desc.seqQ == 4 && desc.seqNew == 6 && desc.seqKV() == 6, "BNSH: S, L");
  check(desc.headDimQK == 8 && desc.headDimV == 12, "BNSH: head sizes");
}

void testCache(mlir::MLIRContext &context) {
  Described step = expectDescribed(context, decodeStep(), "past");
  const AttentionDesc &desc = *step.desc;
  check(desc.pastKey == step.op.getPastKey() &&
            desc.pastValue == step.op.getPastValue(),
        "past: operands");
  check(desc.seqQ == 1 && desc.seqNew == 1 && desc.seqPast == 3 &&
            desc.seqKV() == 4,
        "past: S, L, P, T");
  check(desc.wantsPresent && !desc.wantsQK, "past: present requested");
  check(!desc.sharedBuffer() && desc.sharedBufferLength == 0 &&
            !desc.pastSequenceLength,
        "past: not a shared buffer");
  check(desc.elementType.isF16(), "past: element type");

  Form noPresent = decodeStep();
  noPresent.presentKey = noPresent.presentValue = "";
  Described readOnly = expectDescribed(context, noPresent, "past, no present");
  check(!readOnly.desc->wantsPresent && readOnly.desc->seqPast == 3,
        "past, no present: sizes");

  Form firstStep = selfAttention();
  firstStep.presentKey = firstStep.presentValue = "tensor<2x2x4x8xf32>";
  Described first = expectDescribed(context, firstStep, "present, no past");
  check(first.desc->wantsPresent && first.desc->seqPast == 0 &&
            !first.desc->pastKey,
        "present, no past: sizes");

  Form dynamicPast = decodeStep();
  dynamicPast.pastKey = dynamicPast.pastValue = "tensor<2x2x?x8xf16>";
  dynamicPast.presentKey = dynamicPast.presentValue = "tensor<2x2x?x8xf16>";
  Described growing = expectDescribed(context, dynamicPast, "dynamic past");
  check(growing.desc->seqPast == kDynamic && growing.desc->seqKV() == kDynamic,
        "dynamic past: P and T");
  check(!growing.desc->sharedBuffer(), "dynamic past: not a shared buffer");

  Form sharedForm = sharedBufferStep();
  sharedForm.cacheIndirection = "tensor<1x2x32xi32>";
  Described shared = expectDescribed(context, sharedForm, "shared buffer");
  const AttentionDesc &sharedDesc = *shared.desc;
  check(sharedDesc.sharedBuffer() && sharedDesc.sharedBufferLength == 32,
        "shared buffer: M");
  check(sharedDesc.seqPast == kDynamic && sharedDesc.seqNew == 1 &&
            sharedDesc.seqKV() == kDynamic,
        "shared buffer: P is a run-time value");
  check(sharedDesc.pastSequenceLength == shared.op.getPastSequenceLength() &&
            sharedDesc.cacheIndirection == shared.op.getCacheIndirection(),
        "shared buffer: operands");
  check(sharedDesc.wantsPresent, "shared buffer: present requested");

  Form scalarLength = sharedBufferStep();
  scalarLength.pastSequenceLength = "tensor<i32>";
  expectDescribed(context, scalarLength, "shared buffer, scalar length");
}

void testQK(mlir::MLIRContext &context) {
  Form form = crossAttention();
  form.qk = "tensor<2x2x4x6xf32>";
  Described scores = expectDescribed(context, form, "qk");
  check(scores.desc->wantsQK && !scores.desc->wantsPresent, "qk: requested");

  // The scores have a float type of their own.
  form.qk = "tensor<2x2x4x6xf16>";
  expectDescribed(context, form, "qk in another float type");
}

void testDynamic(mlir::MLIRContext &context) {
  Form form;
  form.query = form.output = "tensor<?x?x16xf32>";
  form.key = form.value = "tensor<?x?x16xf32>";
  Described dynamic = expectDescribed(context, form, "dynamic B and S");
  const AttentionDesc &desc = *dynamic.desc;
  check(desc.batch == kDynamic && desc.seqQ == kDynamic &&
            desc.seqNew == kDynamic && desc.seqKV() == kDynamic,
        "dynamic B and S: sizes");
  check(desc.seqPast == 0, "dynamic B and S: no past");
  check(desc.headDimQK == 8 && desc.headDimV == 8 &&
            isClose(desc.scale, 1.0f / std::sqrt(8.0f)),
        "dynamic B and S: head sizes and scale stay static");

  Form hidden;
  hidden.query = hidden.key = hidden.value = hidden.output =
      "tensor<?x?x?xf32>";
  Described unknown = expectDescribed(context, hidden, "dynamic hidden size");
  check(unknown.desc->headDimQK == kDynamic &&
            unknown.desc->headDimV == kDynamic,
        "dynamic hidden size: head sizes");
  check(unknown.desc->scale == 0.0f,
        "dynamic hidden size: default scale is left to run time");

  // Every operand that names a size contributes it.
  Form mixed;
  mixed.query = "tensor<?x?x?xf32>";
  mixed.key = "tensor<2x6x16xf32>";
  mixed.value = "tensor<?x?x24xf32>";
  mixed.output = "tensor<?x4x?xf32>";
  Described refined = expectDescribed(context, mixed, "sizes from operands");
  check(refined.desc->batch == 2 && refined.desc->seqQ == 4 &&
            refined.desc->seqNew == 6,
        "sizes from operands: B, S, L");
  check(refined.desc->headDimQK == 8 && refined.desc->headDimV == 12,
        "sizes from operands: head sizes");
}

void testRefusals(mlir::MLIRContext &context) {
  struct Refusal {
    const char *name;
    Form form;
    const char *reasonPart;
  };
  std::vector<Refusal> refusals;
  auto refuse = [&](const char *name, Form form, const char *reasonPart) {
    refusals.push_back({name, std::move(form), reasonPart});
  };
  Form form;

  // Operand ranks and the Q/K/V layout.
  form = Form();
  form.query = form.key = form.value = "memref<*xf32>";
  form.output = "memref<2x4x16xf32>";
  refuse("unranked query", form, "unranked");

  form = selfAttention();
  form.query = "tensor<2x4x2x8xf32>";
  refuse("query of rank 4", form, "rank 3 or 5");

  form = Form();
  form.query = "tensor<2x4x2x3x8xf32>";
  form.key = "tensor<2x4x16xf32>";
  form.output = "tensor<2x4x16xf32>";
  refuse("packed QKV with a key", form, "no key or value");

  form = Form();
  form.query = "tensor<2x4x2x2x8xf32>";
  form.output = "tensor<2x4x16xf32>";
  refuse("packed QKV without three parts", form, "packed query dim 3");

  form.query = "tensor<2x4x4x3x8xf32>";
  refuse("packed QKV with other heads", form, "packed query dim 2");

  form = selfAttention();
  form.key = "";
  refuse("value without key", form, "without key");

  form.value = "";
  refuse("rank-3 query alone", form, "needs a key");

  form = selfAttention();
  form.value = "";
  refuse("rank-3 key without value", form, "needs a value");

  form = selfAttention();
  form.value = "tensor<2x2x4x8xf32>";
  refuse("rank-3 key with rank-4 value", form, "must have rank 3");

  form = selfAttention();
  form.key = "tensor<2x4x32xf32>";
  refuse("key hidden size differs from query", form, "key head size");

  form = selfAttention();
  form.value = "tensor<2x5x16xf32>";
  refuse("key and value lengths differ", form, "value sequence length");

  form = selfAttention();
  form.key = "tensor<2x16xf32>";
  refuse("key of rank 2", form, "rank 3, 4 or 5");

  // A scalar key or value is refused before its batch is read.
  form = selfAttention();
  form.key = "tensor<f32>";
  refuse("scalar key", form, "key must have rank 3, 4 or 5, got rank 0");

  form = selfAttention();
  form.value = "tensor<f32>";
  refuse("scalar value", form, "value must have rank 3 or 4, got rank 0");

  form = selfAttention();
  form.key = form.value = "tensor<2x4x4x8xf32>";
  refuse("BNSH key with other heads", form, "key dim 1");

  form = selfAttention();
  form.key = "tensor<2x2x4x8xf32>";
  refuse("BNSH key with rank-3 value", form, "must have rank 4");

  form = selfAttention();
  form.key = form.value = "tensor<2x2x4x4xf32>";
  refuse("BNSH key with another head size", form, "key head size");

  form = selfAttention();
  form.key = "tensor<2x2x4x8xf32>";
  form.value = "tensor<2x2x5x8xf32>";
  refuse("BNSH key and value lengths differ", form, "value sequence length");

  form = selfAttention();
  form.key = "tensor<2x4x2x2x8xf32>";
  refuse("packed KV with a value", form, "no value");

  form.value = "";
  form.bias = "tensor<48xf32>";
  refuse("packed KV with a bias", form, "packed key");

  form.bias = "";
  form.key = "tensor<2x4x2x3x8xf32>";
  refuse("packed KV without two parts", form, "packed key dim 3");

  // Heads.
  form = selfAttention();
  form.attrs = "num_heads = 0 : i64";
  refuse("no heads", form, "num_heads must be positive");

  form = selfAttention();
  form.attrs = "num_heads = 3 : i64";
  refuse("hidden size not a multiple of heads", form, "floors");

  // Projection bias.
  form = selfAttention();
  form.bias = "tensor<1x48xf32>";
  refuse("bias of rank 2", form, "bias must have rank 1");

  form.bias = "tensor<32xf32>";
  refuse("bias of the wrong length", form, "bias length");

  // Key padding mask.
  form = selfAttention();
  form.keyPaddingMask = "tensor<2x4xf32>";
  refuse("float key padding mask", form, "i32");

  form.keyPaddingMask = "tensor<4xi32>";
  refuse("key padding mask of 2B entries", form, "3 * batch + 2");

  form.keyPaddingMask = "tensor<2x5xi32>";
  refuse("key padding mask over other keys", form, "key count");

  form.keyPaddingMask = "tensor<2x3x4xi32>";
  refuse("key padding mask over other queries", form, "query count");

  form.keyPaddingMask = "tensor<3x4xi32>";
  refuse("key padding mask of another batch", form, "key_padding_mask batch");

  form.keyPaddingMask = "tensor<2x1x4x4xi32>";
  refuse("key padding mask of rank 4", form, "rank 1, 2 or 3");

  // Attention bias.
  form = selfAttention();
  form.attentionBias = "tensor<2x4x4xf32>";
  refuse("attention bias of rank 3", form, "attention_bias must have rank 4");

  form.attentionBias = "tensor<3x2x4x4xf32>";
  refuse("attention bias of another batch", form, "attention_bias dim 0");

  form.attentionBias = "tensor<2x3x4x4xf32>";
  refuse("attention bias of other heads", form, "attention_bias dim 1");

  form.attentionBias = "tensor<2x2x1x4xf32>";
  refuse("attention bias broadcast over queries", form, "query count");

  form.attentionBias = "tensor<2x2x4x5xf32>";
  refuse("attention bias over other keys", form, "key count");

  // Cache.
  form = decodeStep();
  form.pastValue = "";
  refuse("past_key without past_value", form, "given together");

  form = decodeStep();
  form.pastKey = "";
  refuse("past_value without past_key", form, "given together");

  form = decodeStep();
  form.pastKey = form.pastValue = "tensor<2x6x8xf16>";
  refuse("past of rank 3", form, "past_key must have rank 4");

  form = decodeStep();
  form.pastKey = form.pastValue = "tensor<2x4x3x8xf16>";
  refuse("past with other heads", form, "past_key dim 1");

  form = decodeStep();
  form.pastKey = form.pastValue = "tensor<2x2x3x4xf16>";
  refuse("past with another head size", form, "past_key head size");

  form = decodeStep();
  form.pastValue = "tensor<2x2x5x8xf16>";
  refuse("past_key and past_value lengths differ", form,
         "past_value sequence length");

  form = decodeStep();
  form.pastKey = form.pastValue = "tensor<3x2x3x8xf16>";
  refuse("past of another batch", form, "past_key batch");

  form = selfAttention();
  form.pastSequenceLength = "tensor<1xi32>";
  refuse("past_sequence_length without a past", form, "without past_key");

  form = sharedBufferStep();
  form.pastSequenceLength = "tensor<2xi32>";
  refuse("past_sequence_length of two elements", form, "one element");

  form = sharedBufferStep();
  form.pastSequenceLength = "tensor<1xi64>";
  refuse("past_sequence_length of another type", form, "i32");

  form = sharedBufferStep();
  form.presentKey = form.presentValue = "";
  refuse("shared buffer without present results", form, "shared buffer");

  form = sharedBufferStep();
  form.query = form.key = form.value = form.output = "tensor<2x40x16xf16>";
  refuse("shared buffer shorter than the call", form, "fewer than");

  form = sharedBufferStep();
  form.cacheIndirection = "tensor<1x2x16xi32>";
  refuse("cache_indirection of another length", form, "cache_indirection");

  form.cacheIndirection = "tensor<2x32xi32>";
  refuse("cache_indirection of rank 2", form, "rank 3");

  // Batch agreement.
  form = selfAttention();
  form.key = "tensor<3x4x16xf32>";
  refuse("key of another batch", form, "key batch");

  form = selfAttention();
  form.value = "tensor<3x4x16xf32>";
  refuse("value of another batch", form, "value batch");

  // Id mask.
  form = selfAttention();
  form.rowIds = "tensor<3xi64>";
  form.colIds = "tensor<4xi64>";
  refuse("row ids of another length", form, "row_ids length");

  form.rowIds = "tensor<4xi64>";
  form.colIds = "tensor<5xi64>";
  refuse("col ids of another length", form, "col_ids length");

  form.colIds = "";
  refuse("row ids without col ids", form, "given together");

  form.colIds = "tensor<1x4xi64>";
  refuse("col ids of rank 2", form, "col_ids must have rank 1");

  form.colIds = "tensor<4xi32>";
  refuse("col ids of another type", form, "col_ids element type");

  // Results.
  form = selfAttention();
  form.output = "tensor<2x4x8xf32>";
  refuse("output of another hidden size", form, "output head size");

  form.output = "tensor<2x5x16xf32>";
  refuse("output of another length", form, "output query count");

  form.output = "tensor<3x4x16xf32>";
  refuse("output of another batch", form, "output batch");

  form.output = "tensor<2x4x2x8xf32>";
  refuse("output of rank 4", form, "output must have rank 3");

  form = decodeStep();
  form.presentValue = "";
  refuse("present_key without present_value", form, "given together");

  form = decodeStep();
  form.presentKey = form.presentValue = "tensor<2x2x3x8xf16>";
  refuse("present without the new keys", form, "present_key sequence length");

  form = crossAttention();
  form.qk = "tensor<2x2x4x4xf32>";
  refuse("qk over other keys", form, "qk key count");

  form.qk = "tensor<2x2x4x6xi32>";
  refuse("integer qk", form, "qk element type");

  // Element types.
  form = selfAttention("f64");
  refuse("f64 attention", form, "f16, bf16 or f32");

  form = selfAttention("i32");
  refuse("integer attention", form, "f16, bf16 or f32");

  form = selfAttention();
  form.key = "tensor<2x4x16xf16>";
  refuse("key of another type", form, "key element type");

  form = selfAttention();
  form.value = "tensor<2x4x16xf16>";
  refuse("value of another type", form, "value element type");

  form = selfAttention();
  form.bias = "tensor<48xf16>";
  refuse("bias of another type", form, "bias element type");

  form = selfAttention();
  form.attentionBias = "tensor<2x2x4x4xf16>";
  refuse("attention bias of another type", form, "attention_bias element type");

  form = decodeStep();
  form.pastKey = form.pastValue = "tensor<2x2x3x8xf32>";
  refuse("past of another type", form, "past_key element type");

  form = selfAttention();
  form.output = "tensor<2x4x16xf16>";
  refuse("output of another type", form, "output element type");

  for (const Refusal &refusal : refusals)
    expectRefused(context, refusal.form, refusal.name, refusal.reasonPart);
}

} // namespace

int main() {
  mlir::MLIRContext context;
  context.loadDialect<mlir::hip::HipDialect, mlir::func::FuncDialect>();

  testSeparate(context);
  testProjectionBias(context);
  testKeyPadding(context);
  testAttentionBias(context);
  testCausal(context);
  testIdMask(context);
  testPacked(context);
  testHeadSplit(context);
  testCache(context);
  testQK(context);
  testDynamic(context);
  testRefusals(context);

  llvm::outs() << g_checks << " checks, " << g_failures << " failed\n";
  return g_failures == 0 ? 0 : 1;
}
