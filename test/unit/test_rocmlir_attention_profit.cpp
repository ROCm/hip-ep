/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The profitability rule of the rocMLIR attention kernels
// (RocMlirAttentionProfit.h) over the attention shapes whose kernels were
// measured (docs/design/rocmlir-fusion.md, "When an attention kernel pays"),
// its boundaries and an unknown target; and the choice: every operation the
// support rule accepts is taken, an attention in pieces by the rule or the
// force.

#include "hip/Dialect/Hip/IR/AttentionDesc.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/RocMlir/Transforms/RocMlirAttentionProfit.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <limits>
#include <string>

using mlir::hip::AttentionDesc;
using mlir::hip::AttentionKernelChoice;
using mlir::hip::AttentionKernelProfit;
using mlir::hip::AttentionTarget;

namespace {

int g_failures = 0;

void check(bool cond, const llvm::Twine &what) {
  if (cond) {
    llvm::outs() << "[ OK ] " << what << "\n";
    return;
  }
  llvm::errs() << "[FAIL] " << what << "\n";
  ++g_failures;
}

constexpr int64_t kMiB = 1024 * 1024;

// The target of the measurements: 20 compute units, a 32 MiB last-level
// cache, no matrix instructions for f32.
constexpr AttentionTarget kMeasured{20, 32 * kMiB, 128};

enum class Type { F16, BF16, F32 };

struct Shape {
  const char *name;
  int64_t groups, queries, keys;
  Type type;
  AttentionTarget target;
  bool pays;
  int64_t workgroups;
  int64_t scoreBytes;
  int64_t headDim = 64;
};

// `pays` of the measured shapes is the measured outcome: the attention kernel
// against the two products and the softmax that compute the same attention.
const Shape kShapes[] = {
    // Measured, the kernel is faster.
    {"encoder, 128 tokens, f16", 12, 128, 128, Type::F16, kMeasured, true, 48,
     12 * 128 * 128 * 4},
    {"text encoder, 77 tokens, f16", 12, 77, 77, Type::F16, kMeasured, true, 36,
     12 * 77 * 77 * 4},
    {"image encoder, 197 tokens, f16", 12, 197, 197, Type::F16, kMeasured, true,
     84, 12 * 197 * 197 * 4},
    {"speech encoder, 1500 tokens, f16", 20, 1500, 1500, Type::F16, kMeasured,
     true, 940, int64_t(20) * 1500 * 1500 * 4},
    {"speech encoder, 1500 tokens, f32: scores of 180 MB", 20, 1500, 1500,
     Type::F32, kMeasured, true, 940, int64_t(20) * 1500 * 1500 * 4},
    // Measured, the kernel is slower.
    {"cross attention of one query over 1500 keys", 8, 1, 1500, Type::F32,
     kMeasured, false, 8, 8 * 1500 * 4},
    {"12 queries over 4096 keys", 8, 12, 4096, Type::F32, kMeasured, false, 8,
     8 * 12 * 4096 * 4},
    {"encoder, 384 tokens, f32: scores of 7 MB", 12, 384, 384, Type::F32,
     kMeasured, false, 144, 12 * 384 * 384 * 4},

    // The same rule for bf16 as for f16 (not measured).
    {"encoder, 384 tokens, bf16", 12, 384, 384, Type::BF16, kMeasured, true,
     144, 12 * 384 * 384 * 4},

    // Measured between the two: 12 workgroups lose, 24 win.
    {"decoder self attention of one query, 12 heads", 12, 1, 1, Type::F16,
     kMeasured, false, 12, 12 * 4},
    {"image encoder, 50 tokens, f16", 12, 50, 50, Type::F16, kMeasured, true,
     24, 12 * 50 * 50 * 4},

    // The boundary of the workgroup count: one for each compute unit.
    {"20 workgroups on 20 compute units", 20, 32, 64, Type::F16, kMeasured,
     true, 20, 20 * 32 * 64 * 4},
    {"19 workgroups on 20 compute units", 19, 32, 64, Type::F16, kMeasured,
     false, 19, 19 * 32 * 64 * 4},
    {"a 33rd query starts a second workgroup", 10, 33, 64, Type::F16, kMeasured,
     true, 20, 10 * 33 * 64 * 4},
    {"19 workgroups on 19 compute units", 19, 32, 64, Type::F16,
     AttentionTarget{19, 32 * kMiB}, true, 19, 19 * 32 * 64 * 4},
    // The boundary of the f32 scores: the size of the cache still fits.
    {"f32 scores of exactly the cache", 8, 1024, 1024, Type::F32, kMeasured,
     false, 256, 32 * kMiB},
    {"f32 scores one key past the cache", 8, 1024, 1025, Type::F32, kMeasured,
     true, 256, int64_t(8) * 1024 * 1025 * 4},
    {"f16 scores of exactly the cache", 8, 1024, 1024, Type::F16, kMeasured,
     true, 256, 32 * kMiB},

    // The boundary of the f32 head. The scores of the first two are measured.
    {"one head of 128, f32", 1, 4096, 4096, Type::F32, kMeasured, true, 128,
     64 * kMiB, 128},
    {"one head of 256, f32", 1, 4096, 4096, Type::F32, kMeasured, false, 128,
     64 * kMiB, 256},
    {"a head of 129, f32", 1, 4096, 4096, Type::F32, kMeasured, false, 128,
     64 * kMiB, 129},
    {"one head of 512, f16", 1, 4096, 4096, Type::F16, kMeasured, true, 128,
     64 * kMiB, 512},
    {"one head of 512, f32 with matrix instructions", 1, 4096, 4096, Type::F32,
     AttentionTarget{20, 32 * kMiB, 0}, true, 128, 64 * kMiB, 512},
    // A wide head stores scores of 1 GiB at most.
    {"image decoder, 16384 tokens, head of 512, f32", 1, 16384, 16384,
     Type::F32, kMeasured, false, 512, 1024 * kMiB, 512},
    {"f32 scores over 1 GiB, head of 512", 1, 16384, 16385, Type::F32,
     kMeasured, true, 512, int64_t(16384) * 16385 * 4, 512},

    // An unknown fact declines nothing.
    {"one workgroup, unknown target", 1, 1, 1500, Type::F32, AttentionTarget{},
     true, 1, 1500 * 4},
    {"one workgroup, unknown compute units", 1, 1, 1500, Type::F16,
     AttentionTarget{0, 32 * kMiB}, true, 1, 1500 * 4},
    {"small f32 scores, unknown compute units", 12, 384, 384, Type::F32,
     AttentionTarget{0, 32 * kMiB}, false, 144, 12 * 384 * 384 * 4},
    {"small f32 scores, unknown cache", 12, 384, 384, Type::F32,
     AttentionTarget{20, 0}, true, 144, 12 * 384 * 384 * 4},
    {"one workgroup, unknown cache", 1, 1, 1500, Type::F32,
     AttentionTarget{20, 0}, false, 1, 1500 * 4},
};

mlir::Type elementType(mlir::MLIRContext &context, Type type) {
  mlir::Builder builder(&context);
  switch (type) {
  case Type::F16:
    return builder.getF16Type();
  case Type::BF16:
    return builder.getBF16Type();
  case Type::F32:
    return builder.getF32Type();
  }
  return {};
}

/// A plain attention of `groups` heads in one batch entry: three [B, S, D]
/// operands and nothing else, which the HIP runtime
/// kernel runs for f16.
AttentionDesc plain(mlir::MLIRContext &context, mlir::Operation *source,
                    int64_t groups, int64_t queries, int64_t keys, Type type,
                    int64_t headDim = 64) {
  AttentionDesc desc;
  desc.source = source;
  desc.batch = 1;
  desc.numHeads = groups;
  desc.seqQ = queries;
  desc.seqNew = keys;
  desc.headDimQK = headDim;
  desc.headDimV = headDim;
  desc.elementType = elementType(context, type);
  return desc;
}

void testProfit(mlir::MLIRContext &context) {
  for (const Shape &shape : kShapes) {
    AttentionDesc desc = plain(context, nullptr, shape.groups, shape.queries,
                               shape.keys, shape.type, shape.headDim);
    AttentionKernelProfit profit =
        mlir::hip::attentionKernelProfit(desc, shape.target);
    check(profit.pays() == shape.pays,
          llvm::Twine(shape.name) + (shape.pays ? ": pays" : ": does not pay") +
              (profit.reason.empty() ? "" : " (" + profit.reason + ")"));
    check(profit.workgroups == shape.workgroups &&
              profit.scoreBytes == shape.scoreBytes,
          llvm::Twine(shape.name) + ": workgroups and score bytes");
  }
  // The batch entries and the heads are one count of groups.
  AttentionDesc batched = plain(context, nullptr, 4, 128, 128, Type::F16);
  batched.batch = 3;
  check(mlir::hip::attentionKernelProfit(batched, kMeasured).workgroups == 48,
        "3 batch entries of 4 heads are 12 groups");
  // The wider of the two head dimensions counts.
  AttentionDesc wideV = plain(context, nullptr, 1, 4096, 4096, Type::F32);
  wideV.headDimV = 256;
  check(!mlir::hip::attentionKernelProfit(wideV, kMeasured).pays(),
        "a wide head of V does not pay");
  AttentionDesc wideQK = plain(context, nullptr, 1, 4096, 4096, Type::F32);
  wideQK.headDimQK = 256;
  check(!mlir::hip::attentionKernelProfit(wideQK, kMeasured).pays(),
        "a wide head of Q and K does not pay");
  check(mlir::hip::attentionKernelProfit(wideV, kMeasured).headDim == 256 &&
            mlir::hip::attentionKernelProfit(wideQK, kMeasured).headDim == 256,
        "the head of the rule is the wider one");
  // The keys of a past count as keys.
  AttentionDesc past = plain(context, nullptr, 12, 384, 384, Type::F32);
  past.seqPast = 2000;
  check(mlir::hip::attentionKernelProfit(past, kMeasured).pays(),
        "the scores cover the keys of the past");

  // G = 1 and S = T = 2^31: the scores are 2^64 bytes, which no int64_t
  // holds. The estimate stays at the largest value, so f32 scores of that
  // size are not taken to fit the cache.
  const int64_t large = int64_t(1) << 31;
  AttentionDesc huge = plain(context, nullptr, 1, large, large, Type::F32);
  mlir::hip::AttentionKernelProfit hugeProfit =
      mlir::hip::attentionKernelProfit(huge, kMeasured);
  check(hugeProfit.scoreBytes == std::numeric_limits<int64_t>::max() &&
            hugeProfit.pays(),
        "score bytes beyond int64_t saturate and do not fit the cache");
  // 2^30 * 2^31 * 4 = 2^63 does not fit; with one key less it does.
  AttentionDesc fits =
      plain(context, nullptr, 1, large / 2, large - 1, Type::F32);
  check(mlir::hip::attentionKernelProfit(fits, kMeasured).scoreBytes ==
            (large / 2) * (large - 1) * 4,
        "the largest score bytes that fit are exact");
}

constexpr const char *kOps = R"mlir(
func.func @main_graph(%ctx: !hip.context, %q: tensor<1x8x32xf16>,
    %k: tensor<1x8x32xf16>, %v: tensor<1x8x32xf16>, %bias: tensor<96xf16>,
    %lengths: tensor<1xi32>, %ab: tensor<1x4x8x8xf16>) -> tensor<1x8x32xf16> {
  %e = tensor.empty() : tensor<1x8x32xf16>
  %a = hip.multi_head_attention(%ctx) ins(%q, %k, %v : tensor<1x8x32xf16>,
      tensor<1x8x32xf16>, tensor<1x8x32xf16>)
      outs(%e : tensor<1x8x32xf16>) {num_heads = 4 : i64} : tensor<1x8x32xf16>
  %r = hip.rocmlir_attention(%ctx) ins(%a : tensor<1x8x32xf16>)
      -> tensor<1x8x32xf16> {
  ^bb0(%c: !hip.context, %x: tensor<1x8x32xf16>):
    hip.yield %x : tensor<1x8x32xf16>
  }
  return %r : tensor<1x8x32xf16>
}
)mlir";

void testChoice(mlir::MLIRContext &context) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(kOps, &context);
  if (!module) {
    check(false, "the ops parse");
    return;
  }
  mlir::Operation *operation = nullptr, *pieces = nullptr;
  mlir::Value tensor;
  module->walk([&](mlir::Operation *op) {
    if (auto attention = llvm::dyn_cast<mlir::hip::MultiHeadAttentionOp>(op)) {
      operation = op;
      tensor = attention.getQuery();
    }
    if (llvm::isa<mlir::hip::RocMlirAttentionOp>(op))
      pieces = op;
  });
  if (!operation || !pieces) {
    check(false, "the ops are found");
    return;
  }

  // An operation the support rule accepts is taken, whatever the kernel
  // costs and whatever the HIP runtime kernel runs; the force changes nothing.
  using mlir::hip::chooseAttentionKernel;
  AttentionDesc few = plain(context, operation, 8, 1, 1500, Type::F16);
  for (bool force : {false, true}) {
    AttentionKernelChoice choice = chooseAttentionKernel(few, kMeasured, force);
    check(choice.take && choice.reason == "supported" && !choice.profit.pays(),
          "choice: an operation is taken although the kernel does not pay");
  }
  few.projectionBias = tensor;
  check(chooseAttentionKernel(few, kMeasured, false).take,
        "choice: an operation with a projection bias is taken");
  AttentionDesc f32 = plain(context, operation, 12, 384, 384, Type::F32);
  AttentionKernelChoice choice = chooseAttentionKernel(f32, kMeasured, false);
  check(choice.take && choice.reason == "supported" && !choice.profit.pays(),
        "choice: an f32 operation is taken although its scores fit the "
        "cache");

  // An attention in pieces is taken when its kernel pays.
  AttentionDesc pays = plain(context, pieces, 12, 128, 128, Type::F16);
  choice = chooseAttentionKernel(pays, kMeasured, /*force=*/false);
  check(choice.take && choice.reason == "pays",
        "choice: an attention in pieces whose kernel pays is taken");
  // One query over 1500 keys does not pay: declined, with the reason of the
  // rule.
  few = plain(context, pieces, 8, 1, 1500, Type::F16);
  choice = chooseAttentionKernel(few, kMeasured, false);
  check(!choice.take && choice.reason == choice.profit.reason &&
            !choice.reason.empty(),
        "choice: an attention in pieces that does not pay is declined");
  f32 = plain(context, pieces, 12, 384, 384, Type::F32);
  check(!chooseAttentionKernel(f32, kMeasured, false).take,
        "choice: an f32 attention in pieces whose scores fit the cache is "
        "declined");
  // The force takes every kernel and keeps the answer of the rule.
  choice = chooseAttentionKernel(few, kMeasured, /*force=*/true);
  check(choice.take && choice.reason == "forced" && !choice.profit.pays(),
        "choice: the force takes a kernel that does not pay");
}

} // namespace

int main() {
  mlir::MLIRContext context;
  context.loadDialect<mlir::hip::HipDialect, mlir::func::FuncDialect,
                      mlir::tensor::TensorDialect>();
  testProfit(context);
  testChoice(context);
  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "rocmlir attention profit passed\n";
  return 0;
}
