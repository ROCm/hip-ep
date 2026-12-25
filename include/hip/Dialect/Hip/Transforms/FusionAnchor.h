/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- FusionAnchor.h - The anchors of a kernel fusion and their operands -===//
//
// The part of the rocMLIR kernel outlining that a generic pass reads too:
// hip-merge-sibling-matmuls asks whether an anchor would read a value in
// place. The rest is in lib/RocMlir/Transforms/KernelOutline.h.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_TRANSFORMS_FUSIONANCHOR_H
#define HIP_DIALECT_TRANSFORMS_FUSIONANCHOR_H

#include "hip/Dialect/Hip/IR/AttentionDesc.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <llvm/ADT/ArrayRef.h>

#include <optional>
#include <utility>

namespace mlir::hip {

/// An inline hip.constant has a dense value that HIP-to-TOSA turns into
/// tosa.const. File- and memory-backed carriers are Pure and operand-free too,
/// but they name a byte range nothing has read, so they stay kernel arguments.
bool isInlineDenseConstant(Value v);

/// Rank-0 inline hip.constant used by fused pointwise ops (Relu zero, Clip
/// bounds, residual Mul scale). A rank-0 buffer argument has no index for
/// rock.transforms_to_ptr, so only the inline form is cloned.
bool isInlineScalarConstant(Value v);

/// rock.blockwise_load and rock.blockwise_store take integers of at most 32
/// bits, so a wider integer tensor cannot be a kernel argument or result. Of
/// the float types, only f16, bf16 and f32 are kernel arguments; an index or
/// f64 tensor is not.
bool isKernelIOType(Type type);
bool isKernelIOValue(Value v);

/// Where input absorption starts, with whether each root may take a pointwise
/// prologue. An attention reads its query, key and value as activations, and
/// its projection bias, key padding mask and attention bias through views
/// only.
SmallVector<std::pair<Value, bool>> getInputRoots(Operation *anchor);

/// About how many times the anchor loads each activation element: once for
/// each filter tap that covers it, and once for each tile of output columns.
/// An attention loads each key and value once for each tile of queries. The
/// tile width is a typical rocMLIR value; the estimate only ranks anchors.
int64_t estimateActivationReloads(Operation *anchor);

/// The most full-size prologue loads, times the anchor's activation reloads,
/// that a prologue may cost before a separate kernel computing it once wins.
inline constexpr int64_t kMaxPrologueLoads = 9;

/// How many of `inputs` a prologue module with a result of `resultSize`
/// elements loads at full size: those at least as large as the result.
int64_t countFullSizeLoads(ArrayRef<Value> inputs, int64_t resultSize);

/// Whether a prologue module that loads `moduleLoads` full-size inputs fits
/// the budget, after `fullLoads` such loads on the same anchor operand (1 for
/// the first module, which counts the operand itself). The anchor repeats
/// those loads on each of its `reloads` reloads of the operand.
bool fitsPrologueLoadBudget(int64_t fullLoads, int64_t moduleLoads,
                            int64_t reloads);

/// The anchors of the rocMLIR fusion: a convolution, a matmul, a gemm, their
/// quantized forms, and an attention anchor (isAttentionAnchor). They read
/// their operands through views and own a forward chain once they are in the
/// graph. This is the one notion of an anchor for the passes that prepare the
/// graph for the anchor fusion (hip-merge-sibling-matmuls,
/// hip-hoist-pointwise-over-views, hip-rocmlir-pre-fusion) and for the anchor
/// fusion itself.
bool isAnchorOp(Operation *op);

/// The discardable unit attribute that hip-fuse-rocmlir-attention sets on a
/// hip.multi_head_attention it chooses as an anchor. The choice is made once
/// and carried in the IR, so every later pass of the fusion reads the same
/// answer. hip-fuse-rocmlir-anchor removes the attribute again: it does not
/// outlive the fusion.
inline constexpr llvm::StringLiteral kRocMlirAnchorAttr = "hip.rocmlir_anchor";

/// An attention that anchors a rocMLIR kernel, as hip-fuse-rocmlir-attention
/// chose it: a hip.rocmlir_attention, or a hip.multi_head_attention that
/// carries kRocMlirAnchorAttr. Both must still be what convert-hip-to-tosa
/// converts (describeRockAttention), and the result buffer of a
/// hip.multi_head_attention a tensor.empty, which the kernel clones.
bool isAttentionAnchor(Operation *op);

/// Whether hip-fuse-rocmlir-attention may choose `op` as an anchor: a
/// hip.multi_head_attention that convert-hip-to-tosa converts and that writes
/// a tensor.empty. On success `*desc`, when given, receives its description.
bool canAnchorAttention(MultiHeadAttentionOp op, AttentionDesc *desc = nullptr);

/// The values an absorbed producer reads as data, or nullopt for an expand
/// whose shape is computed at run time.
std::optional<SmallVector<Value>> getDataInputs(Operation *producer,
                                                Value context);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_FUSIONANCHOR_H
