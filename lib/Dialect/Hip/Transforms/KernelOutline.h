/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#ifndef HIP_DIALECT_TRANSFORMS_KERNELOUTLINE_H
#define HIP_DIALECT_TRANSFORMS_KERNELOUTLINE_H

#include "hip/Dialect/Hip/IR/HipDialect.h"

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/SetVector.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/PatternMatch.h>

#include <optional>
#include <string>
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

/// The kernel ABI rocMLIR expects for a scalar: tensor<1xT> for a rank-0
/// value, every other type unchanged.
Type promoteRankZero(Type type);

bool isStaticTensor(Value v);

/// rock.blockwise_load and rock.blockwise_store take integers of at most 32
/// bits, so a wider integer tensor cannot be a kernel argument or result. Of
/// the float types, only f16, bf16 and f32 are kernel arguments; an index or
/// f64 tensor is not.
bool isKernelIOType(Type type);
bool isKernelIOValue(Value v);

/// A pointwise op that lowers inside the kernel (isTosaLowerableInKernel), or
/// a QDQ op: a dequantize on the way in lets the kernel read the narrow type,
/// and a quantize feeding it folds the round trip into the load.
bool isFusablePrologue(Operation *op);

/// A view that the kernel may absorb on one of its inputs.
bool allowsInputView(Operation *op);

/// A view that the kernel may absorb past the anchor.
bool allowsForwardView(Operation *op);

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

/// The convolution, matmul and gemm anchors: they read their operands through
/// views and own a forward chain once they are in the graph. An attention
/// anchor (isAttentionAnchor) plans its kernel the same way but is not one of
/// them: it is an anchor only with the fusion's `attention` option, which the
/// passes that run before the anchor fusion do not read.
bool isAnchorOp(Operation *op);

/// A hip.multi_head_attention that anchors a rocMLIR kernel:
/// convert-hip-to-tosa converts it (describeRockAttention), and its result
/// buffer is a tensor.empty, which the kernel clones.
bool isAttentionAnchor(Operation *op);

/// Anchors whose result is computed in integers, so the dequantize, pointwise,
/// and quantize ops after it can run in its epilogue.
bool isQuantizedAnchor(Operation *op);

/// A rank-0 value the kernel can recompute from inline scalar constants: such
/// a constant, or a dequantize or reciprocal of them.
bool isConstantScalarExpr(Value v);

/// The ops isConstantScalarExpr walked, which the kernel clones.
void collectConstantScalarExpr(Value v, SetVector<Operation *> &ops);

/// The values an absorbed producer reads as data, or nullopt for an expand
/// whose shape is computed at run time.
std::optional<SmallVector<Value>> getDataInputs(Operation *producer,
                                                Value context);

/// Symbol for one outlined rocMLIR kernel: `mlir_<ops>_<n>`. `ops` is the
/// clone-order list. A `hip.rocmlir_elementwise` contributes its body ops, and
/// bookkeeping (empty, reshape, constants, poison, return) is left out.
/// `counter` ends one past the suffix that was used. A suffix already present
/// in `module` is skipped, so two copies of the same chain stay unique.
std::string rocMlirKernelName(ModuleOp module, ArrayRef<Operation *> ops,
                              int &counter);

} // namespace mlir::hip

#endif // HIP_DIALECT_TRANSFORMS_KERNELOUTLINE_H
