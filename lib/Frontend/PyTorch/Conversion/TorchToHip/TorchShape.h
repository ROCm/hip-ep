/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/// \file
/// Shape support for the Torch -> HIP conversion patterns.
///
/// A `?` dimension stays dynamic through the conversion: a pattern sizes each
/// dynamic result dim from its operands or reports a match failure. Sizes are
/// index-typed OpFoldResults (a constant index attribute or an index value),
/// the tensor dialect's mixed-size idiom; i64 appears only in shape operands
/// (shapeTensor). Every destination comes from createEmpty, which emits
/// exactly the static tensor.empty for a static type and otherwise requires a
/// size for every `?` dim, so no pattern can leave a dynamic dim unsized or
/// guess it.
///
/// Two dynamic sizes are equal only when proveEqual shows it: by tracing each
/// to where it comes from (tensor.dim, tensor.empty, collapse/expand and
/// reshape shapes, slice sizes, destination-style ops), by torch.export's
/// shape symbols (two origins bound to the same shape expression;
/// SymbolicShapeScope), then by MLIR's ValueBounds analysis over the size
/// arithmetic that remains. Patterns that need equal sizes call
/// requireEqualDims, which reports a match failure instead of assuming. Keep
/// sizes in that provable form: prefer collapse_shape/expand_shape over
/// tensor.reshape (reshapeTo below), whose result dims are its shape operand
/// and so cannot be related to its input.
///
/// Every helper that can fail validates before it creates an operation, so a
/// failed match leaves the IR unchanged.

#ifndef HIP_FRONTEND_PYTORCH_TORCH_SHAPE_H
#define HIP_FRONTEND_PYTORCH_TORCH_SHAPE_H

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Transforms/DialectConversion.h"

#include <memory>
#include <optional>

namespace mlir::hip::pytorch {

//===----------------------------------------------------------------------===//
// Sizes and destinations
//===----------------------------------------------------------------------===//

/// The only destination builder of the dynamic conversion.
///
/// A static `type` gives `tensor.empty() : type` and creates nothing else;
/// `sizes` may be empty then. Otherwise `sizes` has one entry per dim
/// (tensor::getMixedSizes style):
/// - a static dim of `type` wins; a constant entry that contradicts it is a
///   match failure;
/// - a dynamic dim takes its entry; a negative constant is a match failure.
/// A dynamic `type` without sizes fails with "no shape rule for dynamic result
/// dim d".
FailureOr<Value> createEmpty(ConversionPatternRewriter &rewriter, Operation *op,
                             RankedTensorType type,
                             ArrayRef<OpFoldResult> sizes);

/// createEmpty with the sizes of `source` (same-shape results: unary ops,
/// casts, normalization). A static `type` never looks at `source`.
FailureOr<Value> createEmptyLike(ConversionPatternRewriter &rewriter,
                                 Operation *op, RankedTensorType type,
                                 Value source);

/// tensor.empty of `element` with the shape of `like`: the static
/// tensor.empty for a static shape, otherwise one with the sizes read from
/// `like` at run time. For a result that has the shape of an operand.
Value emptyLike(OpBuilder &builder, Location loc, Value like, Type element);

/// A shape operand (tensor<Nxi64>) for ops that take their shape as a tensor:
/// a dense arith.constant when every size is constant, otherwise
/// tensor.from_elements of i64 values.
Value shapeTensor(OpBuilder &builder, Location loc,
                  ArrayRef<OpFoldResult> sizes);

/// `input` reshaped to `type` with result sizes `sizes`. When the shapes are
/// related by a reassociation this is tensor.collapse_shape or
/// tensor.expand_shape, which keep result dims provably tied to the input;
/// otherwise tensor.reshape with shapeTensor(sizes), whose dynamic result dims
/// proveEqual knows only as `sizes`, not in terms of the input.
///
/// The reassociation comes from the tensor types alone, so it is used only when
/// `sizes` are shown to be the products it implies. `inferredAxis` is the axis
/// of a -1 in the size list: its size is the element count divided by the other
/// sizes, so it follows once the others are shown.
Value reshapeTo(OpBuilder &builder, Location loc, Value input,
                RankedTensorType type, ArrayRef<OpFoldResult> sizes,
                std::optional<unsigned> inferredAxis = std::nullopt);

/// `size` as an index-typed OpFoldResult: constants become index attributes,
/// index values stay, integer values become their index source or an
/// arith.index_cast.
OpFoldResult toIndexSize(OpBuilder &builder, Location loc, OpFoldResult size);

//===----------------------------------------------------------------------===//
// Integer lists
//===----------------------------------------------------------------------===//

/// A converted `!torch.list<int>` read as sizes: each element is a constant
/// (index attribute) or an index value. A run-time int that is an index cast
/// of a dim (aten.size.int) is taken as that dim, so it stays provable.
struct MixedIntList {
  SmallVector<OpFoldResult> elements;

  bool isConstant() const;
  /// The constants, if every element is one.
  std::optional<SmallVector<int64_t>> getConstants() const;
};

/// Reads a converted integer list (a rank-1 i64 tensor built by
/// tensor.from_elements, or a dense arith.constant). Fails for any other
/// producer.
FailureOr<MixedIntList> matchMixedIntList(OpBuilder &builder, Location loc,
                                          Value converted);

//===----------------------------------------------------------------------===//
// Proofs and guards
//===----------------------------------------------------------------------===//

/// Compare two extents by tracing their origins, resolving shape symbols, and
/// querying ValueBounds for the remaining arithmetic.
///
/// \returns True or false if the relation can be proved, or failure if it
/// remains unknown.
FailureOr<bool> proveEqual(OpFoldResult lhs, OpFoldResult rhs);

/// proveEqual of dim `dim` of `shaped` and `size`, without creating a
/// tensor.dim.
FailureOr<bool> proveDimEqual(Value shaped, int64_t dim, OpFoldResult size);

/// proveEqual of dim `lhsDim` of `lhs` and dim `rhsDim` of `rhs`, without
/// creating tensor.dim ops.
FailureOr<bool> proveDimsEqual(Value lhs, int64_t lhsDim, Value rhs,
                               int64_t rhsDim);

/// Whether the two size lists have the same rank and every pair is provably
/// equal. Matching tensor types are not enough: `?x?` is both [s0, s1] and
/// [s1, s0], so a reshape or expand may only be dropped on this proof.
bool proveAllEqual(ArrayRef<OpFoldResult> lhs, ArrayRef<OpFoldResult> rhs);

/// Whether `lhs <= rhs` can be shown, as proveEqual.
bool proveLE(OpFoldResult lhs, OpFoldResult rhs);

/// Succeeds when `lhs` and `rhs` are provably equal; otherwise reports
/// "<what>: sizes differ" or "<what>: cannot prove equal sizes" as a match
/// failure of `op`.
LogicalResult requireEqualDims(ConversionPatternRewriter &rewriter,
                               Operation *op, OpFoldResult lhs,
                               OpFoldResult rhs, const Twine &what);

/// Succeeds for a statically shaped `value`; otherwise reports
/// "<what> requires a static shape, got <type>" as a match failure of `op`.
/// For kernels and lowerings that need compile-time extents.
LogicalResult requireStatic(ConversionPatternRewriter &rewriter, Operation *op,
                            Value value, const Twine &what);

/// Registers the upstream ValueBounds models proveEqual relies on (tensor and
/// arith).
void registerShapeInterfaces(DialectRegistry &registry);

//===----------------------------------------------------------------------===//
// torch.export shape symbols
//===----------------------------------------------------------------------===//

// torch.export names every dynamic size with a shape symbol and binds each
// tensor's sizes to expressions of those symbols (torch.bind_symbolic_shape).
// Two inputs that share a symbol, e.g. inputs_embeds [1, s0, 2048] and
// position_ids [3, 1, s0], have equal sizes in every call the exported program
// accepts, although nothing in the graph relates them. Before the conversion
// the bindings of function arguments become kSymbolicShapeArgAttr, an
// AffineMapAttr with no dims, one symbol per torch.symbolic_int of the
// function (in order) and one result per tensor dim.
//
// While a SymbolicShapeScope is active, the proofs read them: a size whose
// origin is a function argument dim bound to an expression stands for that
// expression, so origins bound to the same expression are one size, and an
// origin bound to a constant is that constant. Only identical (simplified)
// expressions are equal; nothing is inferred from two different ones. This
// trusts torch.export's input constraints: the compiled graph, like the
// exported program, is only valid for inputs whose sizes satisfy them. The
// runtime checks them before every run.

inline constexpr llvm::StringLiteral kSymbolicShapeArgAttr =
    "hip_pytorch.symbolic_shape";

/// Makes the shape symbols of one function available to the proofs on this
/// thread until destroyed. Function arguments are read from
/// kSymbolicShapeArgAttr.
class SymbolicShapeScope {
public:
  SymbolicShapeScope();
  ~SymbolicShapeScope();
  SymbolicShapeScope(const SymbolicShapeScope &) = delete;
  SymbolicShapeScope &operator=(const SymbolicShapeScope &) = delete;

  struct Facts;

private:
  std::unique_ptr<Facts> facts;
  Facts *previous;
};

/// Records that the dynamic dims of `value`, a converted result, are the
/// results of `shape`. No-op without an active SymbolicShapeScope or if the
/// rank does not match.
void recordSymbolicShape(Value value, AffineMap shape);

} // namespace mlir::hip::pytorch

#endif // HIP_FRONTEND_PYTORCH_TORCH_SHAPE_H
