/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_DIALECT_H
#define HIP_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/StringRef.h"

#include "hip/Dialect/Hip/IR/HipDialect.h.inc"

#define GET_TYPEDEF_CLASSES
#include "hip/Dialect/Hip/IR/HipTypes.h.inc"

#include "hip/Dialect/Hip/IR/HipEnums.h.inc"

#define GET_ATTRDEF_CLASSES
#include "hip/Dialect/Hip/IR/HipAttrs.h.inc"

// Generated header for `HipQuantCapableOpInterface`. Must precede
// HipOps.h.inc; its verifier and default methods need the decls below.
#include "mlir/Dialect/Quant/IR/QuantTypes.h"
#include "mlir/IR/TypeUtilities.h"
namespace mlir::hip {
::llvm::LogicalResult verifyQuantTypes(::mlir::Operation *op,
                                       ::mlir::ValueRange operands);
} // namespace mlir::hip
#include "hip/Dialect/Hip/IR/HipQuantCapableOpInterface.h.inc"

// Generated header for the `HipDpsOp` C++ interface class (TableGen def
// `HipDpsOpInterface`). Must precede HipOps.h.inc — every Hip_DpsOp's
// generated declaration references `HipDpsOp::Trait`.
#include "hip/Dialect/Hip/IR/HipDpsOpInterface.h.inc"

// Generated header for the `OpStateOpInterface` C++ interface class. Must
// precede HipOps.h.inc — stateful ops reference `OpStateOpInterface::Trait`.
#include "hip/Dialect/Hip/IR/HipOpStateInterface.h.inc"

// Generated header for `ElementMoveOpInterface`. Must precede HipOps.h.inc.
#include "hip/Dialect/Hip/IR/HipElementMoveInterface.h.inc"

namespace mlir {
class DialectRegistry;
namespace hip {
/// Attaches ElementMoveOpInterface to the tensor view ops
/// (insert_slice, extract_slice, expand_shape, collapse_shape). Defined in
/// lib/Dialect/Hip/IR/HipElementMoveInterface.cpp.
void registerElementMoveExternalModels(DialectRegistry &registry);
} // namespace hip
} // namespace mlir

namespace mlir {
namespace hip {
/// Values of the `pool_mode` attribute of `hip.pool`. They are also the
/// HIPDNN_EP_POOL_* values of the runtime (lib/Runtime/hipdnn_ep_runtime.h),
/// which compiler code does not include: the runtime keeps its own copy, so
/// a new mode is added there and here together.
inline constexpr int64_t kPoolAverage = 0;
inline constexpr int64_t kPoolMax = 1;
inline constexpr int64_t kPoolLp = 2;

/// Discardable attribute names stamped on `hip.alloc_output` by
/// `hip-use-output-allocator` and consumed by `AllocOutputOpLowering`. They
/// describe the ONNX / func.return ("ABI") output shape when it differs from
/// the internal compute buffer rank:
///   * **Collapse** (internal rank > external): `abi_groups` has one entry per
///     **external** dim -- how many consecutive **internal** dims it folds.
///   * **Expand** (internal rank < external): `abi_groups` has one entry per
///     **internal** dim -- how many consecutive **external** dims it expands
///     into.
///
/// The mapping is captured while the view reassociation is still explicit,
/// i.e. BEFORE `expand-strided-metadata` decomposes the view op. The lowering
/// re-computes each external dim from the internal alloc sizes (which
/// dominate):
///   kAbiShapeAttrName  : DenseI64ArrayAttr -- external (ONNX) shape.
///   kAbiGroupsAttrName : DenseI64ArrayAttr -- reassociation group sizes; see
///                        collapse vs expand semantics above (entries sum to
///                        internal rank for collapse, external rank for
///                        expand).
inline constexpr ::llvm::StringLiteral kAbiShapeAttrName = "hipdnn.abi_shape";
inline constexpr ::llvm::StringLiteral kAbiGroupsAttrName = "hipdnn.abi_groups";

/// Shared helper for `OpStateOpInterface::generateOpStateInit` bodies: declare
/// (or look up) the extern construct symbol `ctorSymbol` with signature
/// `(RuntimeState*, i32 slot, i64 x N) -> i8`, emit the call passing
/// `statePtr`, the `slot` constant, and `i64Args` as constants, and return the
/// i8 result (vestigial, always 0). The construct symbol stores the built state
/// into op_states[slot] itself (via hipdnn_ep_op_state_set), so the caller
/// (--generate-op-state-init) does not emit a separate store. Defined in
/// lib/Dialect/Hip/IR/HipOpStateInterface.cpp.
::mlir::Value emitOpStateConstruct(::mlir::OpBuilder &builder,
                                   ::mlir::Location loc, ::mlir::Value statePtr,
                                   int32_t slot, ::llvm::StringRef ctorSymbol,
                                   ::llvm::ArrayRef<int64_t> i64Args);
} // namespace hip
} // namespace mlir

#define GET_OP_CLASSES
#include "hip/Dialect/Hip/IR/HipOps.h.inc"

namespace mlir::hip {
/// Check the physical row widths used by offset MatMulNBits lowering.
LogicalResult verifyMatMulNBitsRowLayout(MatMulNBitsOp op);
} // namespace mlir::hip

#endif // HIP_DIALECT_H
