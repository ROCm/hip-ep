/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Conversion/HipToLLVM/Passes.h"
#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/IR/RuntimeAccessOpInterface.h"
#include "mlir/IR/DialectRegistry.h"

using namespace mlir;
using namespace mlir::hip;

namespace {
template <typename Op, bool Mapped = false>
struct OrderedAccess
    : RuntimeAccessOpInterface::ExternalModel<OrderedAccess<Op, Mapped>, Op> {
  bool supportsHostMappedInputs(Operation *) const { return Mapped; }
};

template <typename Op> using MappedInputAccess = OrderedAccess<Op, true>;
} // namespace

template <template <typename> class Model, typename... Ops>
static void attachAll(MLIRContext *ctx) {
  (Ops::template attachInterface<Model<Ops>>(*ctx), ...);
}

void mlir::hip::registerRuntimeAccessOpInterfaceExternalModels(
    DialectRegistry &registry) {
  registry.addExtension(+[](MLIRContext *ctx, HipDialect *) {
    // Register only guarantees audited against the native lowering/runtime.
    // An unregistered op provides no ordering or mapped-input guarantee.
    attachAll<MappedInputAccess, CastOp, AddOp, PadOp, SliceOp>(ctx);
    attachAll<OrderedAccess, MulOp, MinOp, MaxOp, SubOp, GqaOp, NonZeroOp,
              AndOp, OrOp, NotOp, EqualOp, LessOp, WhereOp, ExpandOp, GatherOp,
              GatherElementsOp, ScatterElementsOp, CumSumOp, GeluOp, SigmoidOp,
              TanhOp, SoftplusOp, SwishOp, SqrtOp, ReciprocalOp, ReduceMeanOp,
              ReduceSumOp, RmsNormOp, SkipRmsNormOp, SkipLayerNormOp, RopeOp,
              MatmulOp, MatMulNBitsOp, QMoEOp, MiopenSoftmaxOp,
              ScaledMaskedSoftmaxOp, ReverseOp, ConcatOp, TopKOp>(ctx);
  });
}
