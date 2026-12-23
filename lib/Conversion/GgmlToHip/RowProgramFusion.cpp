/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- RowProgramFusion.cpp - Row-wise chains in one launch --------------===//
//
// The row-wise work between a graph's projections - RMS norms, products by
// weight vectors and scalars, sums of rows, quantizations - as programs of
// hip.row_program, one launch each, the rows kept in registers in between
// (a sandwich norm's post-norms, residual adds, layer scales and the next
// norm, which each would otherwise read and write the rows).
//
// The ops are grouped by the rows they share: every row operand and result
// of an elementwise op has the same rows, so values related through the ops
// do (a union-find over them). A group's ops are gathered in block order
// into clusters, each placed at its first op: an op joins the earliest
// cluster of its group at which all its operands are there - made by the
// cluster, or before it - so the work moves only earlier, never past what it
// reads.
//
//===----------------------------------------------------------------------===//

#include "GgmlToHipUtils.h"

#include "hip/row_program_abi.h"

#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/ADT/MapVector.h"

namespace mlir {
namespace hip {
namespace {

/// What a row op computes: `rows` its row operands (each the row type),
/// `vectors` its broadcast operands (K values or one).
struct RowOp {
  enum Kind { Norm, NormQ8, Quantize, Add, Mul } kind;
  Operation *op;
  SmallVector<Value> rows;
  SmallVector<Value> vectors;
  float epsilon = 0.0f;
};

int64_t lastExtent(Type type) {
  auto ranked = dyn_cast<RankedTensorType>(type);
  return ranked && ranked.getRank() >= 1 ? ranked.getShape().back()
                                         : ShapedType::kDynamic;
}

bool isF32Rows(Type type, int64_t k) {
  auto ranked = dyn_cast<RankedTensorType>(type);
  return ranked && ranked.getElementType().isF32() && ranked.getRank() >= 1 &&
         ranked.getShape().back() == k;
}

/// A static F32 operand of `k` values along its last dimension (the others
/// 1), or of one value.
bool isVector(Value value, int64_t k) {
  auto ranked = dyn_cast<RankedTensorType>(value.getType());
  if (!ranked || !ranked.hasStaticShape() || !ranked.getElementType().isF32())
    return false;
  if (ranked.getNumElements() == 1)
    return true;
  return ranked.getRank() >= 1 && ranked.getShape().back() == k &&
         ranked.getNumElements() == k;
}

std::optional<RowOp> classify(Operation *op) {
  if (op->getNumResults() != 1)
    return std::nullopt;
  auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!resultType)
    return std::nullopt;
  if (auto norm = dyn_cast<RmsNormOp>(op)) {
    const int64_t k = lastExtent(norm.getInput().getType());
    const int64_t rank = resultType.getRank();
    const int64_t axis = static_cast<int64_t>(norm.getAxis());
    auto scaleType = dyn_cast<RankedTensorType>(norm.getScale().getType());
    if ((axis != -1 && axis != rank - 1) || !isF32Rows(resultType, k) ||
        norm.getInput().getType() != resultType || !scaleType ||
        !scaleType.hasStaticShape() || scaleType.getNumElements() != k)
      return std::nullopt;
    return RowOp{RowOp::Norm,
                 op,
                 {norm.getInput()},
                 {norm.getScale()},
                 norm.getEpsilon().convertToFloat()};
  }
  if (auto norm = dyn_cast<RmsNormQ8_1Op>(op)) {
    const int64_t k = norm.getK();
    auto gammaType = cast<RankedTensorType>(norm.getGamma().getType());
    auto inputType = dyn_cast<RankedTensorType>(norm.getInput().getType());
    if (norm.getGate() || norm.getGroupWidth() != k || !inputType ||
        !isF32Rows(inputType, k) || gammaType.getNumElements() != k ||
        inputType.getRank() != resultType.getRank() ||
        inputType.getShape().drop_back() != resultType.getShape().drop_back())
      return std::nullopt;
    return RowOp{RowOp::NormQ8,
                 op,
                 {norm.getInput()},
                 {norm.getGamma()},
                 norm.getEpsilon().convertToFloat()};
  }
  if (auto quantize = dyn_cast<QuantizeQ8_1Op>(op)) {
    auto inputType =
        dyn_cast<RankedTensorType>(quantize.getActivation().getType());
    if (!isPlainQuantize(quantize) || quantize.getInputActivation() != "none" ||
        !inputType || !isF32Rows(inputType, quantize.getK()) ||
        inputType.getRank() != resultType.getRank() ||
        inputType.getShape().drop_back() != resultType.getShape().drop_back())
      return std::nullopt;
    return RowOp{RowOp::Quantize, op, {quantize.getActivation()}, {}};
  }
  Value lhs, rhs;
  RowOp::Kind kind;
  if (auto add = dyn_cast<AddOp>(op)) {
    lhs = add.getLhs(), rhs = add.getRhs(), kind = RowOp::Add;
  } else if (auto mul = dyn_cast<MulOp>(op)) {
    lhs = mul.getLhs(), rhs = mul.getRhs(), kind = RowOp::Mul;
  } else {
    return std::nullopt;
  }
  const int64_t k = resultType.getRank() >= 1 ? resultType.getShape().back()
                                              : ShapedType::kDynamic;
  if (!isF32Rows(resultType, k))
    return std::nullopt;
  RowOp row{kind, op, {}, {}};
  for (Value operand : {lhs, rhs}) {
    if (operand.getType() == resultType)
      row.rows.push_back(operand);
    else if (isVector(operand, k) &&
             // A sum takes a vector of K values (no scalar add opcode).
             (kind == RowOp::Mul ||
              cast<RankedTensorType>(operand.getType()).getNumElements() == k))
      row.vectors.push_back(operand);
    else
      return std::nullopt;
  }
  if (row.rows.empty())
    return std::nullopt;
  return row;
}

int64_t rowWidth(const RowOp &row) {
  return lastExtent(row.rows.front().getType());
}

struct Cluster {
  Operation *anchor;
  // The rows' type and width, taken before any cluster is fused (a fused
  // cluster's values are gone).
  RankedTensorType rowType;
  int64_t k = 0;
  SmallVector<RowOp> ops;
  DenseSet<Operation *> members;
};

/// `value` through reshapes, which keep its values in order.
Value throughReshapes(Value value) {
  while (Operation *definer = value.getDefiningOp()) {
    if (!isa<tensor::ReshapeOp, tensor::ExpandShapeOp, tensor::CollapseShapeOp>(
            definer))
      break;
    value = definer->getOperand(0);
  }
  return value;
}

class RowProgramBuilder {
public:
  RowProgramBuilder(func::FuncOp function) : function(function) {}

  void run() {
    Block &body = function.getBody().front();
    SmallVector<RowOp> rowOps;
    llvm::EquivalenceClasses<Value> groups;
    for (Operation &op : body) {
      std::optional<RowOp> row = classify(&op);
      if (!row || rowWidth(*row) % HIP_Q8_1_BLOCK_ELEMENTS != 0 ||
          rowWidth(*row) > 8192)
        continue;
      Value first = row->rows.front();
      groups.insert(first);
      for (Value value : row->rows)
        groups.unionSets(first, value);
      if (row->kind == RowOp::Norm || row->kind == RowOp::Add ||
          row->kind == RowOp::Mul)
        groups.unionSets(first, op.getResult(0));
      rowOps.push_back(*row);
    }
    // Group -> its clusters in creation order.
    llvm::MapVector<Value, SmallVector<std::unique_ptr<Cluster>>> clusters;
    for (RowOp &row : rowOps) {
      Value leader = groups.getLeaderValue(row.rows.front());
      auto &list = clusters[leader];
      Cluster *joined = nullptr;
      for (auto &cluster : list)
        if (canJoin(*cluster, row)) {
          joined = cluster.get();
          break;
        }
      if (!joined) {
        list.push_back(std::make_unique<Cluster>());
        joined = list.back().get();
        joined->anchor = row.op;
        joined->rowType = cast<RankedTensorType>(row.rows.front().getType());
        joined->k = rowWidth(row);
      }
      joined->ops.push_back(row);
      joined->members.insert(row.op);
      clusterOf[row.op] = joined;
    }
    // In block order of their anchors. A cluster that is not fused (one op
    // but a norm, or one that cannot be) leaves its ops where they are: a
    // later cluster reading them from before its anchor is not fused either.
    SmallVector<Cluster *> order;
    for (auto &entry : clusters)
      for (auto &cluster : entry.second)
        order.push_back(cluster.get());
    llvm::sort(order, [](Cluster *a, Cluster *b) {
      return a->anchor->isBeforeInBlock(b->anchor);
    });
    DenseSet<Operation *> stayed;
    for (Cluster *cluster : order) {
      const bool eligible =
          cluster->ops.size() >= 2 || cluster->ops.front().kind == RowOp::Norm;
      if (!eligible || readsLaterStayed(*cluster, stayed) ||
          failed(materialize(*cluster)))
        for (const RowOp &row : cluster->ops)
          stayed.insert(row.op);
    }
  }

private:
  func::FuncOp function;
  DenseMap<Operation *, Cluster *> clusterOf;
  // Values fused clusters replaced: their program's outputs.
  DenseMap<Value, Value> replaced;

  Value current(Value value) {
    auto found = replaced.find(value);
    return found == replaced.end() ? value : found->second;
  }

  /// Whether the cluster reads a value an op that stayed makes at or after
  /// its anchor.
  bool readsLaterStayed(Cluster &cluster, const DenseSet<Operation *> &stayed) {
    for (const RowOp &row : cluster.ops)
      for (Value value : row.rows) {
        Operation *definer = current(value).getDefiningOp();
        if (definer && stayed.contains(definer) &&
            !cluster.members.contains(definer) &&
            !definer->isBeforeInBlock(cluster.anchor))
          return true;
      }
    return false;
  }

  /// Where `value` is made, the clusters' ops at their anchors.
  Operation *effectiveDefiner(Value value) {
    Operation *definer = value.getDefiningOp();
    if (!definer)
      return nullptr;
    auto found = clusterOf.find(definer);
    return found == clusterOf.end() ? definer : found->second->anchor;
  }

  bool availableAt(Value value, Cluster &cluster) {
    Operation *definer = value.getDefiningOp();
    if (!definer || cluster.members.contains(definer))
      return true;
    Operation *effective = effectiveDefiner(value);
    return effective->getBlock() == cluster.anchor->getBlock() &&
           effective->isBeforeInBlock(cluster.anchor);
  }

  /// A vector's source at the anchor: through its reshapes, a constant
  /// cloned there when it comes later.
  bool vectorAvailable(Value value, Cluster &cluster) {
    Value root = throughReshapes(value);
    return availableAt(root, cluster) || root.getDefiningOp<ConstantOp>();
  }

  bool canJoin(Cluster &cluster, const RowOp &row) {
    if (cluster.k != rowWidth(row) ||
        cluster.rowType != row.rows.front().getType())
      return false;
    for (Value value : row.rows)
      if (!availableAt(value, cluster))
        return false;
    for (Value value : row.vectors)
      if (!vectorAvailable(value, cluster))
        return false;
    return true;
  }

  LogicalResult materialize(Cluster &cluster);
};

LogicalResult RowProgramBuilder::materialize(Cluster &cluster) {
  OpBuilder builder(cluster.anchor);
  Location loc = cluster.anchor->getLoc();
  const int64_t k = cluster.k;
  RankedTensorType rowType = cluster.rowType;
  Value context = cluster.ops.front().op->getOperand(0);

  // External rows, vectors; the program.
  SmallVector<Value> rows, vectors;
  SmallVector<Type> outputTypes;
  SmallVector<std::pair<Value, int>> exported; // result -> output index
  DenseMap<Value, int> rowIndex, vectorIndex;
  SmallVector<int32_t> code;
  DenseMap<Value, int> registerOf;
  SmallVector<bool> busy(HIP_ROW_PROGRAM_MAX_REGISTERS, false);
  int registersUsed = 0;
  auto isExternalUse = [&](OpOperand &use) {
    return !cluster.members.contains(use.getOwner());
  };
  // Whether a result is read outside, other than for its extents.
  auto readOutside = [&](Value result) {
    return llvm::any_of(result.getUses(), [&](OpOperand &use) {
      return isExternalUse(use) && !isa<tensor::DimOp>(use.getOwner());
    });
  };
  // The ops whose results something reads: outside, or a needed op.
  DenseSet<Operation *> needed;
  for (const RowOp &row : llvm::reverse(cluster.ops)) {
    Value result = row.op->getResult(0);
    const bool read = readOutside(result) ||
                      llvm::any_of(result.getUsers(), [&](Operation *u) {
                        return needed.contains(u);
                      });
    if (read)
      needed.insert(row.op);
  }
  // In-cluster uses left of each value, to free its register.
  DenseMap<Value, int> usesLeft;
  for (const RowOp &row : cluster.ops)
    if (needed.contains(row.op))
      for (Value value : row.rows)
        ++usesLeft[value];

  auto allocate = [&]() -> int {
    for (int r : llvm::seq<int>(HIP_ROW_PROGRAM_MAX_REGISTERS))
      if (!busy[r]) {
        busy[r] = true;
        registersUsed = std::max(registersUsed, r + 1);
        return r;
      }
    return -1;
  };
  auto emit = [&](int op, int dst, int a, int b) {
    code.append({op, dst, a, b});
  };
  auto release = [&](Value value) {
    auto found = registerOf.find(value);
    if (found != registerOf.end() && --usesLeft[value] == 0) {
      busy[found->second] = false;
      registerOf.erase(found);
    }
  };
  // A value's register, loading an external row the first time.
  auto operand = [&](Value value) -> int {
    auto found = registerOf.find(value);
    if (found != registerOf.end())
      return found->second;
    auto [slot, inserted] = rowIndex.try_emplace(value, rows.size());
    if (inserted)
      rows.push_back(current(value));
    const int r = allocate();
    if (r < 0)
      return -1;
    emit(HIP_ROW_LOAD, r, slot->second, 0);
    registerOf[value] = r;
    return r;
  };
  auto vector = [&](Value value) -> int {
    Value root = throughReshapes(value);
    auto [slot, inserted] = vectorIndex.try_emplace(root, vectors.size());
    if (inserted)
      vectors.push_back(root);
    return slot->second;
  };
  auto addOutput = [&](Value result) -> int {
    outputTypes.push_back(result.getType());
    exported.push_back({result, static_cast<int>(outputTypes.size()) - 1});
    return static_cast<int>(outputTypes.size()) - 1;
  };
  auto epsilon = [](float value) {
    int32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  };

  for (const RowOp &row : cluster.ops) {
    if (!needed.contains(row.op))
      continue;
    Value result = row.op->getResult(0);
    SmallVector<int> in;
    for (Value value : row.rows) {
      const int r = operand(value);
      if (r < 0)
        return failure();
      in.push_back(r);
    }
    // The registers the operands free after this op: a result may reuse one.
    for (Value value : row.rows)
      release(value);
    int dst = -1;
    switch (row.kind) {
    case RowOp::Norm:
    case RowOp::NormQ8: {
      dst = allocate();
      if (dst < 0)
        return failure();
      emit(HIP_ROW_RMS, 0, in[0], epsilon(row.epsilon));
      emit(HIP_ROW_SCALE, dst, in[0], 0);
      emit(HIP_ROW_MUL_VECTOR, dst, dst, vector(row.vectors[0]));
      if (row.kind == RowOp::NormQ8) {
        if (readOutside(result))
          emit(HIP_ROW_STORE_Q8, addOutput(result), dst, 0);
        busy[dst] = false;
        continue;
      }
      break;
    }
    case RowOp::Quantize:
      if (readOutside(result))
        emit(HIP_ROW_STORE_Q8, addOutput(result), in[0], 0);
      continue;
    case RowOp::Add:
    case RowOp::Mul: {
      dst = allocate();
      if (dst < 0)
        return failure();
      if (in.size() == 2) {
        emit(row.kind == RowOp::Add ? HIP_ROW_ADD : HIP_ROW_MUL, dst, in[0],
             in[1]);
      } else {
        Value v = row.vectors[0];
        const bool scalar =
            cast<RankedTensorType>(v.getType()).getNumElements() == 1;
        emit(row.kind == RowOp::Add
                 ? HIP_ROW_ADD_VECTOR
                 : (scalar ? HIP_ROW_MUL_SCALAR : HIP_ROW_MUL_VECTOR),
             dst, in[0], vector(v));
      }
      break;
    }
    }
    if (readOutside(result))
      emit(HIP_ROW_STORE, addOutput(result), dst, 0);
    if (usesLeft.lookup(result) > 0)
      registerOf[result] = dst;
    else
      busy[dst] = false;
  }
  if (outputTypes.empty() || rows.empty() ||
      rows.size() > HIP_ROW_PROGRAM_MAX_ROWS ||
      vectors.size() > HIP_ROW_PROGRAM_MAX_VECTORS ||
      outputTypes.size() > HIP_ROW_PROGRAM_MAX_OUTPUTS ||
      code.size() / 4 > HIP_ROW_PROGRAM_MAX_INSTRUCTIONS)
    return failure();

  // A result read outside only for its extents reads the rows': a Q8_1
  // value's leading ones only.
  DenseSet<Value> exportedSet;
  for (auto [result, index] : exported)
    exportedSet.insert(result);
  for (const RowOp &row : cluster.ops) {
    Value result = row.op->getResult(0);
    if (exportedSet.contains(result))
      continue;
    for (OpOperand &use : result.getUses()) {
      if (!isExternalUse(use))
        continue;
      auto dim = dyn_cast<tensor::DimOp>(use.getOwner());
      std::optional<int64_t> index =
          dim ? dim.getConstantIndex() : std::nullopt;
      if (!index ||
          (result.getType() != rowType && *index >= rowType.getRank() - 1))
        return failure();
    }
  }

  // The vectors as 1-D tensors at the anchor, constants cloned there.
  SmallVector<Value> flatVectors;
  for (Value root : vectors) {
    Value source = root;
    if (auto constant = root.getDefiningOp<ConstantOp>();
        constant && !(constant->getBlock() == cluster.anchor->getBlock() &&
                      constant->isBeforeInBlock(cluster.anchor)))
      source = builder.clone(*constant)->getResult(0);
    auto type = cast<RankedTensorType>(source.getType());
    if (type.getRank() != 1) {
      SmallVector<ReassociationIndices> all(1);
      for (int64_t d : llvm::seq<int64_t>(type.getRank()))
        all[0].push_back(d);
      source = tensor::CollapseShapeOp::create(
          builder, loc,
          RankedTensorType::get({type.getNumElements()}, type.getElementType()),
          source, all);
    }
    flatVectors.push_back(source);
  }
  // The outputs' inits, their extents the rows'.
  Value shapeSource = rows.front();
  SmallVector<Value> inits;
  for (Type type : outputTypes) {
    Value init = createGgmlEmptyTensor(
        builder, loc, cast<RankedTensorType>(type), shapeSource);
    if (!init)
      return failure();
    inits.push_back(init);
  }
  auto program = RowProgramOp::create(
      builder, loc, outputTypes, context, rows, flatVectors, inits,
      builder.getI64IntegerAttr(k),
      builder.getI64IntegerAttr(std::max(registersUsed, 1)),
      builder.getDenseI32ArrayAttr(code));
  // Uses outside read the program's outputs; extents alone, the rows'.
  DenseMap<Value, Value> replacement;
  for (auto [result, index] : exported) {
    replacement[result] = program.getResultTensors()[index];
    replaced[result] = program.getResultTensors()[index];
  }
  for (const RowOp &row : cluster.ops) {
    Value result = row.op->getResult(0);
    Value with = replacement.lookup(result);
    for (OpOperand &use : llvm::make_early_inc_range(result.getUses())) {
      if (!isExternalUse(use))
        continue;
      if (with) {
        use.set(with);
        continue;
      }
      // Read only for its extents: the rows' (checked above).
      use.set(shapeSource);
    }
  }
  for (const RowOp &row : llvm::reverse(cluster.ops))
    row.op->erase();
  return success();
}

} // namespace

void fuseHipRowPrograms(ModuleOp module) {
  module.walk([](func::FuncOp function) {
    if (!function.isExternal())
      RowProgramBuilder(function).run();
  });
}

} // namespace hip
} // namespace mlir
