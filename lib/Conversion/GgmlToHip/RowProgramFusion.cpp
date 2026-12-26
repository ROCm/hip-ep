/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- RowProgramFusion.cpp - Row-wise chains in one launch --------------===//
//
// The row-wise work between a graph's projections - RMS and layer norms,
// products by weight vectors and scalars, sums of rows, GELU, clamps (a
// minimum and a maximum by a scalar), quantizations and conversions to and
// from f16 - as programs of hip.row_program, one
// launch each, the rows kept in registers in between (a sandwich norm's
// post-norms, residual adds, layer scales and the next norm, or an encoder
// block's bias, residual and layer norm around its f16 products, which each
// would otherwise read and write the rows). An f16 row widened to f32 for an
// op (hip.cast) is read by the program as it is, F16.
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

#include <map>

namespace mlir {
namespace hip {
namespace {

/// What a row op computes: `rows` its row operands (each the row type),
/// `vectors` its broadcast operands (K values or one).
struct RowOp {
  enum Kind {
    Norm,
    NormQ8,
    Quantize,
    Add,
    Mul,
    Min,
    Max,
    LayerNorm,
    Gelu,
    ToHalf
  } kind;
  Operation *op;
  SmallVector<Value> rows;
  SmallVector<Value> vectors;
  float epsilon = 0.0f;
  // Gelu: its tanh form.
  bool tanh = false;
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

/// Whether two row types have the same rows (element types aside).
bool sameRows(Type a, Type b) {
  auto ra = dyn_cast<RankedTensorType>(a), rb = dyn_cast<RankedTensorType>(b);
  return ra && rb && ra.getShape() == rb.getShape();
}

/// Whether `op` is a hip.cast of rows from `from` to `to` elements.
bool isRowCast(Operation *op, Type from, Type to) {
  auto cast = dyn_cast_or_null<CastOp>(op);
  if (!cast)
    return false;
  auto input = dyn_cast<RankedTensorType>(cast.getInput().getType());
  auto result =
      dyn_cast<RankedTensorType>(cast.getResultTensors()[0].getType());
  return input && result && input.getElementType() == from &&
         result.getElementType() == to && input.getShape() == result.getShape();
}

/// A row operand as the program reads it: an f16 product's rows widened to
/// f32 by a hip.cast, the product's f16 rows (loaded as F16, the same
/// values).
Value rowSource(Value value) {
  Operation *definer = value.getDefiningOp();
  Builder types(value.getContext());
  if (isRowCast(definer, types.getF16Type(), types.getF32Type()) &&
      cast<CastOp>(definer).getInput().getDefiningOp<MatmulOp>())
    return cast<CastOp>(definer).getInput();
  return value;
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

/// Whether `value` is read by products only (its extents aside): an f16
/// product's operand.
bool readByProducts(Value value) {
  bool read = false;
  for (Operation *user : value.getUsers()) {
    if (isa<tensor::DimOp>(user))
      continue;
    if (!isa<MatmulOp>(user))
      return false;
    read = true;
  }
  return read;
}

/// Whether `value`'s rows are f16 values (an f16 row a program reads).
bool isHalfRows(Value value) {
  return cast<RankedTensorType>(value.getType()).getElementType().isF16();
}

/// Whether `result` is narrowed to f16 by a hip.cast (an f16 product's
/// operand): a program writes its F16 rows directly.
bool feedsNarrowing(Value result) {
  Builder types(result.getContext());
  return llvm::any_of(result.getUsers(), [&](Operation *user) {
    return isRowCast(user, types.getF32Type(), types.getF16Type()) &&
           readByProducts(user->getResult(0));
  });
}

/// The rows an elementwise min, max, sum or product reads.
SmallVector<Value, 2> elementwiseInputs(Operation *op) {
  if (auto min = dyn_cast<MinOp>(op))
    return {min.getLhs(), min.getRhs()};
  if (auto max = dyn_cast<MaxOp>(op))
    return {max.getLhs(), max.getRhs()};
  if (auto add = dyn_cast<AddOp>(op))
    return {add.getLhs(), add.getRhs()};
  if (auto mul = dyn_cast<MulOp>(op))
    return {mul.getLhs(), mul.getRhs()};
  return {};
}

/// Whether `value` is an f16 product's rows, or made of them by a few
/// elementwise ops (a clamp of an encoder's product).
bool fromHalfRows(Value value, int depth = 4) {
  if (isHalfRows(rowSource(value)))
    return true;
  Operation *definer = value.getDefiningOp();
  if (depth == 0 || !definer)
    return false;
  return llvm::any_of(elementwiseInputs(definer), [&](Value input) {
    return input.getType() == value.getType() && fromHalfRows(input, depth - 1);
  });
}

/// Whether `result` is narrowed to f16 for a product, directly or after a
/// few elementwise ops (a clamp before an encoder's product).
bool narrowedThroughRowOps(Value result, int depth = 4) {
  if (feedsNarrowing(result))
    return true;
  return depth > 0 && llvm::any_of(result.getUsers(), [&](Operation *user) {
           return !elementwiseInputs(user).empty() &&
                  user->getNumResults() == 1 &&
                  narrowedThroughRowOps(user->getResult(0), depth - 1);
         });
}

std::optional<RowOp> classifyAny(Operation *op);

/// The row op `op` is. Layer norms, GELUs and rows whose width no 32 divides
/// join programs only where they save an f16 conversion (an encoder's f16
/// products'): they read an f16 row or are narrowed to f16, directly or
/// through a few elementwise ops (a clamp).
std::optional<RowOp> classify(Operation *op) {
  std::optional<RowOp> row = classifyAny(op);
  if (!row)
    return std::nullopt;
  const bool half =
      row->kind == RowOp::ToHalf ||
      llvm::any_of(row->rows, [](Value rows) { return fromHalfRows(rows); }) ||
      narrowedThroughRowOps(op->getResult(0));
  const int64_t width = lastExtent(row->rows.front().getType());
  if (ShapedType::isDynamic(width) ||
      (!half && (row->kind == RowOp::LayerNorm || row->kind == RowOp::Gelu ||
                 width % HIP_Q8_1_BLOCK_ELEMENTS != 0)))
    return std::nullopt;
  return row;
}

std::optional<RowOp> classifyAny(Operation *op) {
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
  if (auto norm = dyn_cast<LayerNormOp>(op)) {
    const int64_t k = lastExtent(norm.getInput().getType());
    const int64_t rank = resultType.getRank();
    const int64_t axis = norm.getAxis();
    auto vectorOk = [&](Value v) {
      auto type = dyn_cast<RankedTensorType>(v.getType());
      return type && type.hasStaticShape() && type.getElementType().isF32() &&
             type.getNumElements() == k;
    };
    if ((axis != -1 && axis != rank - 1) || norm.getOutputs().size() != 1 ||
        norm.getStashType() != 1 || norm.getQdqInputScale() ||
        norm.getQdqOutputScale() || !isF32Rows(resultType, k) ||
        !sameRows(norm.getInput().getType(), resultType) ||
        !vectorOk(norm.getScale()) ||
        (norm.getBias() && !vectorOk(norm.getBias())))
      return std::nullopt;
    Value input = rowSource(norm.getInput());
    RowOp row{RowOp::LayerNorm,
              op,
              {input},
              {norm.getScale()},
              norm.getEpsilon().convertToFloat()};
    if (norm.getBias())
      row.vectors.push_back(norm.getBias());
    return row;
  }
  if (auto gelu = dyn_cast<GeluOp>(op)) {
    const int64_t k = lastExtent(resultType);
    const StringRef approximate = gelu.getApproximate();
    if (!isF32Rows(resultType, k) ||
        !sameRows(gelu.getInput().getType(), resultType) ||
        (approximate != "none" && approximate != "tanh"))
      return std::nullopt;
    RowOp row{RowOp::Gelu, op, {rowSource(gelu.getInput())}, {}};
    row.tanh = approximate == "tanh";
    return row;
  }
  {
    // An f16 product's operand (its only readers products).
    Builder types(op->getContext());
    if (isRowCast(op, types.getF32Type(), types.getF16Type()) &&
        readByProducts(op->getResult(0)))
      return RowOp{RowOp::ToHalf, op, {cast<CastOp>(op).getInput()}, {}};
  }
  Value lhs, rhs;
  RowOp::Kind kind;
  if (auto add = dyn_cast<AddOp>(op)) {
    lhs = add.getLhs(), rhs = add.getRhs(), kind = RowOp::Add;
  } else if (auto mul = dyn_cast<MulOp>(op)) {
    lhs = mul.getLhs(), rhs = mul.getRhs(), kind = RowOp::Mul;
  } else if (auto min = dyn_cast<MinOp>(op)) {
    lhs = min.getLhs(), rhs = min.getRhs(), kind = RowOp::Min;
  } else if (auto max = dyn_cast<MaxOp>(op)) {
    lhs = max.getLhs(), rhs = max.getRhs(), kind = RowOp::Max;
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
      row.rows.push_back(rowSource(operand));
    else if (isVector(operand, k) &&
             // A sum takes a vector of K values (no scalar add opcode).
             (kind != RowOp::Add ||
              cast<RankedTensorType>(operand.getType()).getNumElements() == k))
      row.vectors.push_back(operand);
    else
      return std::nullopt;
  }
  // A minimum or maximum of a row by a scalar (a clamp's bound): of two rows
  // or by K values it has no opcode.
  if (row.rows.empty() ||
      ((kind == RowOp::Min || kind == RowOp::Max) &&
       (row.vectors.size() != 1 ||
        cast<RankedTensorType>(row.vectors[0].getType()).getNumElements() !=
            1)))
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
      // Q8_1 rows are whole blocks of 32.
      const bool quantizes =
          row && (row->kind == RowOp::NormQ8 || row->kind == RowOp::Quantize);
      if (!row || rowWidth(*row) > 8192 ||
          (quantizes && rowWidth(*row) % HIP_Q8_1_BLOCK_ELEMENTS != 0))
        continue;
      Value first = row->rows.front();
      groups.insert(first);
      for (Value value : row->rows)
        groups.unionSets(first, value);
      if (row->kind != RowOp::NormQ8 && row->kind != RowOp::Quantize)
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
        joined->rowType = RankedTensorType::get(
            cast<RankedTensorType>(row.rows.front().getType()).getShape(),
            Builder(row.op->getContext()).getF32Type());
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
    // One op alone is worth a program when it is an RMS norm, or when it
    // reads an f16 row (the widening cast it saves). Asked before any
    // program is made: making one erases the ops whose rows later clusters
    // name.
    DenseSet<Cluster *> readsHalf;
    for (Cluster *cluster : order)
      if (llvm::any_of(cluster->ops, [](const RowOp &row) {
            return llvm::any_of(row.rows, isHalfRows);
          }))
        readsHalf.insert(cluster);
    DenseSet<Operation *> stayed;
    for (Cluster *cluster : order) {
      const bool eligible = cluster->ops.size() >= 2 ||
                            cluster->ops.front().kind == RowOp::Norm ||
                            readsHalf.contains(cluster);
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
        !sameRows(cluster.rowType, row.rows.front().getType()))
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
    case RowOp::ToHalf:
      // Its F16 rows are not a register: nothing in the program may read
      // them.
      if (llvm::any_of(result.getUsers(), [&](Operation *user) {
            return cluster.members.contains(user);
          }))
        return failure();
      if (readOutside(result))
        emit(HIP_ROW_STORE_F16, addOutput(result), in[0], 0);
      continue;
    case RowOp::LayerNorm: {
      dst = allocate();
      if (dst < 0)
        return failure();
      emit(HIP_ROW_CENTER, dst, in[0], 0);
      emit(HIP_ROW_RMS, 0, dst, epsilon(row.epsilon));
      emit(HIP_ROW_SCALE, dst, dst, 0);
      emit(HIP_ROW_MUL_VECTOR, dst, dst, vector(row.vectors[0]));
      if (row.vectors.size() > 1)
        emit(HIP_ROW_ADD_VECTOR, dst, dst, vector(row.vectors[1]));
      break;
    }
    case RowOp::Gelu:
      dst = allocate();
      if (dst < 0)
        return failure();
      emit(HIP_ROW_GELU, dst, in[0], row.tanh ? 1 : 0);
      break;
    case RowOp::Min:
    case RowOp::Max:
      dst = allocate();
      if (dst < 0)
        return failure();
      emit(row.kind == RowOp::Min ? HIP_ROW_MIN_SCALAR : HIP_ROW_MAX_SCALAR,
           dst, in[0], vector(row.vectors[0]));
      break;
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
      if (!index || (!sameRows(result.getType(), rowType) &&
                     *index >= rowType.getRank() - 1))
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

/// `value` rebuilt on `source` (its rows' values in f16) through the reshapes
/// between `value` and the f16 rows `source` was widened from: the same
/// reshapes with f16 elements.
Value reshapeLike(OpBuilder &builder, Value value, Value source,
                  Value widenedFrom) {
  if (value == widenedFrom)
    return source;
  Operation *definer = value.getDefiningOp();
  if (!definer || definer->getNumOperands() < 1)
    return {};
  Value inner =
      reshapeLike(builder, definer->getOperand(0), source, widenedFrom);
  if (!inner)
    return {};
  auto resultType = cast<RankedTensorType>(value.getType());
  auto halfType =
      RankedTensorType::get(resultType.getShape(), builder.getF16Type());
  builder.setInsertionPointAfter(definer);
  Location loc = definer->getLoc();
  if (auto reshape = dyn_cast<tensor::ReshapeOp>(definer))
    return tensor::ReshapeOp::create(builder, loc, halfType, inner,
                                     reshape.getShape());
  if (auto expand = dyn_cast<tensor::ExpandShapeOp>(definer))
    return tensor::ExpandShapeOp::create(builder, loc, halfType, inner,
                                         expand.getReassociationIndices(),
                                         expand.getMixedOutputShape());
  if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(definer))
    return tensor::CollapseShapeOp::create(builder, loc, halfType, inner,
                                           collapse.getReassociationIndices());
  return {};
}

/// f16 rows widened to f32 and narrowed back to f16 (through reshapes, an
/// attention's f16 output read by an f16 product): the f16 rows themselves.
void foldHalfRoundTrips(func::FuncOp function) {
  Builder types(function.getContext());
  SmallVector<CastOp> narrowings;
  function.walk([&](CastOp op) {
    if (isRowCast(op, types.getF32Type(), types.getF16Type()))
      narrowings.push_back(op);
  });
  for (CastOp narrowing : narrowings) {
    // Back through reshapes to a widening of f16 rows.
    Value value = narrowing.getInput();
    while (Operation *definer = value.getDefiningOp()) {
      if (!isa<tensor::ReshapeOp, tensor::ExpandShapeOp,
               tensor::CollapseShapeOp>(definer))
        break;
      value = definer->getOperand(0);
    }
    Operation *widening = value.getDefiningOp();
    if (!isRowCast(widening, types.getF16Type(), types.getF32Type()))
      continue;
    OpBuilder builder(narrowing);
    Value folded = reshapeLike(builder, narrowing.getInput(),
                               cast<CastOp>(widening).getInput(), value);
    if (!folded ||
        folded.getType() != narrowing.getResultTensors()[0].getType())
      continue;
    narrowing.getResultTensors()[0].replaceAllUsesWith(folded);
    narrowing->erase();
  }
}

/// The repeats of a row op of the same rows - a clamp's minimum and maximum
/// by the same bounds, a sum or a product, a conversion to f16 - as the
/// first: a vision encoder clamps its norm's rows alike for each of its
/// query, key and value products, which would be as many programs' worth of
/// rows to write. Constants of one value are one first.
void dedupeRowOps(func::FuncOp function) {
  Block &body = function.getBody().front();
  DenseMap<std::pair<Attribute, Type>, Value> constants;
  std::map<SmallVector<const void *>, Operation *> seen;
  for (Operation &op : llvm::make_early_inc_range(body)) {
    if (auto constant = dyn_cast<ConstantOp>(op)) {
      Attribute value = constant.getValueAttr();
      if (!value)
        continue;
      auto [first, inserted] = constants.try_emplace(
          std::make_pair(value, constant.getResult().getType()),
          constant.getResult());
      if (!inserted) {
        constant.getResult().replaceAllUsesWith(first->second);
        constant->erase();
      }
      continue;
    }
    if (!isa<MinOp, MaxOp, AddOp, MulOp, CastOp>(op) || op.getNumResults() != 1)
      continue;
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    if (!dps)
      continue;
    // The op, its attributes and what it reads (not where it writes).
    SmallVector<const void *> key{op.getName().getAsOpaquePointer(),
                                  op.getAttrDictionary().getAsOpaquePointer()};
    for (OpOperand &operand : op.getOpOperands())
      if (!dps.isDpsInit(&operand))
        key.push_back(operand.get().getAsOpaquePointer());
    auto [first, inserted] = seen.try_emplace(key, &op);
    if (inserted)
      continue;
    op.getResult(0).replaceAllUsesWith(first->second->getResult(0));
    op.erase();
  }
}

/// The widening casts and reshapes nothing reads any more.
void eraseDeadCasts(func::FuncOp function) {
  bool erased = true;
  while (erased) {
    erased = false;
    SmallVector<Operation *> dead;
    function.walk([&](Operation *op) {
      if (isa<CastOp, tensor::ReshapeOp, tensor::ExpandShapeOp,
              tensor::CollapseShapeOp, tensor::EmptyOp>(op) &&
          op->use_empty())
        dead.push_back(op);
    });
    for (Operation *op : dead) {
      op->erase();
      erased = true;
    }
  }
}

void fuseHipRowPrograms(ModuleOp module) {
  module.walk([](func::FuncOp function) {
    if (function.isExternal())
      return;
    foldHalfRoundTrips(function);
    dedupeRowOps(function);
    RowProgramBuilder(function).run();
    eraseDeadCasts(function);
  });
}

} // namespace hip
} // namespace mlir
