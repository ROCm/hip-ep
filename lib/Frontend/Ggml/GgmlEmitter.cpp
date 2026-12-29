/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Frontend/Ggml/GgmlEmitter.h"

#include "hip/Dialect/Ggml/IR/GgmlDialect.h"
#include "hip/Dialect/Ggml/IR/GgmlLayout.h"
#include "hip/Dialect/Ggml/IR/GgmlOps.h"
#include "hip/Dialect/Ggml/IR/GgmlShapeExpr.h"
#include "hip/Frontend/Ggml/Error.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/Sequence.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

namespace capture = hip::ggml::capture;
using hip::ggml::fail;

// The entry point every pass and the runtime contract look for. The capture's
// own name describes the observation, which is a different thing.
constexpr const char *kEntryPoint = "main_graph";

/// The names the runtime binds.
///
/// GGML value identities change whenever llama.cpp renumbers; these do not.
struct RuntimeAbi {
  /// By input value id, output value id, and state storage id respectively.
  std::unordered_map<int64_t, std::string> inputNames;
  std::unordered_map<int64_t, std::string> outputNames;
  std::unordered_map<int64_t, std::string> stateNames;
};

RuntimeAbi describeRuntimeAbi(const capture::CapturedGraph &graph) {
  std::unordered_map<int64_t, const capture::Value *> values;
  for (const capture::Value &value : graph.values)
    values.emplace(value.id, &value);

  RuntimeAbi abi;
  int64_t runtimeIndex = 0;
  int64_t stateIndex = 0;
  for (const capture::Input &entry : graph.inputs) {
    // A state is the one input the runtime binds once and carries forward.
    if (entry.role == "state") {
      const int64_t storageId = values.at(entry.id)->storageId;
      const std::string name = "state." + std::to_string(stateIndex++);
      abi.inputNames.emplace(entry.id, name);
      if (!abi.stateNames.emplace(storageId, name).second) {
        fail("storage ", storageId, " has more than one state ABI input");
      }
      continue;
    }
    if (entry.role != "input" && entry.role != "constant") {
      fail("input ", entry.id, " has unsupported role '" + entry.role + "'");
    }
    abi.inputNames.emplace(entry.id,
                           "runtime." + std::to_string(runtimeIndex++));
  }

  for (const capture::StateBinding &binding : graph.stateBindings) {
    if (abi.stateNames.count(binding.storageId) == 0) {
      fail("state binding for storage ", binding.storageId,
           " has no ABI input");
    }
  }

  int64_t modelIndex = 0;
  for (const capture::Output &entry : graph.outputs) {
    if (entry.kind == "state") {
      const int64_t storageId = values.at(entry.id)->storageId;
      auto name = abi.stateNames.find(storageId);
      if (name == abi.stateNames.end()) {
        fail("state output for storage ", storageId, " has no ABI input");
      }
      abi.outputNames.emplace(entry.id, name->second);
      continue;
    }
    if (entry.kind != "model") {
      fail("output ", entry.id,
           " has unsupported ABI kind '" + entry.kind + "'");
    }
    abi.outputNames.emplace(entry.id, "output." + std::to_string(modelIndex++));
  }
  return abi;
}

/// What a value's elements mean, which is the type the dialect gives it.
mlir::Type elementType(mlir::MLIRContext &context, const std::string &type) {
  if (type == "f16") {
    return mlir::Float16Type::get(&context);
  }
  if (type == "bf16") {
    return mlir::BFloat16Type::get(&context);
  }
  if (type == "f32") {
    return mlir::Float32Type::get(&context);
  }
  if (type == "f64") {
    return mlir::Float64Type::get(&context);
  }
  if (type == "i8") {
    return mlir::IntegerType::get(&context, 8);
  }
  if (type == "i16") {
    return mlir::IntegerType::get(&context, 16);
  }
  if (type == "i32") {
    return mlir::IntegerType::get(&context, 32);
  }
  if (type == "i64") {
    return mlir::IntegerType::get(&context, 64);
  }
  // Everything else is packed, and GGML decodes every packed encoding to f32
  // and to nothing else. What the bytes actually are is said in the layout,
  // because an element type can only say what a value means.
  if (!mlir::ggml::getBlockLayout(type))
    fail("unsupported GGML type: " + type);
  return mlir::Float32Type::get(&context);
}

/// The layout a captured value has: its extents and byte strides in GGML order
/// and where it begins in the buffer it occupies.
///
/// This is the type's encoding rather than an attribute beside the operation,
/// so no pass can drop it and two values with equal types hold their elements
/// the same way.
/// The encoding the bytes are in, when the element type does not already say
/// it.
mlir::StringAttr storageAttribute(mlir::OpBuilder &builder,
                                  const capture::Value &value) {
  std::optional<mlir::ggml::BlockLayout> block =
      mlir::ggml::getBlockLayout(value.ggmlType);
  if (!block || block->blockElements == 1)
    return {};
  return builder.getStringAttr(value.ggmlType);
}

mlir::ggml::LayoutAttr layoutAttribute(mlir::OpBuilder &builder,
                                       const capture::Value &value) {
  const auto extents = [&](const capture::Extents &source) {
    std::vector<mlir::Attribute> list;
    for (int64_t extent : source)
      list.push_back(builder.getI64IntegerAttr(extent));
    return list;
  };
  return mlir::ggml::LayoutAttr::get(
      builder.getContext(), extents(value.ne), extents(value.nb),
      builder.getI64IntegerAttr(value.storageOffset),
      storageAttribute(builder, value));
}

mlir::RankedTensorType tensorType(mlir::OpBuilder &builder,
                                  const capture::Value &value) {
  // GGML ne[] lists the contiguous dimension first. MLIR prints the outermost
  // dimension first, so preserve all four GGML dimensions in reverse.
  std::vector<int64_t> shape(value.ne.rbegin(), value.ne.rend());
  mlir::Type element = elementType(*builder.getContext(), value.ggmlType);
  return mlir::RankedTensorType::get(shape, element,
                                     layoutAttribute(builder, value));
}

/// The dialect operation a GGML one becomes.
///
/// Each operation declares which GGML operation it is, so the correspondence
/// is read off those declarations rather than guessed at from the spelling and
/// corrected where the guess is wrong. An operation the dialect has no
/// definition for is refused here, which is where a graph the compiler cannot
/// describe stops.
std::string dialectOperationName(mlir::MLIRContext &context,
                                 const std::string &operation) {
  const auto declared = [&]() -> std::string {
#include "hip/Dialect/Ggml/IR/GgmlOperationNames.inc"
    fail("GGML operation ", operation, " has no dialect definition");
  };
  const std::string name = declared();
  if (!context.isOperationRegistered(name))
    fail("dialect operation ", name, " is declared but not registered");
  return name;
}

/// Which operand's bytes a node's result is handed back, or nullopt when it
/// produces storage of its own.
///
/// This is the relation the dialect states on the operations themselves --
/// `ViewLikeOpInterface` for the reinterpretations,
/// `DestinationStyleOpInterface` for the write -- so that following operands
/// reaches the value that owns the bytes. It is spelled once more here to check
/// the capture against it.
std::optional<size_t> aliasedOperandSlot(const capture::Node &node) {
  if (node.operation == "TRANSPOSE")
    return 0;
  // Only the in-place fill writes its operand's bytes.
  if (const auto *fill = std::get_if<capture::FillParameters>(&node.parameters))
    return fill->inPlace ? std::optional<size_t>(0) : std::nullopt;
#include "hip/Dialect/Ggml/IR/GgmlAliasing.inc"
  return std::nullopt;
}

/// The buffer a node writes, or nullopt when it produces one of its own.
///
/// A node that writes hands back the buffer of the operand at the slot it
/// writes through, so it has to have been given an operand there, and that
/// operand's buffer has to be the one the result names -- otherwise the result
/// would not be the buffer's new contents. What the write covers and whether
/// the buffer outlives the step are the result value and the buffer's role,
/// and are read from those.
std::optional<int64_t> writtenStorage(
    const capture::Node &node,
    const std::unordered_map<int64_t, int64_t> &operandsBySlot,
    const std::unordered_map<int64_t, const capture::Value *> &valueDescriptors,
    const capture::Value &outputValue) {
  if (!node.writeSlot)
    return std::nullopt;
  const auto refuse = [&](const auto &...text) {
    hip::ggml::fail("node ", node.id, " ", text...);
  };
  const auto operand = operandsBySlot.find(*node.writeSlot);
  if (operand == operandsBySlot.end())
    refuse("writes through GGML slot ", *node.writeSlot,
           ", which it was given no operand at");
  const auto written = valueDescriptors.find(operand->second);
  if (written == valueDescriptors.end())
    refuse("writes through undescribed value ", operand->second);
  if (written->second->storageId != outputValue.storageId)
    refuse("writes a buffer its result does not name");
  return outputValue.storageId;
}

/// The attributes one operation's configuration becomes.
///
/// GGML records an enum both by name and by ordinal; the dialect has the enum,
/// so the name is symbolized here and there is no second spelling to disagree
/// with it. The body is generated from the same declaration the capture
/// decodes by, so a value cannot be captured and miss the module.
void addDeclaredParameters(mlir::OperationState &state,
                           mlir::OpBuilder &builder,
                           const capture::NodeParameters &parameters) {
  const auto attribute = [&](const char *name, auto value) {
    using Value = decltype(value);
    if constexpr (std::is_same_v<Value, float>)
      state.addAttribute(name, builder.getF32FloatAttr(value));
    else if constexpr (std::is_same_v<Value, bool>)
      state.addAttribute(name, builder.getBoolAttr(value));
    else if constexpr (std::is_same_v<Value, int64_t>)
      state.addAttribute(name, builder.getI64IntegerAttr(value));
    else
      state.addAttribute(name, builder.getI64ArrayAttr(llvm::ArrayRef<int64_t>(
                                   value.data(), value.size())));
  };
  const auto symbolized = [&](llvm::StringRef name, llvm::StringRef spelling) {
    mlir::Attribute symbol;
    if (name == "precision") {
      if (auto value = mlir::ggml::symbolizeComputePrecision(spelling))
        symbol =
            mlir::ggml::ComputePrecisionAttr::get(builder.getContext(), *value);
    } else if (name == "source_precision") {
      if (auto value = mlir::ggml::symbolizeSourcePrecision(spelling))
        symbol =
            mlir::ggml::SourcePrecisionAttr::get(builder.getContext(), *value);
    } else if (name == "glu_kind") {
      if (auto value = mlir::ggml::symbolizeGluKind(spelling))
        symbol = mlir::ggml::GluKindAttr::get(builder.getContext(), *value);
    } else if (name == "mode") {
      if (auto value = mlir::ggml::symbolizeRopeMode(spelling))
        symbol = mlir::ggml::RopeModeAttr::get(builder.getContext(), *value);
    } else if (name == "unary_kind") {
      if (auto value = mlir::ggml::symbolizeUnaryKind(spelling))
        symbol = mlir::ggml::UnaryKindAttr::get(builder.getContext(), *value);
    } else if (name == "order") {
      if (auto value = mlir::ggml::symbolizeSortOrder(spelling))
        symbol = mlir::ggml::SortOrderAttr::get(builder.getContext(), *value);
    } else if (name == "pool_kind") {
      if (auto value = mlir::ggml::symbolizePoolKind(spelling))
        symbol = mlir::ggml::PoolKindAttr::get(builder.getContext(), *value);
    }
    if (!symbol)
      fail("unknown ", name, " '", spelling, "'");
    state.addAttribute(name, symbol);
  };

  // This module carries a view's offset and strides only in the result
  // #ggml.layout. Repeating them in the operation's optional `byte_offset` and
  // `byte_strides` would leave stale concrete values behind once shape
  // symbolization rewrites the layout.
  if (std::holds_alternative<capture::ViewParameters>(parameters))
    return;
#include "hip/Dialect/Ggml/IR/GgmlAttributes.inc"
}

/// The attributes that come from which operands an operation was given, rather
/// than from what it was configured with.
///
/// GGML fills a fixed-width operand array and leaves a slot empty; a dialect
/// operation has a variadic operand list and has to say how many operands each
/// argument took. Which arguments are optional is in the operation's own
/// declaration, so the body below is generated from it.
void addOperandParameters(mlir::OperationState &state, mlir::OpBuilder &builder,
                          const capture::Node &node,
                          const std::unordered_map<int64_t, int64_t> &slots,
                          const capture::Value &outputValue) {
  const auto present = [&](int64_t slot) {
    return slots.count(slot) != 0 ? 1 : 0;
  };
  const auto segments = [&](llvm::ArrayRef<int32_t> sizes) {
    state.addAttribute("operandSegmentSizes",
                       builder.getDenseI32ArrayAttr(sizes));
  };
  const auto flag = [&](llvm::StringRef name, bool value) {
    state.addAttribute(name, builder.getBoolAttr(value));
  };
  const std::string &operation = node.operation;
  [&] {
#include "hip/Dialect/Ggml/IR/GgmlOperandArguments.inc"
  }();

  if (const auto *view =
          std::get_if<capture::ViewParameters>(&node.parameters)) {
    // The offset a view starts at is the result's layout -- the capture wrote
    // it here and there, and they agreed.
    if (outputValue.storageOffset != view->byteOffset) {
      fail("view starts at byte ", view->byteOffset,
           " but its result begins at ", outputValue.storageOffset);
    }
  } else if (std::holds_alternative<capture::UnsupportedParameters>(
                 node.parameters)) {
    fail("operation ", node.operation, " has no typed semantics");
  }
}

void addValueProvenance(mlir::OperationState &state, mlir::OpBuilder &builder,
                        const capture::Value &value) {
  state.addAttribute("ggml.value_id", builder.getI64IntegerAttr(value.id));
  // The extents, the strides, and the offset are the result type's encoding,
  // and how far the buffer reaches follows from the root's.
  state.addAttribute("ggml.source_name", builder.getStringAttr(value.name));
}

/// The operand slot of a product's weight scale (ggml_mul_mat_ext,
/// ggml_mul_mat_id_ext); its input scale takes the next one.
std::optional<int64_t> weightScaleSlot(const std::string &operation) {
  if (operation == "MUL_MAT")
    return 2;
  if (operation == "MUL_MAT_ID")
    return 3;
  return std::nullopt;
}

/// Whether a write's result is a dense span of a dense storage of rows, its
/// elements one after another: whole rows (a recurrent state's cell, a
/// step's last states) or part of one (a speculative step's pending inputs).
bool writesDenseSpan(const capture::Value &result,
                     const capture::Value &storage) {
  const int64_t row = storage.nb[1];
  if (storage.ne[2] != 1 || storage.ne[3] != 1 || row <= 0 ||
      storage.nb[0] * storage.ne[0] != row ||
      result.storageOffset % storage.nb[0] != 0)
    return false;
  // Dense: its elements one after another.
  int64_t next = result.nb[0];
  for (int d : llvm::seq<int>(4)) {
    if (result.ne[d] == 1)
      continue;
    if (result.nb[d] != next)
      return false;
    next *= result.ne[d];
  }
  return result.nb[0] == storage.nb[0];
}

/// How a view of a whole dense storage of rows (GGML dimension 1 its rows,
/// as the storage's) arranges each row: for each of the view's dimensions, its
/// place in the order that walks a row densely, innermost first, with the
/// rows last - or nothing when the view's other dimensions do not tile each
/// row exactly.
std::optional<std::array<int, 4>>
rowArrangement(const capture::Value &view, const capture::Value &storage) {
  if (view.storageOffset != 0 || view.nb[1] != storage.nb[1] ||
      view.ne[1] != storage.ne[1] || storage.ne[2] != 1 || storage.ne[3] != 1)
    return std::nullopt;
  // The row's dimensions by stride; those of one element keep their place.
  std::array<int, 3> inner{0, 2, 3};
  std::sort(inner.begin(), inner.end(), [&](int a, int b) {
    if (view.ne[a] == 1 || view.ne[b] == 1)
      return view.ne[a] != 1 && view.ne[b] == 1;
    return view.nb[a] < view.nb[b];
  });
  // Innermost an element apart, each next as far as the one inside it
  // reaches, the last reaching the row's end.
  int64_t expected = storage.nb[0];
  for (int d : inner) {
    if (view.ne[d] == 1)
      continue;
    if (view.nb[d] != expected)
      return std::nullopt;
    expected *= view.ne[d];
  }
  if (expected != storage.nb[1])
    return std::nullopt;
  std::array<int, 4> order{};
  order[0] = inner[0];
  order[1] = inner[1];
  order[2] = inner[2];
  order[3] = 1;
  // order[k] is the view dimension that goes k-th.
  return order;
}

using ValueDescriptors = std::unordered_map<int64_t, const capture::Value *>;

/// The value `node` reads in operand slot `slot`, or -1.
int64_t operandAt(const capture::Node &node, int64_t slot) {
  for (const capture::Operand &operand : node.operands)
    if (operand.slot == slot)
      return operand.value;
  return -1;
}

/// Whether a value's elements are its bytes back to back.
bool isDense(const capture::Value &value) {
  int64_t next = value.nb[0] * value.ne[0];
  for (int d : llvm::seq(1, 4)) {
    if (value.ne[d] != 1 && value.nb[d] != next)
      return false;
    next *= value.ne[d];
  }
  return true;
}

/// Writes of rows of part of a state that together write its rows whole:
/// llama.cpp's DFlash target writes each of several layers' input rows into
/// that layer's columns of one buffer, a SET_ROWS per layer through a view of
/// its columns. The code carries a state as a whole, so they become one write
/// of the rows - the layers' rows joined (CONCAT) in column order - where the
/// last of them is, as a capture of the joined rows would have them.
struct RowWrites {
  int64_t storage = 0;
  int64_t indices = 0;
  // The parts' rows, in the order of their columns.
  std::vector<int64_t> rows;
};

/// Every merged group, by its last write, and the storage of every write
/// that belongs to one.
struct MergedRowWrites {
  std::unordered_map<int64_t, RowWrites> byLastWrite;
  std::unordered_map<int64_t, int64_t> storageOfWrite;
};

/// `writes`, the partial SET_ROWS of storage `storageId` in execution order,
/// as one write - or nothing unless:
/// - the storage is dense, and each part is a view of its rows' columns, of
///   the same indices and the same rows, the parts tiling every row from its
///   first byte;
/// - nothing reads the parts or the storage but the views they write
///   through, and only the last part leaves the step.
std::optional<RowWrites>
mergeRowWrites(const capture::CapturedGraph &graph,
               const ValueDescriptors &descriptors, int64_t storageId,
               llvm::ArrayRef<const capture::Node *> writes,
               const std::unordered_set<int64_t> &exported) {
  const capture::Value &storage = *descriptors.at(storageId);
  if (!isDense(storage))
    return std::nullopt;

  const int64_t indices = operandAt(*writes.front(), 1);
  const int64_t firstRowsId = operandAt(*writes.front(), 0);
  std::vector<std::pair<int64_t, int64_t>> byOffset; // offset, rows
  std::unordered_set<int64_t> parts, views;
  for (const capture::Node *write : writes) {
    const capture::Value &part = *descriptors.at(write->id);
    const int64_t rowsId = operandAt(*write, 0);
    if (rowsId < 0 || firstRowsId < 0 || operandAt(*write, 1) != indices ||
        part.nb[0] != storage.nb[0])
      return std::nullopt;
    for (int d : llvm::seq(1, 4))
      if (part.ne[d] != storage.ne[d] || part.nb[d] != storage.nb[d])
        return std::nullopt;
    const capture::Value &rows = *descriptors.at(rowsId);
    const capture::Value &first = *descriptors.at(firstRowsId);
    if (!isDense(rows) || rows.ggmlType != first.ggmlType ||
        rows.ne[0] != part.ne[0] || rows.ne[1] != first.ne[1] ||
        rows.ne[2] != first.ne[2] || rows.ne[3] != first.ne[3])
      return std::nullopt;
    byOffset.emplace_back(part.storageOffset, rowsId);
    parts.insert(write->id);
    views.insert(operandAt(*write, 2));
  }

  // The parts side by side from each row's first byte to its last.
  std::sort(byOffset.begin(), byOffset.end());
  int64_t covered = 0;
  for (const auto &[offset, rowsId] : byOffset) {
    if (offset != covered)
      return std::nullopt;
    covered += descriptors.at(rowsId)->ne[0] * storage.nb[0];
  }
  if (covered != storage.nb[1])
    return std::nullopt;

  for (const capture::Node &node : graph.nodes) {
    if (parts.count(node.id) != 0)
      continue;
    for (const capture::Operand &operand : node.operands) {
      const bool readsPart = parts.count(operand.value) != 0;
      const bool readsStorage =
          descriptors.at(operand.value)->storageId == storageId &&
          !(views.count(node.id) != 0 && node.operation == "VIEW");
      if (readsPart || readsStorage)
        return std::nullopt;
    }
  }
  for (const capture::Node *write : llvm::drop_end(writes))
    if (exported.count(write->id) != 0)
      return std::nullopt;

  RowWrites merged;
  merged.storage = storageId;
  merged.indices = indices;
  for (const auto &entry : byOffset)
    merged.rows.push_back(entry.second);
  return merged;
}

/// The groups of partial row writes of one state that can be one write.
/// `isPartialStateWrite` says which SET_ROWS write part of a mutable state.
MergedRowWrites findMergedRowWrites(
    const capture::CapturedGraph &graph, const ValueDescriptors &descriptors,
    llvm::function_ref<bool(const capture::Value &)> isPartialStateWrite) {
  std::map<int64_t, std::vector<const capture::Node *>> partial;
  for (const capture::Node &node : graph.nodes) {
    if (node.operation != "SET_ROWS" || !node.writeSlot)
      continue;
    const capture::Value &result = *descriptors.at(node.id);
    if (isPartialStateWrite(result))
      partial[result.storageId].push_back(&node);
  }
  std::unordered_set<int64_t> exported;
  for (const capture::Output &output : graph.outputs)
    exported.insert(output.id);

  MergedRowWrites merged;
  for (const auto &[storageId, writes] : partial) {
    std::optional<RowWrites> group =
        mergeRowWrites(graph, descriptors, storageId, writes, exported);
    if (!group)
      continue;
    for (const capture::Node *write : writes)
      merged.storageOfWrite.emplace(write->id, storageId);
    merged.byLastWrite.emplace(writes.back()->id, std::move(*group));
  }
  return merged;
}

/// The rows of `group` joined along their width (GGML dimension 0) by a
/// chain of ggml.concat, then written into the state `currentStateId` holds
/// by one ggml.set_rows, named after `node`, the last write. Returns the id
/// of the state that write leaves. The values made here are numbered from
/// `nextMadeId` down, below every captured value, and are added to `values`
/// and `storageRoots`.
int64_t emitMergedRowWrite(
    mlir::OpBuilder &builder, const capture::Node &node, const RowWrites &group,
    const ValueDescriptors &descriptors,
    llvm::function_ref<mlir::Type(const capture::Value &)> typeOf,
    std::unordered_map<int64_t, mlir::Value> &values,
    std::unordered_map<int64_t, int64_t> &storageRoots, int64_t currentStateId,
    int64_t &nextMadeId) {
  mlir::MLIRContext &context = *builder.getContext();
  const auto made = [&](const capture::Value &like, llvm::StringRef suffix) {
    capture::Value value = like;
    value.id = nextMadeId--;
    // Named after no captured tensor: shapes are recorded by tensor name.
    value.name = suffix.str() + "." + node.name;
    value.storageId = value.id;
    value.storageOffset = 0;
    return value;
  };
  const auto denseStrides = [](capture::Value &value) {
    for (int d : llvm::seq(1, 4))
      value.nb[d] = value.nb[d - 1] * value.ne[d - 1];
    value.byteCount = value.nb[3] * value.ne[3];
  };

  capture::Value joined = *descriptors.at(group.rows.front());
  mlir::Value joinedValue = values.at(group.rows.front());
  for (int64_t rowsId : llvm::drop_begin(group.rows)) {
    joined = made(joined, "joined_rows");
    joined.ne[0] += descriptors.at(rowsId)->ne[0];
    denseStrides(joined);
    mlir::OperationState concat(
        mlir::NameLoc::get(builder.getStringAttr(joined.name)),
        mlir::OperationName("ggml.concat", &context));
    concat.addOperands({joinedValue, values.at(rowsId)});
    concat.addTypes(typeOf(joined));
    concat.addAttribute("dimension", builder.getI64IntegerAttr(0));
    concat.addAttribute("ggml.source_name", builder.getStringAttr(joined.name));
    joinedValue = builder.create(concat)->getResult(0);
    values.emplace(joined.id, joinedValue);
    storageRoots.emplace(joined.id, joined.id);
  }

  const capture::Value &storage = *descriptors.at(group.storage);
  mlir::OperationState write(
      mlir::NameLoc::get(builder.getStringAttr(node.name)),
      mlir::OperationName("ggml.set_rows", &context));
  write.addOperands(
      {joinedValue, values.at(group.indices), values.at(currentStateId)});
  write.addTypes(typeOf(storage));
  // The whole state, as its storage is named.
  write.addAttribute("ggml.source_name", builder.getStringAttr(storage.name));
  const int64_t state = nextMadeId--;
  values.emplace(state, builder.create(write)->getResult(0));
  storageRoots.emplace(state, group.storage);
  return state;
}

mlir::ModuleOp emitModule(mlir::MLIRContext &context,
                          const capture::CapturedGraph &graph,
                          const hip::ggml::emit::Options &options) {
  const RuntimeAbi abi = describeRuntimeAbi(graph);

  std::unordered_map<int64_t, const capture::Value *> valueDescriptors;
  for (const capture::Value &value : graph.values)
    valueDescriptors.emplace(value.id, &value);
  mlir::OpBuilder typeBuilder(&context);
  const auto emittedTensorType = [&](const capture::Value &value) {
    return tensorType(typeBuilder, value);
  };

  const mlir::Location unknown = mlir::UnknownLoc::get(&context);
  mlir::ModuleOp module = mlir::ModuleOp::create(unknown);
  mlir::OpBuilder moduleBuilder(&context);
  moduleBuilder.setInsertionPointToEnd(module.getBody());

  std::vector<mlir::Type> argumentTypes;
  std::vector<mlir::Type> resultTypes;
  for (const capture::Input &input : graph.inputs)
    argumentTypes.push_back(emittedTensorType(*valueDescriptors.at(input.id)));
  // A state the step ends holding is all of its storage, also where its last
  // write wrote part of it (rows written by parts, merged below).
  const auto resultValue = [&](const capture::Output &output) {
    const capture::Value &value = *valueDescriptors.at(output.id);
    return output.kind == "state" ? *valueDescriptors.at(value.storageId)
                                  : value;
  };
  for (const capture::Output &output : graph.outputs)
    resultTypes.push_back(emittedTensorType(resultValue(output)));

  auto functionType = moduleBuilder.getFunctionType(argumentTypes, resultTypes);
  auto function =
      mlir::func::FuncOp::create(unknown, kEntryPoint, functionType);
  module.getBody()->push_back(function);
  mlir::Block *entry = function.addEntryBlock();
  mlir::OpBuilder builder(entry, entry->begin());

  std::unordered_map<int64_t, mlir::Value> values;
  for (size_t index = 0; index < graph.inputs.size(); ++index) {
    const capture::Input &input = graph.inputs[index];
    values.emplace(input.id, entry->getArgument(index));
    function.setArgAttr(index, "ggml.io_name",
                        builder.getStringAttr(abi.inputNames.at(input.id)));
    function.setArgAttr(index, "ggml.source_name",
                        builder.getStringAttr(input.name));
    function.setArgAttr(index, "ggml.value_id",
                        builder.getI64IntegerAttr(input.id));
    // What the runtime does with the buffer follows from the role: a state is
    // bound once and carried forward, everything else is handed over per step.
    function.setArgAttr(
        index, "ggml.io_kind",
        builder.getStringAttr(input.role == "state" ? "state" : "runtime"));
    function.setArgAttr(index, "ggml.source_kind",
                        builder.getStringAttr(input.role));
    if (input.weight)
      function.setArgAttr(index, "ggml.model_weight", builder.getUnitAttr());
  }
  for (size_t index = 0; index < graph.outputs.size(); ++index) {
    const capture::Output &output = graph.outputs[index];
    function.setResultAttr(
        index, "ggml.io_name",
        builder.getStringAttr(abi.outputNames.at(output.id)));
    function.setResultAttr(index, "ggml.source_name",
                           builder.getStringAttr(output.name));
    function.setResultAttr(index, "ggml.io_kind",
                           builder.getStringAttr(output.kind));
    function.setResultAttr(index, "ggml.value_id",
                           builder.getI64IntegerAttr(output.id));
  }

  std::unordered_map<int64_t, int64_t> inputIndices;
  std::unordered_map<int64_t, int64_t> outputIndices;
  for (size_t index = 0; index < graph.inputs.size(); ++index)
    inputIndices.emplace(graph.inputs[index].id, static_cast<int64_t>(index));
  for (size_t index = 0; index < graph.outputs.size(); ++index)
    outputIndices.emplace(graph.outputs[index].id, static_cast<int64_t>(index));
  std::vector<mlir::Attribute> statePairs;
  for (const capture::StateBinding &binding : graph.stateBindings) {
    // The buffer the runtime binds is the state's own value, and the state the
    // step ends with is the last node that wrote it.
    if (binding.writes.empty()) {
      fail("state ", binding.storageId,
           " is bound but nothing in the graph writes it");
    }
    statePairs.push_back(builder.getDictionaryAttr({
        builder.getNamedAttr("name", builder.getStringAttr(
                                         abi.stateNames.at(binding.storageId))),
        builder.getNamedAttr(
            "input_index",
            builder.getI64IntegerAttr(inputIndices.at(binding.storageId))),
        builder.getNamedAttr(
            "output_index",
            builder.getI64IntegerAttr(outputIndices.at(binding.writes.back()))),
    }));
  }
  function->setAttr("ggml.state_pairs", builder.getArrayAttr(statePairs));

  // The buffer a value occupies is the one its aliased operand occupies: a view
  // hands back its source's bytes and a write hands back its destination's.
  // Those edges are the module's operands, so the recorded storage name is
  // checked against them and then left out.
  // GGML writes its KV cache in place; SSA has no such thing. Each write is
  // given a result below, and every later read of that storage is pointed at
  // it -- so the operands the module carries are the recorded ones except
  // where a write came first.
  // The nodes are in execution order, so where a node sits is when it runs.
  std::unordered_map<int64_t, const capture::Node *> nodesById;
  std::unordered_map<int64_t, int64_t> nodeOrder;
  for (auto [index, node] : llvm::enumerate(graph.nodes)) {
    nodesById.emplace(node.id, &node);
    nodeOrder.emplace(node.id, static_cast<int64_t>(index));
  }

  // Which buffers a node ever writes: the ones a write hands back, which are
  // the ones those nodes' results name.
  std::set<int64_t> mutableStorage;
  for (const capture::Node &node : graph.nodes) {
    if (node.writeSlot)
      mutableStorage.insert(valueDescriptors.at(node.id)->storageId);
  }

  // What each mutable storage currently holds, and when it last changed. A
  // storage starts out holding itself: the value the runtime bound.
  std::unordered_map<int64_t, int64_t> currentState;
  std::unordered_map<int64_t, int64_t> lastWrite;
  for (int64_t storageId : mutableStorage) {
    currentState[storageId] = storageId;
    lastWrite[storageId] = -1;
  }

  const auto isFullStorageView = [&](int64_t valueId, int64_t storageId) {
    const capture::Value &value = *valueDescriptors.at(valueId);
    const capture::Value &root = *valueDescriptors.at(storageId);
    return value.storageOffset == 0 && value.ne == root.ne &&
           value.nb == root.nb;
  };
  // A write that covers no elements leaves the buffer as it was.
  const auto writesNothing = [](const capture::Value &result) {
    if (result.byteCount == 0)
      return true;
    for (int64_t extent : result.ne) {
      if (extent == 0)
        return true;
    }
    return false;
  };
  // A write covers the whole buffer when it starts at its beginning and has
  // the buffer's own extents.
  // Whether a write replaces every byte of the buffer it writes through.
  //
  // Bytes and not extents: llama.cpp's V cache, when it is stored transposed,
  // is written through `ggml_reshape_2d(v, 1, ggml_nelements(v))` -- one row
  // per element, because the indices address single elements. That is the same
  // bytes as the cache and every one of them, and comparing `ne` would call it
  // a partial update because the extents are not the cache's.
  const auto coversWholeStorage = [&](const capture::Value &result) {
    const capture::Value &root = *valueDescriptors.at(result.storageId);
    return result.storageOffset == 0 && result.byteCount == root.byteCount;
  };

  // Partial row writes of one state that become one write (RowWrites).
  const MergedRowWrites rowWrites = findMergedRowWrites(
      graph, valueDescriptors, [&](const capture::Value &result) {
        return mutableStorage.count(result.storageId) != 0 &&
               !writesNothing(result) && !coversWholeStorage(result);
      });

  // Rows written into some of a state's columns, the rest of each row kept
  // (an indexer's pooled keys beside the raw ones in one cache row): the
  // state is carried whole, so the write becomes one of whole rows - each
  // row's kept columns read back (GET_ROWS of the state's column ranges),
  // joined with the new ones in column order (CONCAT).
  struct ColumnWrite {
    int64_t storage = 0;
    int64_t updates = 0;
    int64_t indices = 0;
    // The written columns: the first and how many.
    int64_t first = 0;
    int64_t width = 0;
  };
  std::unordered_map<int64_t, ColumnWrite> columnWrites;
  for (const capture::Node &node : graph.nodes) {
    if (node.operation != "SET_ROWS" || !node.writeSlot ||
        rowWrites.storageOfWrite.count(node.id) != 0)
      continue;
    const capture::Value &part = *valueDescriptors.at(node.id);
    if (!mutableStorage.count(part.storageId) || writesNothing(part) ||
        coversWholeStorage(part))
      continue;
    const capture::Value &storage = *valueDescriptors.at(part.storageId);
    ColumnWrite write;
    write.storage = part.storageId;
    write.updates = write.indices = -1;
    for (const capture::Operand &operand : node.operands) {
      if (operand.slot == 0)
        write.updates = operand.value;
      if (operand.slot == 1)
        write.indices = operand.value;
    }
    if (write.updates < 0 || write.indices < 0)
      continue;
    const capture::Value &updates = *valueDescriptors.at(write.updates);
    const capture::Value &indices = *valueDescriptors.at(write.indices);
    const int64_t element = storage.nb[0];
    // A dense state of one plane of rows, the part its rows' columns, the
    // updates one dense row an index of one vector.
    bool fits = element > 0 && storage.ne[2] == 1 && storage.ne[3] == 1 &&
                storage.nb[1] == storage.ne[0] * element &&
                part.nb[0] == element && part.nb[1] == storage.nb[1] &&
                part.ne[1] == storage.ne[1] && part.ne[2] == 1 &&
                part.ne[3] == 1 && part.storageOffset % element == 0 &&
                updates.ne[0] == part.ne[0] && updates.ne[2] == 1 &&
                updates.ne[3] == 1 &&
                updates.nb[1] == updates.ne[0] * updates.nb[0] &&
                indices.ne[0] == updates.ne[1] && indices.ne[1] == 1 &&
                indices.ne[2] == 1 && indices.ne[3] == 1;
    write.first = fits ? part.storageOffset / element : 0;
    write.width = part.ne[0];
    fits = fits && write.first + write.width <= storage.ne[0] &&
           write.first < storage.ne[0];
    if (fits)
      columnWrites.emplace(node.id, write);
  }

  // The buffer a value occupies is the one its aliased operand occupies: a
  // view hands back its source's bytes and a write hands back its
  // destination's. Those edges are the module's operands, so the recorded
  // storage name is checked against them and then left out. The check needs
  // every node, so it runs once they have all been walked.
  std::unordered_map<int64_t, int64_t> storageRoots;

  // The values made here rather than captured (the joined rows and the merged
  // write), numbered below every captured value, and the write each stands
  // for.
  int64_t nextMadeId = -1;
  // Views of a state rebuilt from what it holds after a write: by the view,
  // the state they were rebuilt from and the rebuilt view.
  std::unordered_map<int64_t, std::pair<int64_t, int64_t>> rebuiltViews;
  std::unordered_map<int64_t, int64_t> stateOfWrite;
  const auto stateAfter = [&](int64_t writeId) {
    const auto found = stateOfWrite.find(writeId);
    return found == stateOfWrite.end() ? writeId : found->second;
  };

  // Writes of nothing into a state (llama.cpp zeroing no recurrent state,
  // copying no extra states) and the views of nothing only they read: no
  // operation; the state stays what it was.
  std::unordered_set<int64_t> inert;
  {
    for (const capture::Node &node : graph.nodes) {
      const capture::Value &value = *valueDescriptors.at(node.id);
      const bool aWrite =
          (node.operation == "CPY" || node.operation == "FILL") &&
          node.writeSlot;
      if (writesNothing(value) &&
          (node.operation == "VIEW" || node.operation == "RESHAPE" || aWrite))
        inert.insert(node.id);
    }
    // What the split hands on is made - but for a state's last write, which
    // hands on the state (a write of nothing: as it was).
    std::unordered_set<int64_t> exported;
    for (const capture::Output &output : graph.outputs)
      if (output.kind != "state")
        exported.insert(output.id);
    for (bool changed = true; changed;) {
      changed = false;
      for (const capture::Node &node : graph.nodes)
        for (const capture::Operand &operand : node.operands)
          if (inert.count(operand.value) != 0 && inert.count(node.id) == 0)
            changed = inert.erase(operand.value) != 0 || changed;
      for (int64_t id : exported)
        changed = inert.erase(id) != 0 || changed;
    }
  }
  // Rows written through a view of a state arranged otherwise are written
  // into the state itself (below): the view, when nothing else reads it, is
  // no operation either.
  std::unordered_set<int64_t> rearranged;
  for (const capture::Node &node : graph.nodes) {
    if (node.operation != "SET_ROWS" || !node.writeSlot)
      continue;
    const capture::Value &result = *valueDescriptors.at(node.id);
    if (!mutableStorage.count(result.storageId) || !coversWholeStorage(result))
      continue;
    const capture::Value &storage = *valueDescriptors.at(result.storageId);
    int64_t updatesId = -1, indicesId = -1, destinationId = -1;
    for (const capture::Operand &operand : node.operands) {
      if (operand.slot == 0)
        updatesId = operand.value;
      if (operand.slot == 1)
        indicesId = operand.value;
      if (operand.slot == 2)
        destinationId = operand.value;
    }
    if (updatesId < 0 || indicesId < 0 || destinationId < 0 ||
        (result.ne == storage.ne && result.nb == storage.nb))
      continue;
    // The view's other dimensions are a row's only where one index vector
    // serves them all (SET_ROWS broadcasts its indices over dimensions 2
    // and 3).
    const capture::Value &updates = *valueDescriptors.at(updatesId);
    const capture::Value &indices = *valueDescriptors.at(indicesId);
    if (updates.ne[0] != result.ne[0] || updates.ne[2] != result.ne[2] ||
        updates.ne[3] != result.ne[3] || indices.ne[1] != 1 ||
        indices.ne[2] != 1 || indices.ne[3] != 1 ||
        !rowArrangement(result, storage))
      continue;
    rearranged.insert(node.id);
    bool onlyRead = nodesById.count(destinationId) != 0 &&
                    std::none_of(graph.outputs.begin(), graph.outputs.end(),
                                 [&](const capture::Output &output) {
                                   return output.id == destinationId;
                                 });
    for (const capture::Node &reader : graph.nodes)
      for (const capture::Operand &operand : reader.operands)
        if (operand.value == destinationId && reader.id != node.id)
          onlyRead = false;
    if (onlyRead)
      inert.insert(destinationId);
  }

  for (auto [executionIndex, node] : llvm::enumerate(graph.nodes)) {
    const int64_t outputId = node.id;

    if (inert.count(outputId) != 0) {
      const int64_t storageId = valueDescriptors.at(outputId)->storageId;
      storageRoots.emplace(outputId, storageId);
      // A write of nothing leaves its state what it was.
      if (node.writeSlot && mutableStorage.count(storageId))
        stateOfWrite.emplace(outputId, currentState.at(storageId));
      continue;
    }

    if (const auto merged = rowWrites.storageOfWrite.find(outputId);
        merged != rowWrites.storageOfWrite.end()) {
      const int64_t storageId = merged->second;
      storageRoots.emplace(outputId, storageId);
      const auto group = rowWrites.byLastWrite.find(outputId);
      if (group == rowWrites.byLastWrite.end())
        continue; // A part before the last: written with the last.
      const int64_t state = emitMergedRowWrite(
          builder, node, group->second, valueDescriptors, emittedTensorType,
          values, storageRoots, currentState.at(storageId), nextMadeId);
      stateOfWrite.emplace(outputId, state);
      currentState[storageId] = state;
      lastWrite[storageId] = static_cast<int64_t>(executionIndex);
      continue;
    }

    if (const auto columns = columnWrites.find(outputId);
        columns != columnWrites.end()) {
      const ColumnWrite &write = columns->second;
      const capture::Value &storage = *valueDescriptors.at(write.storage);
      const capture::Value &updates = *valueDescriptors.at(write.updates);
      // A value of its own bytes, dense, shaped like `like` otherwise.
      const auto made = [&](const capture::Value &like, llvm::StringRef suffix,
                            llvm::StringRef type, capture::Extents ne) {
        capture::Value value = like;
        value.id = nextMadeId--;
        value.name = suffix.str() + "." + node.name;
        value.ggmlType = type.str();
        value.ne = ne;
        value.nb[0] = type == "f16" ? 2 : type == "i64" ? 8 : 4;
        for (int d : llvm::seq<int>(1, 4))
          value.nb[d] = value.nb[d - 1] * value.ne[d - 1];
        value.byteCount = value.nb[3] * value.ne[3];
        value.storageId = value.id;
        value.storageOffset = 0;
        storageRoots.emplace(value.id, value.id);
        return value;
      };
      const auto emit =
          [&](llvm::StringRef name, mlir::ValueRange operands,
              const capture::Value &value,
              llvm::ArrayRef<mlir::NamedAttribute> attributes) -> mlir::Value {
        mlir::OperationState op(
            mlir::NameLoc::get(builder.getStringAttr(value.name)),
            mlir::OperationName(name, &context));
        op.addOperands(operands);
        op.addTypes(emittedTensorType(value));
        op.addAttributes(attributes);
        op.addAttribute("ggml.source_name", builder.getStringAttr(value.name));
        mlir::Value created = builder.create(op)->getResult(0);
        values.emplace(value.id, created);
        return created;
      };
      const int64_t rows = updates.ne[1];
      // GET_ROWS takes I32 indices, SET_ROWS I64 ones too.
      mlir::Value rowIndices = values.at(write.indices);
      if (const capture::Value &indices = *valueDescriptors.at(write.indices);
          indices.ggmlType != "i32")
        rowIndices = emit("ggml.cpy", {rowIndices},
                          made(indices, "row_indices", "i32", indices.ne),
                          {builder.getNamedAttr("implicit_destination",
                                                builder.getBoolAttr(true))});
      // Columns [first, first + width) of each indexed row of the state, as
      // GET_ROWS hands them back (F32, but for an I32 state).
      const auto keptColumns = [&](int64_t first, int64_t width,
                                   llvm::StringRef suffix) -> mlir::Value {
        capture::Value columnsView = storage;
        columnsView.id = nextMadeId--;
        columnsView.name = (suffix + "_view." + node.name).str();
        columnsView.ne = {width, storage.ne[1], 1, 1};
        columnsView.storageOffset = first * storage.nb[0];
        columnsView.byteCount =
            (storage.ne[1] - 1) * storage.nb[1] + width * storage.nb[0];
        mlir::Value view =
            emit("ggml.view", {values.at(currentState.at(write.storage))},
                 columnsView, {});
        storageRoots.emplace(columnsView.id, write.storage);
        return emit("ggml.get_rows", {view, rowIndices},
                    made(updates, suffix,
                         storage.ggmlType == "i32" ? "i32" : "f32",
                         {width, rows, 1, 1}),
                    {});
      };
      mlir::Value joined = values.at(write.updates);
      int64_t joinedWidth = write.width;
      const auto join = [&](mlir::Value part, int64_t width, bool before) {
        joinedWidth += width;
        joined = emit(
            "ggml.concat",
            before ? mlir::ValueRange{part, joined}
                   : mlir::ValueRange{joined, part},
            made(updates, "joined_columns", updates.ggmlType,
                 {joinedWidth, rows, 1, 1}),
            {builder.getNamedAttr("dimension", builder.getI64IntegerAttr(0))});
      };
      if (write.first > 0)
        join(keptColumns(0, write.first, "kept_before"), write.first,
             /*before=*/true);
      if (const int64_t after = storage.ne[0] - write.first - write.width;
          after > 0)
        join(keptColumns(write.first + write.width, after, "kept_after"), after,
             /*before=*/false);
      capture::Value written = storage;
      written.id = nextMadeId--;
      mlir::OperationState rowsWrite(
          mlir::NameLoc::get(builder.getStringAttr(node.name)),
          mlir::OperationName("ggml.set_rows", &context));
      rowsWrite.addOperands({joined, values.at(write.indices),
                             values.at(currentState.at(write.storage))});
      rowsWrite.addTypes(emittedTensorType(storage));
      rowsWrite.addAttribute("ggml.source_name",
                             builder.getStringAttr(storage.name));
      values.emplace(written.id, builder.create(rowsWrite)->getResult(0));
      storageRoots.emplace(written.id, write.storage);
      storageRoots.emplace(outputId, write.storage);
      stateOfWrite.emplace(outputId, written.id);
      currentState[write.storage] = written.id;
      lastWrite[write.storage] = static_cast<int64_t>(executionIndex);
      continue;
    }

    // Rows written through a view of a whole state that arranges each of its
    // rows otherwise (llama.cpp's convolution states of several snapshots:
    // [columns, slot, channel] over rows of [channel, column]): the same
    // rows written into the state itself, the updates arranged as its rows
    // are.
    if (node.operation == "SET_ROWS" && node.writeSlot &&
        mutableStorage.count(valueDescriptors.at(outputId)->storageId)) {
      const capture::Value &result = *valueDescriptors.at(outputId);
      const capture::Value &storage = *valueDescriptors.at(result.storageId);
      int64_t updatesId = -1, indicesId = -1;
      for (const capture::Operand &operand : node.operands) {
        if (operand.slot == 0)
          updatesId = operand.value;
        if (operand.slot == 1)
          indicesId = operand.value;
      }
      std::optional<std::array<int, 4>> order;
      if (rearranged.count(outputId) != 0 && updatesId >= 0 && indicesId >= 0)
        order = rowArrangement(result, storage);
      if (order) {
        const capture::Value &updates = *valueDescriptors.at(updatesId);
        const auto made = [&](const capture::Value &like,
                              llvm::StringRef suffix) {
          capture::Value value = like;
          value.id = nextMadeId--;
          value.name = suffix.str() + "." + node.name;
          return value;
        };
        const auto emit = [&](llvm::StringRef name, mlir::ValueRange operands,
                              const capture::Value &value,
                              llvm::ArrayRef<mlir::NamedAttribute> attributes)
            -> mlir::Value {
          mlir::OperationState op(
              mlir::NameLoc::get(builder.getStringAttr(value.name)),
              mlir::OperationName(name, &context));
          op.addOperands(operands);
          op.addTypes(emittedTensorType(value));
          op.addAttributes(attributes);
          op.addAttribute("ggml.source_name",
                          builder.getStringAttr(value.name));
          mlir::Value created = builder.create(op)->getResult(0);
          values.emplace(value.id, created);
          return created;
        };
        // The updates' row dimension outermost, the others as the state's
        // row holds them, innermost first (GGML's permute: source dimension
        // i becomes axes[i]).
        std::array<int64_t, 4> axes{};
        for (int d : llvm::seq<int>(4))
          axes[(*order)[d]] = d;
        capture::Value permuted = made(updates, "state_rows");
        for (int d : llvm::seq<int>(4)) {
          permuted.ne[d] = updates.ne[(*order)[d]];
          permuted.nb[d] = updates.nb[(*order)[d]];
        }
        permuted.storageId = updates.storageId;
        permuted.storageOffset = updates.storageOffset;
        mlir::Value permutedValue =
            emit("ggml.permute", {values.at(updatesId)}, permuted,
                 {builder.getNamedAttr(
                     "axes", builder.getI64ArrayAttr(llvm::ArrayRef<int64_t>(
                                 axes.data(), axes.size())))});
        storageRoots.emplace(permuted.id, permuted.storageId);
        capture::Value dense = made(permuted, "state_rows_dense");
        dense.storageId = dense.id;
        dense.storageOffset = 0;
        for (int d : llvm::seq<int>(1, 4))
          dense.nb[d] = dense.nb[d - 1] * dense.ne[d - 1];
        dense.byteCount = dense.nb[3] * dense.ne[3];
        mlir::Value denseValue = emit("ggml.cont", {permutedValue}, dense, {});
        storageRoots.emplace(dense.id, dense.id);
        // [row width, rows]: what was dimension 1 is now the outermost.
        capture::Value rows = made(dense, "state_rows_flat");
        rows.ne = {storage.ne[0], dense.ne[3], 1, 1};
        rows.nb = {dense.nb[0], storage.nb[1], storage.nb[1] * dense.ne[3],
                   storage.nb[1] * dense.ne[3]};
        mlir::Value rowsValue = emit("ggml.reshape", {denseValue}, rows, {});
        storageRoots.emplace(rows.id, dense.id);
        capture::Value written = storage;
        written.id = nextMadeId--;
        written.name = storage.name;
        mlir::OperationState write(
            mlir::NameLoc::get(builder.getStringAttr(node.name)),
            mlir::OperationName("ggml.set_rows", &context));
        write.addOperands({rowsValue, values.at(indicesId),
                           values.at(currentState.at(storage.id))});
        write.addTypes(emittedTensorType(storage));
        write.addAttribute("ggml.source_name",
                           builder.getStringAttr(storage.name));
        values.emplace(written.id, builder.create(write)->getResult(0));
        storageRoots.emplace(written.id, storage.id);
        storageRoots.emplace(outputId, storage.id);
        stateOfWrite.emplace(outputId, written.id);
        currentState[storage.id] = written.id;
        lastWrite[storage.id] = static_cast<int64_t>(executionIndex);
        continue;
      }
    }

    // A read of mutable storage names the value that storage last held, not
    // the buffer the runtime bound.
    std::vector<capture::Operand> ssaOperands = node.operands;
    for (capture::Operand &operand : ssaOperands) {
      const int64_t valueId = operand.value;
      const int64_t storageId = valueDescriptors.at(valueId)->storageId;
      if (!mutableStorage.count(storageId) ||
          currentState.at(storageId) == storageId) {
        continue;
      }
      if (valueId == storageId || isFullStorageView(valueId, storageId)) {
        operand.value = currentState.at(storageId);
        continue;
      }
      // A partial alias built before the write still describes the old bytes.
      // A view of the state itself is rebuilt from what the state holds now
      // (an indexer reading back the keys this step wrote into some of its
      // cache's columns); other aliases are not.
      auto producer = nodesById.find(valueId);
      if (producer == nodesById.end() ||
          nodeOrder.at(producer->second->id) < lastWrite.at(storageId)) {
        // (Through reshapes and views of the state alone, its layout the
        // state's bytes as the alias reads them.)
        bool viewOfState = false;
        for (auto link = producer; link != nodesById.end() &&
                                   (link->second->operation == "VIEW" ||
                                    link->second->operation == "RESHAPE" ||
                                    link->second->operation == "PERMUTE" ||
                                    link->second->operation == "TRANSPOSE") &&
                                   link->second->operands.size() == 1;) {
          const int64_t source = link->second->operands.front().value;
          if (source == storageId) {
            viewOfState = true;
            break;
          }
          link = nodesById.find(source);
        }
        if (!viewOfState)
          fail("state alias ", valueId, " is read after storage ", storageId,
               " changed, but the alias was not rebuilt from the updated "
               "state");
        const int64_t state = currentState.at(storageId);
        auto rebuilt = rebuiltViews.find(valueId);
        if (rebuilt == rebuiltViews.end() || rebuilt->second.first != state) {
          capture::Value view = *valueDescriptors.at(valueId);
          view.id = nextMadeId--;
          view.name = "rebuilt." + view.name;
          mlir::OperationState op(
              mlir::NameLoc::get(builder.getStringAttr(view.name)),
              mlir::OperationName("ggml.view", &context));
          op.addOperands({values.at(state)});
          op.addTypes(emittedTensorType(view));
          op.addAttribute("ggml.source_name", builder.getStringAttr(view.name));
          values.emplace(view.id, builder.create(op)->getResult(0));
          storageRoots.emplace(view.id, storageId);
          rebuilt =
              rebuiltViews.insert_or_assign(valueId, std::pair{state, view.id})
                  .first;
        }
        operand.value = rebuilt->second.second;
      }
    }

    {
      int64_t root = outputId;
      const std::optional<size_t> slot = aliasedOperandSlot(node);
      if (slot) {
        std::optional<int64_t> source;
        for (const capture::Operand &operand : ssaOperands) {
          if (static_cast<size_t>(operand.slot) == *slot)
            source = operand.value;
        }
        // Nothing at that slot means the node was handed no buffer and owns
        // its own, which is how GGML spells a copy that allocates: it points
        // the destination slot at the node itself, and the capture does not
        // record a node as its own operand.
        if (source) {
          const auto found = storageRoots.find(*source);
          root = found == storageRoots.end() ? *source : found->second;
        }
      }
      if (root != outputId)
        storageRoots.emplace(outputId, root);
    }

    // A product's quantization scales are not its operands here. The input's
    // cancels: GGML divides the input by it and multiplies the product by it
    // again. The weight's multiplies the product, below.
    std::optional<int64_t> weightScale;
    if (const std::optional<int64_t> first = weightScaleSlot(node.operation)) {
      for (const capture::Operand &operand : ssaOperands)
        if (operand.slot == *first)
          weightScale = operand.value;
      llvm::erase_if(ssaOperands, [&](const capture::Operand &operand) {
        return operand.slot >= *first;
      });
    }

    std::vector<mlir::Value> operands;
    std::vector<int64_t> operandSlots;
    std::unordered_map<int64_t, int64_t> operandsBySlot;
    for (const capture::Operand &operand : ssaOperands) {
      const auto found = values.find(operand.value);
      if (found == values.end()) {
        fail("node ", outputId, " references unavailable value ",
             operand.value);
      }
      operands.push_back(found->second);
      operandSlots.push_back(operand.slot);
      operandsBySlot[operand.slot] = operand.value;
    }

    const capture::Value &outputValue = *valueDescriptors.at(outputId);
    // A value of its own dense F32 bytes, shaped `ne`.
    const auto madeF32 = [&](llvm::StringRef prefix, capture::Extents ne) {
      capture::Value value = outputValue;
      value.id = nextMadeId--;
      value.name = prefix.str() + "." + node.name;
      value.ggmlType = "f32";
      value.ne = ne;
      value.nb[0] = 4;
      for (int d : llvm::seq<int>(1, 4))
        value.nb[d] = value.nb[d - 1] * value.ne[d - 1];
      value.byteCount = value.nb[3] * value.ne[3];
      value.storageId = value.id;
      value.storageOffset = 0;
      storageRoots.emplace(value.id, value.id);
      return value;
    };
    // A scaled product's own, before its scale.
    const capture::Value unscaled =
        weightScale ? madeF32("unscaled", outputValue.ne) : outputValue;
    const mlir::OperationName registered(
        dialectOperationName(context, node.operation), &context);
    mlir::OperationState state(
        mlir::NameLoc::get(builder.getStringAttr(node.name)), registered);
    state.addOperands(operands);
    state.addTypes(emittedTensorType(unscaled));
    // The SSA operand order is the GGML slot order, and an operation writes
    // the storage its own result names. Both were recorded; both are checked
    // here and left out of the module.
    //
    // GGML leaves a gap where an optional operand was not given. An operation
    // that records how many operands each of its arguments took can carry that
    // gap; one that does not would silently shift every later operand into the
    // missing one's place, so there the slots have to be dense.
    const bool recordsOperandSegments =
        registered.hasTrait<mlir::OpTrait::AttrSizedOperandSegments>();
    int64_t previousSlot = -1;
    for (size_t index = 0; index < operandSlots.size(); ++index) {
      const int64_t slot = operandSlots[index];
      if (slot <= previousSlot) {
        fail("node ", outputId, " fills GGML slot ", slot, " from SSA operand ",
             index, ", out of GGML order");
      }
      previousSlot = slot;
      if (!recordsOperandSegments && slot != static_cast<int64_t>(index)) {
        fail("node ", outputId, " leaves GGML slot ", index, " empty, and ",
             registered.getStringRef().str(),
             " records no operand segment sizes to say so");
      }
    }
    const std::optional<int64_t> written =
        writtenStorage(node, operandsBySlot, valueDescriptors, outputValue);
    addDeclaredParameters(state, builder, node.parameters);
    addOperandParameters(state, builder, node, operandsBySlot, outputValue);
    if (!weightScale) {
      addValueProvenance(state, builder, outputValue);
      values.emplace(outputId, builder.create(state)->getResult(0));
    } else {
      values.emplace(unscaled.id, builder.create(state)->getResult(0));
      const auto emit = [&](llvm::StringRef name, mlir::ValueRange inputs,
                            const capture::Value &value) {
        mlir::OperationState op(
            mlir::NameLoc::get(builder.getStringAttr(value.name)),
            mlir::OperationName(name, &context));
        op.addOperands(inputs);
        op.addTypes(emittedTensorType(value));
        op.addAttribute("ggml.source_name", builder.getStringAttr(value.name));
        return builder.create(op)->getResult(0);
      };
      const capture::Value &scale = *valueDescriptors.at(*weightScale);
      mlir::Value factor = values.at(*weightScale);
      // An expert's scale, or its output channels' [N, experts]: each
      // route's expert's, gathered by the routes' ids as GGML gathered them
      // before its products carried their scales (the scale [width,
      // experts] repeated along the tokens, its rows picked by the ids). A
      // scale of one value, and a product's of a weight - one value or its
      // output channels' - multiply the product as they are.
      if (node.operation == "MUL_MAT_ID" &&
          scale.ne[0] * scale.ne[1] * scale.ne[2] * scale.ne[3] != 1) {
        const capture::Value &ids = *valueDescriptors.at(operandsBySlot.at(2));
        const int64_t experts =
            valueDescriptors.at(operandsBySlot.at(0))->ne[2];
        const int64_t width =
            scale.ne[0] == outputValue.ne[0] && scale.ne[1] == experts
                ? outputValue.ne[0]
                : 1;
        capture::Value table = madeF32("expert_scale", {width, experts, 1, 1});
        const auto root = storageRoots.find(*weightScale);
        table.storageId =
            root == storageRoots.end() ? *weightScale : root->second;
        table.storageOffset = scale.storageOffset;
        storageRoots[table.id] = table.storageId;
        factor = emit("ggml.reshape", {factor}, table);
        factor = emit(
            "ggml.repeat", {factor},
            madeF32("expert_scale_tokens", {width, experts, ids.ne[1], 1}));
        factor =
            emit("ggml.get_rows", {factor, values.at(operandsBySlot.at(2))},
                 madeF32("route_scale", {width, ids.ne[0], ids.ne[1], 1}));
      }
      mlir::OperationState scaled(
          mlir::NameLoc::get(builder.getStringAttr(node.name)),
          mlir::OperationName("ggml.mul", &context));
      scaled.addOperands({values.at(unscaled.id), factor});
      scaled.addTypes(emittedTensorType(outputValue));
      addValueProvenance(scaled, builder, outputValue);
      values.emplace(outputId, builder.create(scaled)->getResult(0));
    }

    // What this node leaves the buffer holding, for the reads that follow. A
    // write that covers no elements leaves it as it was, so the state keeps
    // its identity rather than gaining a result nothing produced.
    if (written && !writesNothing(outputValue)) {
      // A dense span of a dense state written through a view of it: the
      // state with that span replaced. Also where the span covers all of the
      // state here: how much it covers may depend on the request (a step's
      // tokens), which this graph alone does not say; a store that covers
      // all of it at every size is folded once the extents are derived
      // (ggml.store's folding in GgmlToHip).
      const capture::Value &storage = *valueDescriptors.at(*written);
      if ((!coversWholeStorage(outputValue) ||
           emittedTensorType(outputValue) != emittedTensorType(storage)) &&
          (node.operation == "FILL" || node.operation == "CPY") &&
          writesDenseSpan(outputValue, storage)) {
        capture::Value stored = storage;
        stored.id = nextMadeId--;
        mlir::OperationState store(
            mlir::NameLoc::get(builder.getStringAttr(node.name)),
            mlir::OperationName("ggml.store", &context));
        store.addOperands(
            {values.at(currentState.at(*written)), values.at(outputId)});
        store.addTypes(emittedTensorType(storage));
        store.addAttribute("ggml.source_name",
                           builder.getStringAttr(storage.name));
        values.emplace(stored.id, builder.create(store)->getResult(0));
        storageRoots.emplace(stored.id, *written);
        stateOfWrite.emplace(outputId, stored.id);
        currentState[*written] = stored.id;
        lastWrite[*written] = static_cast<int64_t>(executionIndex);
        continue;
      }
      if (!coversWholeStorage(outputValue)) {
        const capture::Value &root = *valueDescriptors.at(*written);
        fail("node ", node.id, " (", node.operation, " ", node.name,
             ") partially updates mutable storage ", *written, " (", root.name,
             "): ", outputValue.byteCount, " bytes at ",
             outputValue.storageOffset, " of ", root.byteCount,
             "; full-storage MemorySSA materialization is not implemented");
      }
      currentState[*written] = outputId;
      lastWrite[*written] = static_cast<int64_t>(executionIndex);
      // A write of all of a state through a view of other extents (a
      // recurrent state's slots, [row, sequence, slot]): the state in its
      // own, the same bytes.
      if (emittedTensorType(outputValue) != emittedTensorType(storage)) {
        capture::Value whole = storage;
        whole.id = nextMadeId--;
        mlir::OperationState reshape(
            mlir::NameLoc::get(builder.getStringAttr(node.name)),
            mlir::OperationName("ggml.reshape", &context));
        reshape.addOperands({values.at(outputId)});
        reshape.addTypes(emittedTensorType(storage));
        reshape.addAttribute("ggml.source_name",
                             builder.getStringAttr(storage.name));
        values.emplace(whole.id, builder.create(reshape)->getResult(0));
        storageRoots.emplace(whole.id, *written);
        stateOfWrite.emplace(outputId, whole.id);
        currentState[*written] = whole.id;
      }
    } else if (written) {
      // A write of nothing leaves its state what it was.
      stateOfWrite.emplace(outputId, currentState.at(*written));
    }
  }

  // Both of these need every node, so they run once the walk is done.
  for (const capture::Value &value : graph.values) {
    const auto found = storageRoots.find(value.id);
    const int64_t root = found == storageRoots.end() ? value.id : found->second;
    if (value.storageId != root) {
      fail("value ", value.id, " (", value.name, ") names storage ",
           value.storageId, ", but its operands reach ", root);
    }
  }
  for (const capture::StateBinding &binding : graph.stateBindings) {
    if (currentState.at(binding.storageId) !=
        stateAfter(binding.writes.back())) {
      fail("state ", valueDescriptors.at(binding.storageId)->name,
           " does not end the step holding its last write");
    }
  }

  std::vector<mlir::Value> outputs;
  for (const capture::Output &output : graph.outputs) {
    const auto found =
        values.find(output.kind == "state" ? stateAfter(output.id) : output.id);
    if (found == values.end()) {
      fail("graph output references unavailable value ", output.id);
    }
    outputs.push_back(found->second);
  }
  mlir::func::ReturnOp::create(builder, unknown, outputs);

  // What the compiler's ggml-to-hip pipeline requires the module to be (and
  // selects it by).
  module->setAttr("ggml.schema",
                  moduleBuilder.getStringAttr("hip-ggml-graph-v1"));
  std::vector<mlir::Attribute> symbols;
  // The caller's symbols, where they enter: the symbolizer seeds them at
  // the inputs and the views they name.
  for (const hip::ggml::emit::CallerSymbol &symbol : options.callerSymbols) {
    std::vector<mlir::NamedAttribute> described{
        moduleBuilder.getNamedAttr("name",
                                   moduleBuilder.getStringAttr(symbol.name)),
        moduleBuilder.getNamedAttr("type",
                                   moduleBuilder.getStringAttr("index")),
        moduleBuilder.getNamedAttr(
            "minimum", moduleBuilder.getI64IntegerAttr(symbol.minimum)),
        moduleBuilder.getNamedAttr(
            "maximum", moduleBuilder.getI64IntegerAttr(symbol.maximum))};
    if (!symbol.product.empty()) {
      std::vector<llvm::StringRef> factors(symbol.product.begin(),
                                           symbol.product.end());
      described.push_back(moduleBuilder.getNamedAttr(
          "product", moduleBuilder.getStrArrayAttr(factors)));
    }
    std::vector<mlir::Attribute> places;
    for (const hip::ggml::emit::CallerSymbol::Place &place : symbol.places) {
      std::vector<mlir::NamedAttribute> where{
          moduleBuilder.getNamedAttr("input",
                                     moduleBuilder.getStringAttr(place.value)),
          moduleBuilder.getNamedAttr(
              "dimension", moduleBuilder.getI64IntegerAttr(place.dimension)),
          moduleBuilder.getNamedAttr(
              "scale", moduleBuilder.getI64IntegerAttr(place.scale))};
      if (place.offset != 0)
        where.push_back(moduleBuilder.getNamedAttr(
            "offset", moduleBuilder.getI64IntegerAttr(place.offset)));
      places.push_back(moduleBuilder.getDictionaryAttr(where));
    }
    if (!places.empty())
      described.push_back(moduleBuilder.getNamedAttr(
          "inputs", moduleBuilder.getArrayAttr(places)));
    symbols.push_back(moduleBuilder.getDictionaryAttr(described));
  }
  module->setAttr("ggml.symbols", moduleBuilder.getArrayAttr(symbols));
  return module;
}

} // namespace

namespace hip::ggml::emit {

std::string serializeModule(const capture::CapturedGraph &graph,
                            const Options &options) {
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect>();
  registry.insert<mlir::ggml::GgmlDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();

  mlir::ModuleOp module = emitModule(context, graph, options);
  if (mlir::failed(mlir::verify(module))) {
    module.erase();
    fail("generated MLIR module failed verification");
  }
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream);
  stream << '\n';
  stream.flush();
  module.erase();

  return text;
}

} // namespace hip::ggml::emit
