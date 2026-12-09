/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- ExternalizeConstants.cpp - Commit hip.constant storage policy ------===//
//
// This pass intentionally has three phases:
//   1. validate every carrier/order and build a compatibility plan;
//   2. serialize the planned artifacts;
//   3. commit globals, replacements, and module metadata to the IR.
//
// A failed validation or artifact write therefore leaves the IR unchanged.
// FileSystem only exposes create_writer + fwrite, not rename/remove, so a
// failed later write can still leave a partial artifact. Source files are
// validated only in modes that read them. The shared ConstantsIO contract also
// does not report FileWriter short writes. This pass does not claim filesystem
// transactionality or sink guarantees that the current APIs cannot provide.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/IR/HipDialect.h"
#include "hip/Dialect/Transforms/Passes.h"
#include "hip/Support/ConstantsIO.h"
#include "hip/Support/DiskFileSystem.h"
#include "morphizen-foundation/file_io.hpp"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#define DEBUG_TYPE "hip-externalize-constants"

namespace mlir {
namespace hip {

#define GEN_PASS_DEF_EXTERNALIZECONSTANTSPASS
#include "hip/Dialect/Transforms/Passes.h.inc"

namespace {

constexpr int64_t kConstantAlignment = 64;
// Logical element count (a 4-bit packed byte holds two), so quantization does
// not move a table across the line. Sits above the largest token embedding of
// common local LLMs (Gemma-3-27B, 1.41e9) and below per-layer embedding tables
// (Gemma 3n E2B, 2.01e9).
constexpr int64_t kMinDiskResidentGatherElements = 1600000000;

using SourceKind = hip::ConstantOp::SourceKind;

struct ConstantPlan {
  hip::ConstantOp op;
  RankedTensorType type;
  DenseElementsAttr value;
  SourceKind source = SourceKind::Inline;
  bool externalize = false;
  bool splat = false;
  bool diskResident = false;
  int64_t numElements = 0;
  int64_t size = 0;
  /// Dense index in the generated constant metadata arrays.
  int64_t index = -1;
  /// Offset in the logical full constants blob and `hip.external_data`.
  int64_t blobOffset = 0;
  /// Process-local address of producer-owned constant storage.
  int64_t hostAddress = 0;
  /// Offset in the original external-data file named by `filePath`.
  int64_t sourceFileOffset = 0;
  /// Offset in the partial constants blob used by streaming memory sources.
  int64_t partialBlobOffset = 0;
  int64_t splatElementSize = 0;
  int64_t stage = -1;
  ConstantMetadataAccessPattern accessPattern =
      ConstantMetadataAccessPattern::Dense;
  int32_t expertGroup = -1;
  int32_t allowedTiers = kConstantTierAll;
  std::string filePath;
  std::string symbolName;
  std::string constantName;
  std::vector<char> ownedData;

  const void *data() const {
    if (!ownedData.empty())
      return ownedData.data();
    if (source == SourceKind::Memory)
      return reinterpret_cast<const void *>(
          static_cast<uintptr_t>(hostAddress));
    return value ? value.getRawData().data() : nullptr;
  }
};

std::string moduleBaseName(ModuleOp module) {
  if (auto sym =
          module->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
    return sym.getValue().str();
  return "model";
}

std::string sanitizeForMlirIdentifier(StringRef raw) {
  std::string result;
  result.reserve(raw.size());
  bool lastWasUnderscore = true;
  for (char c : raw) {
    bool keep = std::isalnum(static_cast<unsigned char>(c)) || c == '_';
    char next = keep ? c : '_';
    if (next == '_') {
      if (!lastWasUnderscore)
        result.push_back(next);
      lastWasUnderscore = true;
    } else {
      result.push_back(next);
      lastWasUnderscore = false;
    }
  }
  while (!result.empty() && result.back() == '_')
    result.pop_back();
  return result;
}

std::string elementTypeToString(Type elementType) {
  return llvm::TypeSwitch<Type, std::string>(elementType)
      .Case([](Float16Type) { return std::string("f16"); })
      .Case([](BFloat16Type) { return std::string("bf16"); })
      .Case([](Float32Type) { return std::string("f32"); })
      .Case([](Float64Type) { return std::string("f64"); })
      .Case([](IntegerType type) {
        return "i" + std::to_string(type.getWidth());
      })
      .Default([](Type type) {
        std::string text;
        llvm::raw_string_ostream os(text);
        type.print(os);
        return text;
      });
}

FailureOr<int64_t> checkedNumElements(hip::ConstantOp op,
                                      RankedTensorType type) {
  int64_t count = 1;
  for (int64_t dim : type.getShape())
    if (llvm::MulOverflow(count, dim, count)) {
      op.emitError("result element count overflows int64");
      return failure();
    }
  return count;
}

FailureOr<int64_t> checkedByteSize(hip::ConstantOp op, RankedTensorType type,
                                   int64_t numElements) {
  int64_t elementBytes =
      static_cast<int64_t>((type.getElementTypeBitWidth() + 7) / 8);
  int64_t size = 0;
  if (llvm::MulOverflow(numElements, elementBytes, size)) {
    op.emitError("result byte size overflows int64");
    return failure();
  }
  return size;
}

FailureOr<int64_t> checkedAlign(hip::ConstantOp op, int64_t value) {
  if (value > std::numeric_limits<int64_t>::max() - (kConstantAlignment - 1)) {
    op.emitError("constant layout alignment overflows int64");
    return failure();
  }
  return llvm::alignTo(value, kConstantAlignment);
}

LogicalResult validateFileRange(hip::ConstantOp op, StringRef path,
                                int64_t offset, int64_t size) {
  FilePtr file(std::fopen(path.str().c_str(), "rb"), &std::fclose);
  if (!file)
    return op.emitError("failed to open external data file: ") << path;
  if (fileSeek(file.get(), 0, SEEK_END) != 0)
    return op.emitError("failed to seek external data file: ") << path;
  int64_t fileSize = fileTell(file.get());
  if (fileSize < 0)
    return op.emitError("failed to determine external data file size: ")
           << path;
  if (offset > fileSize || size > fileSize - offset)
    return op.emitError("external data range [")
           << offset << ", " << (offset + size) << ") exceeds file size "
           << fileSize << ": " << path;
  return success();
}

LogicalResult expandI1Data(ConstantPlan &plan) {
  if (!plan.value || !plan.type.getElementType().isInteger(1) || plan.splat)
    return success();
  plan.ownedData.reserve(static_cast<size_t>(plan.numElements));
  for (const llvm::APInt &value : plan.value.getValues<llvm::APInt>())
    plan.ownedData.push_back(value.getBoolValue() ? 1 : 0);
  if (static_cast<int64_t>(plan.ownedData.size()) != plan.size)
    return plan.op.emitError("failed to expand i1 dense storage to one byte "
                             "per tensor element");
  return success();
}

FailureOr<DenseElementsAttr> denseFromBytes(ConstantPlan &plan) {
  ArrayRef<char> bytes(plan.ownedData);
  if (plan.type.getElementType().isInteger(1)) {
    // External i1 sources follow the runtime's one-byte-per-element contract,
    // while DenseElementsAttr bit-packs i1 storage. Normalize only this special
    // representation; all byte-aligned element types use their raw buffer.
    SmallVector<llvm::APInt> values;
    values.reserve(static_cast<size_t>(plan.numElements));
    for (char byte : bytes)
      values.emplace_back(/*numBits=*/1, static_cast<unsigned char>(byte) != 0);
    return DenseElementsAttr::get(plan.type, values);
  }
  DenseElementsAttr value =
      DenseElementsAttr::getFromRawBuffer(plan.type, bytes);
  if (!value)
    return plan.op.emitError(
        "external source bytes are not valid raw storage for carrier type");
  return value;
}

struct OrderedCarrier {
  hip::ConstantOp op;
  int category = 1;
  int64_t order = 0;
  int64_t walkOrder = 0;
};

FailureOr<SmallVector<hip::ConstantOp>>
collectOrderedCarriers(ModuleOp module) {
  SmallVector<OrderedCarrier> ordered;
  llvm::SmallDenseSet<int64_t, 16> explicitOrders;
  int64_t walkOrder = 0;
  bool valid = true;

  module.walk([&](hip::ConstantOp op) {
    OrderedCarrier carrier;
    carrier.op = op;
    carrier.walkOrder = walkOrder++;

    IntegerAttr explicitOrder = op.getSerializationOrderAttr();
    if (!explicitOrder) {
      carrier.order = carrier.walkOrder;
      ordered.push_back(carrier);
      return;
    }
    carrier.order = explicitOrder.getInt();
    carrier.category = 0;
    if (!explicitOrders.insert(carrier.order).second) {
      op.emitError("duplicate constant serialization order ") << carrier.order;
      valid = false;
      return;
    }
    ordered.push_back(carrier);
  });
  if (!valid)
    return failure();

  llvm::stable_sort(ordered,
                    [](const OrderedCarrier &lhs, const OrderedCarrier &rhs) {
                      if (lhs.category != rhs.category)
                        return lhs.category < rhs.category;
                      return lhs.category == 1 ? lhs.walkOrder < rhs.walkOrder
                                               : lhs.order < rhs.order;
                    });

  SmallVector<hip::ConstantOp> result;
  result.reserve(ordered.size());
  for (const OrderedCarrier &carrier : ordered)
    result.push_back(carrier.op);
  return result;
}

struct ConstantResidency {
  int64_t stage = -1;
  ConstantMetadataAccessPattern pattern = ConstantMetadataAccessPattern::Dense;
  int32_t expertGroup = -1;
  int32_t allowedTiers = kConstantTierAll;
  bool rowGatherOnly = false;
  int64_t logicalElementsPerStored = 1;
};

bool isOperandIn(OpOperand &use, MutableOperandRange range) {
  return llvm::any_of(range,
                      [&](OpOperand &operand) { return &operand == &use; });
}

bool isAxis0RowGather(OpOperand &use, int64_t rank,
                      int64_t &logicalElementsPerStored) {
  auto isAxis0 = [rank](int64_t axis) {
    return (axis < 0 ? axis + rank : axis) == 0;
  };
  logicalElementsPerStored = 1;
  Operation *user = use.getOwner();
  if (auto gather = dyn_cast<hip::GatherOp>(user)) {
    return &use == &gather.getDataMutable() &&
           isAxis0(static_cast<int64_t>(gather.getAxis()));
  }
  if (auto gbq = dyn_cast<hip::GatherBlockQuantizedOp>(user)) {
    if (&use != &gbq.getDataMutable() ||
        !isAxis0(static_cast<int64_t>(gbq.getGatherAxis()))) {
      return false;
    }
    if (gbq.getBits() == 4) {
      // Packed along quantize_axis: on axis 0 a stored row holds two table
      // rows, so rows cannot be read independently.
      if (isAxis0(static_cast<int64_t>(gbq.getQuantizeAxis()))) {
        return false;
      }
      logicalElementsPerStored = 2;
    }
    return true;
  }
  return false;
}

class ResidencyClassifier {
public:
  explicit ResidencyClassifier(ModuleOp module) {
    module.walk([&](Operation *op) {
      if (isa<hip::LoopOp, hip::ScanOp, hip::IfOp>(op)) {
        for (Operation *body : bodiesOf(op)) {
          bodyFuncs.insert(body);
        }
      } else if (isa<hip::QMoEOp, hip::QMoEAmdOp>(op)) {
        int32_t group = static_cast<int32_t>(expertGroups.size());
        expertGroups[op] = group;
      }
    });

    SmallVector<std::pair<Operation *, int64_t>> worklist;
    int64_t stage = 0;
    for (func::FuncOp func : module.getOps<func::FuncOp>()) {
      if (bodyFuncs.contains(func)) {
        continue;
      }
      for (Block &block : func.getBody()) {
        for (Operation &op : block) {
          stages[&op] = stage;
          if (isa<hip::LoopOp, hip::ScanOp, hip::IfOp>(op)) {
            for (Operation *body : bodiesOf(&op)) {
              worklist.push_back({body, stage});
            }
          }
          ++stage;
        }
      }
    }
    for (size_t i = 0; i < worklist.size(); ++i) {
      auto [body, bodyStage] = worklist[i];
      auto [it, inserted] = bodyStages.try_emplace(body, bodyStage);
      if (!inserted) {
        if (it->second <= bodyStage) {
          continue;
        }
        it->second = bodyStage;
      }
      body->walk([&](Operation *op) {
        if (isa<hip::LoopOp, hip::ScanOp, hip::IfOp>(op)) {
          for (Operation *nested : bodiesOf(op)) {
            worklist.push_back({nested, bodyStage});
          }
        }
      });
    }
  }

  ConstantResidency classify(hip::ConstantOp op) const {
    ConstantResidency result;
    Value value = op.getResult();
    if (value.use_empty()) {
      return result;
    }
    int64_t rank = op.getResult().getType().getRank();
    result.rowGatherOnly = true;
    bool first = true;
    for (OpOperand &use : value.getUses()) {
      ConstantResidency u = classifyUse(use, rank);
      result.allowedTiers &= u.allowedTiers;
      if (u.stage >= 0 && (result.stage < 0 || u.stage < result.stage)) {
        result.stage = u.stage;
      }
      result.rowGatherOnly &= u.rowGatherOnly;
      result.logicalElementsPerStored =
          std::max(result.logicalElementsPerStored, u.logicalElementsPerStored);
      if (first) {
        result.pattern = u.pattern;
        result.expertGroup = u.expertGroup;
        first = false;
      } else if (result.pattern == ConstantMetadataAccessPattern::ControlFlow) {
        continue;
      } else if (u.pattern == ConstantMetadataAccessPattern::ControlFlow) {
        result.pattern = u.pattern;
        result.expertGroup = -1;
      } else if (u.pattern != result.pattern ||
                 u.expertGroup != result.expertGroup) {
        result.pattern = ConstantMetadataAccessPattern::Dense;
        result.expertGroup = -1;
      }
    }
    return result;
  }

private:
  SmallVector<Operation *> bodiesOf(Operation *op) {
    SmallVector<Operation *> bodies;
    for (NamedAttribute attr : op->getAttrs()) {
      if (auto ref = dyn_cast<FlatSymbolRefAttr>(attr.getValue())) {
        if (auto body =
                symbols.lookupNearestSymbolFrom<func::FuncOp>(op, ref)) {
          bodies.push_back(body);
        }
      }
    }
    return bodies;
  }

  int64_t stageOf(Operation *user) const {
    auto func = user->getParentOfType<func::FuncOp>();
    if (!func) {
      return -1;
    }
    if (bodyFuncs.contains(func)) {
      return bodyStages.lookup_or(func, -1);
    }
    Operation *top = func.getBody().findAncestorOpInRegion(*user);
    return top ? stages.lookup_or(top, -1) : -1;
  }

  ConstantResidency classifyUse(OpOperand &use, int64_t rank) const {
    using Pattern = ConstantMetadataAccessPattern;
    Operation *user = use.getOwner();
    ConstantResidency u;
    u.stage = stageOf(user);
    u.rowGatherOnly = isAxis0RowGather(use, rank, u.logicalElementsPerStored);

    auto func = user->getParentOfType<func::FuncOp>();
    if (isa<hip::LoopOp, hip::ScanOp, hip::IfOp>(user) ||
        (func && bodyFuncs.contains(func))) {
      u.pattern = Pattern::ControlFlow;
      u.allowedTiers = kConstantTierDevice;
      return u;
    }
    if (u.rowGatherOnly) {
      u.pattern = Pattern::RowGather;
      return u;
    }

    auto expertOperand = [&](int32_t tiers) {
      u.pattern = Pattern::ExpertIndexed;
      u.expertGroup = expertGroups.lookup(user);
      u.allowedTiers = tiers;
    };
    if (auto qmoe = dyn_cast<hip::QMoEOp>(user)) {
      if (isOperandIn(use, qmoe.getFc1ExpertsWeightsMutable()) ||
          isOperandIn(use, qmoe.getFc1ScalesMutable()) ||
          isOperandIn(use, qmoe.getFc2ExpertsWeightsMutable()) ||
          isOperandIn(use, qmoe.getFc2ScalesMutable()) ||
          isOperandIn(use, qmoe.getFc3ExpertsWeightsMutable()) ||
          isOperandIn(use, qmoe.getFc3ScalesMutable())) {
        expertOperand(kConstantTierAll);
      } else if (isOperandIn(use, qmoe.getFc1ExpertsBiasMutable()) ||
                 isOperandIn(use, qmoe.getFc2ExpertsBiasMutable()) ||
                 isOperandIn(use, qmoe.getFc3ExpertsBiasMutable()) ||
                 isOperandIn(use, qmoe.getFc1ZeroPointsMutable()) ||
                 isOperandIn(use, qmoe.getFc2ZeroPointsMutable()) ||
                 isOperandIn(use, qmoe.getFc3ZeroPointsMutable())) {
        expertOperand(kConstantTierDevice);
      }
    } else if (auto amd = dyn_cast<hip::QMoEAmdOp>(user)) {
      if (isOperandIn(use, amd.getFc1ExpertsWeightsMutable()) ||
          isOperandIn(use, amd.getFc1ExpertsScalesMutable()) ||
          isOperandIn(use, amd.getFc2ExpertsWeightsMutable()) ||
          isOperandIn(use, amd.getFc2ExpertsScalesMutable())) {
        expertOperand(kConstantTierAll);
      }
    }
    return u;
  }

  SymbolTableCollection symbols;
  llvm::DenseSet<Operation *> bodyFuncs;
  llvm::DenseMap<Operation *, int64_t> stages;
  llvm::DenseMap<Operation *, int64_t> bodyStages;
  llvm::DenseMap<Operation *, int32_t> expertGroups;
};

class ConstantExternalizer {
public:
  ConstantExternalizer(ModuleOp module, morphizen::FileSystem &fs,
                       int64_t minElements, bool skipData,
                       bool allowMemorySources)
      : module(module), fs(fs), minElements(minElements), skipData(skipData),
        allowMemorySources(allowMemorySources),
        binFileName(moduleBaseName(module) + ".constants.bin") {}

  LogicalResult buildPlan() {
    if (minElements < 0)
      return module.emitError(
          "externalize-min-num-elements must be non-negative");
    if (failed(rejectStaleState()))
      return failure();

    FailureOr<SmallVector<hip::ConstantOp>> constants =
        collectOrderedCarriers(module);
    if (failed(constants))
      return failure();

    ResidencyClassifier classifier(module);
    llvm::StringSet<> plannedSymbols;
    int64_t currentOffset = 0;
    for (hip::ConstantOp op : *constants)
      if (failed(planConstant(op, classifier, currentOffset, plannedSymbols)))
        return failure();

    totalBlobSize = currentOffset;
    if (skipData && failed(planStreamingLayout()))
      return failure();
    return success();
  }

  LogicalResult writeArtifacts() {
    if (externalizedCount == 0)
      return success();
    return skipData ? writeStreamingArtifact() : writeFullArtifacts();
  }

  void applyPlan() {
    if (externalizedCount != 0)
      setModuleMetadata();

    for (ConstantPlan &plan : plans) {
      if (plan.externalize)
        commitExternal(plan);
      else
        commitInline(plan);
    }
  }

private:
  LogicalResult planConstant(hip::ConstantOp op,
                             const ResidencyClassifier &classifier,
                             int64_t &currentOffset,
                             llvm::StringSet<> &plannedSymbols) {
    ConstantPlan plan;
    plan.op = op;
    plan.type = op.getResult().getType();
    plan.source = op.getSourceKind();

    FailureOr<int64_t> count = checkedNumElements(op, plan.type);
    if (failed(count))
      return failure();
    plan.numElements = *count;
    FailureOr<int64_t> size = checkedByteSize(op, plan.type, plan.numElements);
    if (failed(size))
      return failure();
    plan.size = *size;

    // A packed INT4/UINT4 source is an i8 tensor whose buffer is only
    // ceil(numElements/2) bytes; its `size` attr already holds that packed
    // count, so honor it rather than the logical `checkedByteSize`.
    if (plan.source != SourceKind::Inline)
      if (auto sizeAttr = op.getSizeAttr()) {
        int64_t declared = sizeAttr.getInt();
        int64_t packedBytes = (plan.numElements + 1) / 2;
        if (plan.type.getElementTypeBitWidth() == 8 && declared == packedBytes)
          plan.size = declared;
      }

    if (plan.source == SourceKind::Inline) {
      if (failed(planInlineSource(plan)))
        return failure();
    } else if (failed(planExternalSource(plan))) {
      return failure();
    }

    ConstantResidency residency = classifier.classify(op);
    plan.stage = residency.stage;
    plan.accessPattern = residency.pattern;
    plan.expertGroup = residency.expertGroup;
    plan.allowedTiers = residency.allowedTiers;
    plan.diskResident = isDiskResidentGatherTable(plan, residency);
    if (plan.externalize &&
        failed(assignExternalStorage(plan, currentOffset, plannedSymbols)))
      return failure();
    plans.push_back(std::move(plan));
    return success();
  }

  bool isDiskResidentGatherTable(const ConstantPlan &plan,
                                 const ConstantResidency &residency) const {
    if (!skipData || !plan.externalize || plan.source != SourceKind::File) {
      return false;
    }
    return residency.rowGatherOnly &&
           plan.numElements * residency.logicalElementsPerStored >=
               kMinDiskResidentGatherElements;
  }

  LogicalResult planInlineSource(ConstantPlan &plan) {
    plan.value = cast<DenseElementsAttr>(plan.op.getValueAttr());
    plan.splat = plan.value.isSplat();
    plan.externalize = minElements > 0 && plan.numElements >= minElements;
    if (plan.splat) {
      plan.splatElementSize =
          static_cast<int64_t>(plan.value.getRawData().size());
      int64_t expectedElementSize =
          (plan.type.getElementTypeBitWidth() + 7) / 8;
      if (plan.splatElementSize != expectedElementSize)
        return plan.op.emitError("splat raw element size ")
               << plan.splatElementSize << " does not match expected size "
               << expectedElementSize;
      return success();
    }

    if (failed(expandI1Data(plan)))
      return failure();
    if (plan.ownedData.empty() &&
        static_cast<int64_t>(plan.value.getRawData().size()) != plan.size)
      return plan.op.emitError("dense raw byte size ")
             << plan.value.getRawData().size()
             << " does not match result byte size " << plan.size;
    return success();
  }

  LogicalResult planExternalSource(ConstantPlan &plan) {
    plan.externalize = minElements > 0;
    if (plan.source == SourceKind::Memory) {
      if (!allowMemorySources)
        return plan.op.emitError(
            "memory-address sources require production externalization with "
            "an injected FileSystem");
      plan.hostAddress = plan.op.getMemoryAddressAttr().getInt();
    } else {
      StringRef location = plan.op.getLocationAttr().getValue();
      plan.filePath = location.str();
      plan.sourceFileOffset = plan.op.getOffsetAttr().getInt();
      // Full serialization and inline materialization consume the source now.
      // Streaming preserves the file reference and deliberately does not
      // require the source file to be present at compile time.
      if ((!skipData || !plan.externalize) &&
          failed(validateFileRange(plan.op, location, plan.sourceFileOffset,
                                   plan.size)))
        return failure();
    }

    if (!plan.externalize)
      return materializeExternalSource(plan);
    return success();
  }

  LogicalResult materializeExternalSource(ConstantPlan &plan) {
    plan.ownedData.resize(static_cast<size_t>(plan.size));
    if (plan.source == SourceKind::Memory) {
      if (plan.size > 0)
        std::memcpy(plan.ownedData.data(),
                    reinterpret_cast<const void *>(
                        static_cast<uintptr_t>(plan.hostAddress)),
                    static_cast<size_t>(plan.size));
    } else if (plan.size > 0) {
      FilePtr file(std::fopen(plan.filePath.c_str(), "rb"), &std::fclose);
      if (!file || fileSeek(file.get(), plan.sourceFileOffset, SEEK_SET) != 0 ||
          std::fread(plan.ownedData.data(), 1, static_cast<size_t>(plan.size),
                     file.get()) != static_cast<size_t>(plan.size))
        return plan.op.emitError("failed to read external data file: ")
               << plan.filePath;
    }

    FailureOr<DenseElementsAttr> materialized = denseFromBytes(plan);
    if (failed(materialized))
      return failure();
    plan.value = *materialized;
    return success();
  }

  LogicalResult assignExternalStorage(ConstantPlan &plan,
                                      int64_t &currentOffset,
                                      llvm::StringSet<> &plannedSymbols) {
    if (!plan.diskResident) {
      FailureOr<int64_t> aligned = checkedAlign(plan.op, currentOffset);
      if (failed(aligned))
        return failure();
      plan.blobOffset = *aligned;
      if (plan.blobOffset > std::numeric_limits<int64_t>::max() - plan.size)
        return plan.op.emitError("constant layout range overflows int64");
      currentOffset = plan.blobOffset + plan.size;
    }

    if (externalizedCount >
        static_cast<size_t>(std::numeric_limits<int64_t>::max()))
      return plan.op.emitError("constant index overflows int64");
    plan.index = static_cast<int64_t>(externalizedCount++);
    setNames(plan);
    if (SymbolTable::lookupSymbolIn(module, plan.symbolName) ||
        !plannedSymbols.insert(plan.symbolName).second)
      return plan.op.emitError("externalized constant symbol collision: @")
             << plan.symbolName;
    return success();
  }

  LogicalResult planStreamingLayout() {
    int64_t currentOffset = 0;
    for (ConstantPlan &plan : plans) {
      if (!plan.externalize || plan.source == SourceKind::File || plan.splat)
        continue;
      FailureOr<int64_t> aligned = checkedAlign(plan.op, currentOffset);
      if (failed(aligned))
        return failure();
      plan.partialBlobOffset = *aligned;
      if (plan.partialBlobOffset >
          std::numeric_limits<int64_t>::max() - plan.size)
        return plan.op.emitError(
            "hybrid constant layout range overflows int64");
      currentOffset = plan.partialBlobOffset + plan.size;
    }
    partialBlobSize = currentOffset;
    return success();
  }

  void setModuleMetadata() {
    SmallVector<int64_t> sizes;
    SmallVector<int64_t> offsets;
    SmallVector<int32_t> sourceKinds;
    SmallVector<int64_t> splatValues;
    SmallVector<int64_t> splatElementSizes;
    SmallVector<Attribute> filePaths;
    SmallVector<int64_t> fileOffsets;
    SmallVector<int64_t> memOffsets;
    SmallVector<int64_t> stages;
    SmallVector<int32_t> accessPatterns;
    SmallVector<int32_t> expertGroups;
    SmallVector<int32_t> allowedTiers;
    sizes.reserve(externalizedCount);
    offsets.reserve(externalizedCount);

    MLIRContext *ctx = module.getContext();
    StringAttr emptyPath = StringAttr::get(ctx, "");
    for (const ConstantPlan &plan : plans) {
      if (!plan.externalize)
        continue;
      sizes.push_back(plan.size);
      offsets.push_back(plan.blobOffset);
      stages.push_back(plan.stage);
      accessPatterns.push_back(static_cast<int32_t>(plan.accessPattern));
      expertGroups.push_back(plan.expertGroup);
      allowedTiers.push_back(plan.allowedTiers);
      if (!skipData)
        continue;

      ConstantMetadataSourceKind kind;
      int64_t splatValue = 0;
      Attribute filePath = emptyPath;
      if (plan.source == SourceKind::File) {
        kind = plan.diskResident ? ConstantMetadataSourceKind::DiskFile
                                 : ConstantMetadataSourceKind::File;
        filePath = StringAttr::get(ctx, plan.filePath);
      } else if (plan.splat) {
        kind = ConstantMetadataSourceKind::Splat;
        std::memcpy(
            &splatValue, plan.data(),
            static_cast<size_t>(std::min<int64_t>(plan.splatElementSize, 8)));
      } else {
        kind = ConstantMetadataSourceKind::Memory;
      }
      sourceKinds.push_back(static_cast<int32_t>(kind));
      splatValues.push_back(splatValue);
      splatElementSizes.push_back(plan.splatElementSize);
      filePaths.push_back(filePath);
      fileOffsets.push_back(plan.sourceFileOffset);
      memOffsets.push_back(plan.partialBlobOffset);
    }

    module->setAttr("hip.constants_file", StringAttr::get(ctx, binFileName));
    module->setAttr("hipdnn.constant_sizes",
                    DenseI64ArrayAttr::get(ctx, sizes));
    module->setAttr("hipdnn.constant_offsets",
                    DenseI64ArrayAttr::get(ctx, offsets));
    module->setAttr("hipdnn.constant_stages",
                    DenseI64ArrayAttr::get(ctx, stages));
    module->setAttr("hipdnn.constant_access_patterns",
                    DenseI32ArrayAttr::get(ctx, accessPatterns));
    module->setAttr("hipdnn.constant_expert_groups",
                    DenseI32ArrayAttr::get(ctx, expertGroups));
    module->setAttr("hipdnn.constant_allowed_tiers",
                    DenseI32ArrayAttr::get(ctx, allowedTiers));
    if (!skipData)
      return;
    module->setAttr("hipdnn.constant_source_kinds",
                    DenseI32ArrayAttr::get(ctx, sourceKinds));
    module->setAttr("hipdnn.constant_splat_elem_values",
                    DenseI64ArrayAttr::get(ctx, splatValues));
    module->setAttr("hipdnn.constant_splat_elem_sizes",
                    DenseI64ArrayAttr::get(ctx, splatElementSizes));
    module->setAttr("hipdnn.constant_file_paths",
                    ArrayAttr::get(ctx, filePaths));
    module->setAttr("hipdnn.constant_file_offsets",
                    DenseI64ArrayAttr::get(ctx, fileOffsets));
    module->setAttr("hipdnn.constant_mem_offsets",
                    DenseI64ArrayAttr::get(ctx, memOffsets));
  }

  LogicalResult rejectStaleState() {
    static constexpr const char *attrs[] = {
        "hip.constants_file",
        "hipdnn.constant_sizes",
        "hipdnn.constant_offsets",
        "hipdnn.constant_source_kinds",
        "hipdnn.constant_splat_elem_values",
        "hipdnn.constant_splat_elem_sizes",
        "hipdnn.constant_file_paths",
        "hipdnn.constant_file_offsets",
        "hipdnn.constant_mem_offsets",
        "hipdnn.constant_stages",
        "hipdnn.constant_access_patterns",
        "hipdnn.constant_expert_groups",
        "hipdnn.constant_allowed_tiers",
    };
    for (const char *attr : attrs)
      if (module->hasAttr(attr))
        return module.emitError("hip-externalize-constants found stale `")
               << attr << "` metadata (duplicate invocation is unsupported)";

    bool foundExternalGlobal = false;
    module.walk([&](memref::GlobalOp global) {
      foundExternalGlobal |= global->hasAttr("hip.external_data");
    });
    if (foundExternalGlobal)
      return module.emitError(
          "hip-externalize-constants found pre-existing hip.external_data "
          "global (duplicate or stale externalization)");
    return success();
  }

  void setNames(ConstantPlan &plan) {
    plan.symbolName = "hip_ext_constant_";
    std::string fragment;
    if (StringAttr hint = plan.op.getSymbolNameHintAttr())
      fragment = sanitizeForMlirIdentifier(hint.getValue());
    if (!fragment.empty())
      plan.symbolName += fragment + "_";
    plan.symbolName += std::to_string(plan.index);

    if (StringAttr sourceName = plan.op.getSourceNameAttr())
      plan.constantName = sourceName.getValue().str();
  }

  ConstantEntry makeEntry(const ConstantPlan &plan, int64_t offset) const {
    ConstantEntry entry;
    entry.name = plan.constantName;
    entry.offset = offset;
    entry.size = plan.size;
    entry.data = plan.data();
    entry.splat_elem_size = plan.splatElementSize;
    entry.file_path = plan.filePath;
    entry.file_offset = plan.sourceFileOffset;
    return entry;
  }

  LogicalResult writeFullArtifacts() {
    std::vector<ConstantEntry> entries;
    llvm::json::Array manifestEntries;
    for (const ConstantPlan &plan : plans) {
      if (!plan.externalize)
        continue;
      entries.push_back(makeEntry(plan, plan.blobOffset));
      llvm::json::Array shape;
      for (int64_t dim : plan.type.getShape())
        shape.push_back(dim);
      llvm::json::Object item;
      item["name"] = plan.symbolName;
      item["shape"] = std::move(shape);
      item["element_type"] = elementTypeToString(plan.type.getElementType());
      item["offset"] = plan.blobOffset;
      item["size"] = plan.size;
      item["alignment"] = kConstantAlignment;
      manifestEntries.push_back(std::move(item));
    }
    if (!writeConstantsBinToFileSystem(&fs, binFileName, entries,
                                       totalBlobSize))
      return module.emitError(
                 "failed to write constants binary file via FileSystem: ")
             << binFileName;

    llvm::json::Object manifest;
    manifest["version"] = 1;
    manifest["binary_file"] = binFileName;
    manifest["num_constants"] = static_cast<int64_t>(externalizedCount);
    manifest["total_bytes"] = totalBlobSize;
    manifest["constants"] = std::move(manifestEntries);
    std::string json;
    llvm::raw_string_ostream os(json);
    os << llvm::formatv("{0:2}", llvm::json::Value(std::move(manifest)));

    std::string jsonName = moduleBaseName(module) + ".constants.json";
    auto writer = fs.create_writer_template(jsonName.c_str());
    if (!writer)
      return module.emitError(
                 "failed to open constants manifest via FileSystem: ")
             << jsonName;
    if (writer->fwrite(json.data(), json.size()) != json.size())
      return module.emitError(
                 "short write to constants manifest via FileSystem: ")
             << jsonName;
    return success();
  }

  LogicalResult writeStreamingArtifact() {
    std::vector<ConstantEntry> partialEntries;
    for (const ConstantPlan &plan : plans) {
      if (!plan.externalize || plan.source == SourceKind::File || plan.splat)
        continue;
      partialEntries.push_back(makeEntry(plan, plan.partialBlobOffset));
      partialEntries.back().file_path.clear();
      partialEntries.back().splat_elem_size = 0;
    }

    if (!partialEntries.empty() &&
        !writeConstantsBinToFileSystem(&fs, binFileName, partialEntries,
                                       partialBlobSize))
      return module.emitError("failed to write partial mem-addr constants file "
                              "via FileSystem: ")
             << binFileName;
    return success();
  }

  void commitInline(ConstantPlan &plan) {
    auto intType = dyn_cast<IntegerType>(plan.type.getElementType());
    if (intType && !intType.isSignless()) {
      commitInlineGlobal(plan);
      return;
    }
    OpBuilder builder(plan.op);
    auto constant =
        arith::ConstantOp::create(builder, plan.op.getLoc(), plan.value);
    plan.op.getResult().replaceAllUsesWith(constant.getResult());
    plan.op.erase();
  }

  // arith.constant rejects signed and unsigned integer element types, so these
  // are emitted as what arith.constant bufferizes to: a read-only global.
  void commitInlineGlobal(ConstantPlan &plan) {
    MemRefType memrefType =
        MemRefType::get(plan.type.getShape(), plan.type.getElementType());
    // Built before the global exists, so insert() uniques against the rest of
    // the module rather than against the new global itself.
    if (!symbolTable)
      symbolTable.emplace(module);
    OpBuilder moduleBuilder(module.getContext());
    auto global = memref::GlobalOp::create(
        moduleBuilder, plan.op.getLoc(), "hip_inline_constant",
        moduleBuilder.getStringAttr("private"), memrefType, plan.value,
        /*constant=*/true, moduleBuilder.getI64IntegerAttr(kConstantAlignment));
    symbolTable->insert(global, module.getBody()->begin());

    OpBuilder builder(plan.op);
    auto getGlobal = memref::GetGlobalOp::create(
        builder, plan.op.getLoc(), memrefType, global.getSymName());
    auto tensor = bufferization::ToTensorOp::create(
        builder, plan.op.getLoc(), plan.type, getGlobal,
        /*restrict=*/builder.getUnitAttr(), /*writable=*/nullptr);
    plan.op.getResult().replaceAllUsesWith(tensor.getResult());
    plan.op.erase();
  }

  void commitExternal(ConstantPlan &plan) {
    MemRefType memrefType =
        MemRefType::get(plan.type.getShape(), plan.type.getElementType());
    OpBuilder moduleBuilder(module.getBody(), module.getBody()->begin());
    SmallVector<NamedAttribute> externalEntries = {
        moduleBuilder.getNamedAttr("index",
                                   moduleBuilder.getI64IntegerAttr(plan.index)),
        moduleBuilder.getNamedAttr(
            "offset", moduleBuilder.getI64IntegerAttr(plan.blobOffset)),
        moduleBuilder.getNamedAttr("size",
                                   moduleBuilder.getI64IntegerAttr(plan.size)),
    };
    if (plan.diskResident) {
      externalEntries.push_back(moduleBuilder.getNamedAttr(
          "disk_resident", moduleBuilder.getUnitAttr()));
    }
    DictionaryAttr externalData =
        moduleBuilder.getDictionaryAttr(externalEntries);
    auto global = memref::GlobalOp::create(
        moduleBuilder, plan.op.getLoc(), plan.symbolName,
        moduleBuilder.getStringAttr("private"), memrefType,
        /*initial_value=*/nullptr, /*constant=*/false,
        moduleBuilder.getI64IntegerAttr(kConstantAlignment));
    global->setAttr("hip.external_data", externalData);

    OpBuilder builder(plan.op);
    auto getGlobal = memref::GetGlobalOp::create(builder, plan.op.getLoc(),
                                                 memrefType, plan.symbolName);
    auto tensor = bufferization::ToTensorOp::create(
        builder, plan.op.getLoc(), plan.type, getGlobal,
        /*restrict=*/builder.getUnitAttr(), /*writable=*/nullptr);
    plan.op.getResult().replaceAllUsesWith(tensor.getResult());
    plan.op.erase();
  }

  ModuleOp module;
  morphizen::FileSystem &fs;
  int64_t minElements;
  bool skipData;
  bool allowMemorySources;
  std::string binFileName;
  size_t externalizedCount = 0;
  int64_t totalBlobSize = 0;
  int64_t partialBlobSize = 0;
  std::vector<ConstantPlan> plans;
  std::optional<SymbolTable> symbolTable;
};

struct ExternalizeConstantsPass
    : public impl::ExternalizeConstantsPassBase<ExternalizeConstantsPass> {
  using ExternalizeConstantsPassBase::ExternalizeConstantsPassBase;

  ExternalizeConstantsPass(morphizen::FileSystem *fs, int64_t minElements,
                           bool skipConstantData)
      : fileSystem(fs), fsMinElements(minElements),
        fsSkipConstantData(skipConstantData) {}

  void runOnOperation() override {
    ModuleOp module = getOperation();
    std::unique_ptr<DiskFileSystem> fallback;
    morphizen::FileSystem *fs = fileSystem;
    bool allowMemorySources = fs != nullptr;
    int64_t minElements =
        fileSystem ? fsMinElements : externalizeMinNumElements.getValue();
    bool skipData =
        fileSystem ? fsSkipConstantData : skipConstantData.getValue();
    if (!fs) {
      StringRef outputDir = externalizeOutputDir.getValue();
      fallback = std::make_unique<DiskFileSystem>(
          outputDir.empty() ? "." : outputDir.str().c_str());
      fs = fallback.get();
    }

    ConstantExternalizer externalizer(module, *fs, minElements, skipData,
                                      allowMemorySources);
    if (failed(externalizer.buildPlan()) ||
        failed(externalizer.writeArtifacts())) {
      signalPassFailure();
      return;
    }
    externalizer.applyPlan();
  }

  morphizen::FileSystem *fileSystem = nullptr;
  int64_t fsMinElements = 0;
  bool fsSkipConstantData = false;
};

} // namespace

std::unique_ptr<mlir::Pass>
createExternalizeConstantsPass(morphizen::FileSystem *fs,
                               int64_t minNumElements, bool skipConstantData) {
  return std::make_unique<ExternalizeConstantsPass>(fs, minNumElements,
                                                    skipConstantData);
}

} // namespace hip
} // namespace mlir
