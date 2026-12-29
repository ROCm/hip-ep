/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "HostLaunchLowering.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;

namespace {
// Compile Loom's prepared launch calculations into checked host LLVM code.
// Runtime dimensions remain function inputs. Each call computes grids and
// retained device scalars without compiling or interpreting the recipe again.
// This layer does not choose schedules or allocate graph buffers.
enum class Scalar { Index, Offset, I1, I32, I64 };
struct TypedValue {
  Value value;
  Scalar type;
};

std::optional<Scalar> parseType(llvm::StringRef name) {
  return llvm::StringSwitch<std::optional<Scalar>>(name)
      .Case("index", Scalar::Index)
      .Case("offset", Scalar::Offset)
      .Case("i1", Scalar::I1)
      .Case("i32", Scalar::I32)
      .Case("i64", Scalar::I64)
      .Default(std::nullopt);
}
bool addressType(Scalar type) {
  return type == Scalar::Index || type == Scalar::Offset;
}
std::optional<LLVM::ICmpPredicate> comparison(llvm::StringRef name) {
  return llvm::StringSwitch<std::optional<LLVM::ICmpPredicate>>(name)
      .Case("eq", LLVM::ICmpPredicate::eq)
      .Case("ne", LLVM::ICmpPredicate::ne)
      .Cases({"slt", "lt"}, LLVM::ICmpPredicate::slt)
      .Cases({"sle", "le", "max"}, LLVM::ICmpPredicate::sle)
      .Cases({"sgt", "gt"}, LLVM::ICmpPredicate::sgt)
      .Cases({"sge", "ge", "min"}, LLVM::ICmpPredicate::sge)
      .Case("ult", LLVM::ICmpPredicate::ult)
      .Case("ule", LLVM::ICmpPredicate::ule)
      .Case("ugt", LLVM::ICmpPredicate::ugt)
      .Case("uge", LLVM::ICmpPredicate::uge)
      .Default(std::nullopt);
}

class Lowering {
public:
  Lowering(OpBuilder &builder, Location location, LLVM::LLVMFuncOp function)
      : builder(builder), location(location), function(function) {}

  LogicalResult fail(llvm::StringRef message) {
    errorMessage = message.str();
    return failure();
  }
  llvm::StringRef getError() const { return errorMessage; }

  Value constant(int64_t value, unsigned bits = 64) {
    auto type = builder.getIntegerType(bits);
    return LLVM::ConstantOp::create(builder, location, type,
                                    builder.getIntegerAttr(type, value));
  }
  Value compare(LLVM::ICmpPredicate predicate, Value lhs, Value rhs) {
    return LLVM::ICmpOp::create(builder, location, predicate, lhs, rhs);
  }
  Value compare(LLVM::ICmpPredicate predicate, Value lhs, int64_t rhs) {
    return compare(predicate, lhs, constant(rhs));
  }
  Value both(Value lhs, Value rhs) {
    return LLVM::AndOp::create(builder, location, lhs, rhs);
  }
  // The branch dominates operations which could otherwise create LLVM poison
  // (division and shifts). Arithmetic overflow intrinsics themselves are total.
  void require(Value condition, int32_t status = -2006) {
    auto *rejected = new Block();
    auto *accepted = new Block();
    function.getBody().push_back(rejected);
    function.getBody().push_back(accepted);
    LLVM::CondBrOp::create(builder, location, condition, accepted, rejected);
    builder.setInsertionPointToStart(rejected);
    LLVM::ReturnOp::create(builder, location, constant(status, 32));
    builder.setInsertionPointToStart(accepted);
  }
  Value carrier(TypedValue value) {
    if (value.type == Scalar::I1)
      return LLVM::ZExtOp::create(builder, location, builder.getI64Type(),
                                  value.value);
    if (value.type == Scalar::I32)
      return LLVM::SExtOp::create(builder, location, builder.getI64Type(),
                                  value.value);
    return value.value;
  }
  Value slot(Value array, size_t ordinal) {
    return LLVM::GEPOp::create(builder, location, array.getType(),
                               builder.getI64Type(), array,
                               ValueRange{constant(ordinal)});
  }
  FailureOr<TypedValue> reference(const llvm::json::Value &entry) {
    auto index = entry.getAsInteger();
    if (!index || *index < 0 || uint64_t(*index) >= values.size()) {
      (void)fail("value ordinal exceeds preceding definitions");
      return failure();
    }
    return values[*index];
  }
  LogicalResult predicates(const llvm::json::Array *predicates,
                           bool functionContract = false) {
    if (!predicates)
      return fail("missing predicate list");
    for (const auto &entry : *predicates) {
      auto *predicate = entry.getAsObject();
      auto kind = predicate ? predicate->getString("kind") : std::nullopt;
      auto *arguments = predicate ? predicate->getArray("arguments") : nullptr;
      if (!kind || !arguments)
        return fail("malformed predicate");
      SmallVector<Value> operands;
      for (auto [ordinal, argument] : llvm::enumerate(*arguments)) {
        auto *value = argument.getAsObject();
        if (!value || value->size() != 1)
          return fail("malformed predicate argument");
        if (functionContract &&
            !value->get(ordinal == 0 ? "value" : "constant"))
          return fail(
              "function predicates require an input and literal bounds");
        if (auto literal = value->getInteger("constant")) {
          operands.push_back(constant(*literal));
        } else if (auto *index = value->get("value")) {
          auto referenced = reference(*index);
          if (failed(referenced))
            return failure();
          operands.push_back(carrier(*referenced));
        } else {
          return fail("unknown predicate argument");
        }
      }
      auto cmp = comparison(*kind);
      if (cmp && operands.size() == 2) {
        require(compare(*cmp, operands[0], operands[1]));
      } else if (*kind == "range" && operands.size() == 3) {
        require(
            both(compare(LLVM::ICmpPredicate::sge, operands[0], operands[1]),
                 compare(LLVM::ICmpPredicate::sle, operands[0], operands[2])));
      } else if (*kind == "mul" && operands.size() == 2) {
        require(compare(LLVM::ICmpPredicate::sgt, operands[1], 0));
        Value remainder =
            LLVM::SRemOp::create(builder, location, operands[0], operands[1]);
        require(compare(LLVM::ICmpPredicate::eq, remainder, 0));
      } else if (*kind == "pow2" && operands.size() == 1) {
        Value predecessor =
            LLVM::SubOp::create(builder, location, operands[0], constant(1));
        Value masked =
            LLVM::AndOp::create(builder, location, operands[0], predecessor);
        require(both(compare(LLVM::ICmpPredicate::sgt, operands[0], 0),
                     compare(LLVM::ICmpPredicate::eq, masked, 0)));
      } else {
        return fail("unsupported predicate or arity");
      }
    }
    return success();
  }

  template <typename Op> Value checkedArithmetic(Value lhs, Value rhs) {
    auto resultType = LLVM::LLVMStructType::getLiteral(
        builder.getContext(), {builder.getI64Type(), builder.getI1Type()});
    Value pair = Op::create(builder, location, resultType, lhs, rhs);
    Value overflow = LLVM::ExtractValueOp::create(builder, location, pair, 1);
    Value noOverflow =
        compare(LLVM::ICmpPredicate::eq, overflow, constant(0, 1));
    require(noOverflow, -2007);
    return LLVM::ExtractValueOp::create(builder, location, pair, 0);
  }

  LogicalResult operation(const llvm::json::Object &op) {
    auto name = op.getString("op");
    auto *inputList = op.getArray("operands");
    auto *resultList = op.getArray("results");
    if (!name || !inputList || !resultList)
      return fail("missing operation fields");
    SmallVector<TypedValue> inputs;
    SmallVector<Scalar> results;
    for (const auto &input : *inputList) {
      auto value = reference(input);
      if (failed(value))
        return failure();
      inputs.push_back(*value);
    }
    for (const auto &result : *resultList) {
      auto spelling = result.getAsString();
      auto type = spelling ? parseType(*spelling) : std::nullopt;
      if (!type)
        return fail("unsupported result type");
      results.push_back(*type);
    }
    if (*name == "assume") {
      if (inputs.empty() || inputs.size() != results.size())
        return fail("assume arity mismatch");
      for (size_t i = 0; i < inputs.size(); ++i) {
        if (!addressType(inputs[i].type) || inputs[i].type != results[i])
          return fail("assume type mismatch");
        values.push_back(inputs[i]);
      }
      return predicates(op.getArray("predicates"));
    }
    if (results.size() != 1)
      return fail("expected one operation result");
    Scalar type = results[0];
    Value value;
    if (*name == "constant") {
      auto literal = op.getInteger("value");
      if (!literal || !inputs.empty() || !addressType(type) ||
          (type == Scalar::Offset && *literal < 0))
        return fail("invalid address constant");
      value = constant(*literal);
    } else if (*name == "cast") {
      if (inputs.size() != 1 ||
          (!addressType(inputs[0].type) && !addressType(type)))
        return fail("invalid address cast");
      value = carrier(inputs[0]);
      if (type == Scalar::Offset && inputs[0].type == Scalar::I32)
        value = LLVM::ZExtOp::create(builder, location, builder.getI64Type(),
                                     inputs[0].value);
      if (type == Scalar::I32 || type == Scalar::I1) {
        // Match the existing evaluator's exact-integer domain. It rejects
        // casts that require wrapped/truncated facts rather than guessing bits.
        int64_t lower = type == Scalar::I1 ? 0 : INT32_MIN;
        int64_t upper = type == Scalar::I1 ? 1 : INT32_MAX;
        require(both(compare(LLVM::ICmpPredicate::sge, value, lower),
                     compare(LLVM::ICmpPredicate::sle, value, upper)),
                -2007);
        value = LLVM::TruncOp::create(
            builder, location,
            builder.getIntegerType(type == Scalar::I1 ? 1 : 32), value);
      }
    } else if (*name == "select") {
      if (inputs.size() != 3 || inputs[0].type != Scalar::I1 ||
          inputs[1].type != type || inputs[2].type != type)
        return fail("select type or arity mismatch");
      value = LLVM::SelectOp::create(builder, location, inputs[0].value,
                                     inputs[1].value, inputs[2].value);
    } else if (type == Scalar::I1 &&
               (*name == "andi" || *name == "ori" || *name == "xori")) {
      // Boolean logic on comparison results.
      if (inputs.size() != 2 || inputs[0].type != Scalar::I1 ||
          inputs[1].type != Scalar::I1)
        return fail("boolean operation type or arity mismatch");
      Value lhs = inputs[0].value, rhs = inputs[1].value;
      if (*name == "andi")
        value = LLVM::AndOp::create(builder, location, lhs, rhs);
      else if (*name == "ori")
        value = LLVM::OrOp::create(builder, location, lhs, rhs);
      else
        value = LLVM::XOrOp::create(builder, location, lhs, rhs);
    } else {
      if (inputs.size() != 2 || !addressType(inputs[0].type) ||
          inputs[0].type != inputs[1].type ||
          (*name != "cmp" && type != inputs[0].type))
        return fail("binary address operation type or arity mismatch");
      Value lhs = inputs[0].value, rhs = inputs[1].value;
      if (*name == "add") {
        value = checkedArithmetic<LLVM::SAddWithOverflowOp>(lhs, rhs);
      } else if (*name == "sub") {
        value = checkedArithmetic<LLVM::SSubWithOverflowOp>(lhs, rhs);
      } else if (*name == "mul" && type == Scalar::Index) {
        value = checkedArithmetic<LLVM::SMulWithOverflowOp>(lhs, rhs);
      } else if ((*name == "div" || *name == "rem") && type == Scalar::Index) {
        require(both(compare(LLVM::ICmpPredicate::sge, lhs, 0),
                     compare(LLVM::ICmpPredicate::sgt, rhs, 0)),
                -2007);
        if (*name == "div")
          value = LLVM::UDivOp::create(builder, location, lhs, rhs);
        else
          value = LLVM::URemOp::create(builder, location, lhs, rhs);
      } else if (*name == "andi" && type == Scalar::Index) {
        require(both(compare(LLVM::ICmpPredicate::sge, lhs, 0),
                     compare(LLVM::ICmpPredicate::sge, rhs, 0)),
                -2007);
        value = LLVM::AndOp::create(builder, location, lhs, rhs);
      } else if (*name == "shrui" && type == Scalar::Index) {
        // No carrier is selected in the legacy evaluator. Only nonnegative
        // operands have carrier-independent logical-right-shift semantics.
        require(both(compare(LLVM::ICmpPredicate::sge, lhs, 0),
                     compare(LLVM::ICmpPredicate::ult, rhs, 64)),
                -2007);
        value = LLVM::LShrOp::create(builder, location, lhs, rhs);
      } else if (*name == "shli" && type == Scalar::Index) {
        require(both(compare(LLVM::ICmpPredicate::sge, lhs, 0),
                     compare(LLVM::ICmpPredicate::ult, rhs, 64)),
                -2007);
        Value limit =
            LLVM::LShrOp::create(builder, location, constant(INT64_MAX), rhs);
        require(compare(LLVM::ICmpPredicate::ule, lhs, limit), -2007);
        value = LLVM::ShlOp::create(builder, location, lhs, rhs);
      } else if ((*name == "min" || *name == "max") && type == Scalar::Index) {
        auto cmp = *name == "min" ? LLVM::ICmpPredicate::slt
                                  : LLVM::ICmpPredicate::sgt;
        value = LLVM::SelectOp::create(builder, location,
                                       compare(cmp, lhs, rhs), lhs, rhs);
      } else if (*name == "cmp" && type == Scalar::I1) {
        auto spelling = op.getString("comparison");
        auto cmp = spelling ? comparison(*spelling) : std::nullopt;
        if (!cmp)
          return fail("unsupported address comparison");
        value = compare(*cmp, lhs, rhs);
      } else {
        return fail("unsupported address operation");
      }
    }
    if (type == Scalar::Offset)
      require(compare(LLVM::ICmpPredicate::sge, value, 0), -2007);
    values.push_back({value, type});
    return success();
  }

  LogicalResult emit(const llvm::json::Object &graph) {
    auto version = graph.getInteger("schema_version");
    auto *inputs = graph.getArray("inputs");
    auto *operations = graph.getArray("operations");
    auto *results = graph.getArray("results");
    if (!version || *version != 1 || !inputs || !operations || !results ||
        graph.getString("semantics") != "bounded-index64")
      return fail("unsupported schema or missing interface");
    auto *entry = function.addEntryBlock(builder);
    builder.setInsertionPointToStart(entry);
    Value inputArray = entry->getArgument(0),
          inputCount = entry->getArgument(1);
    Value resultArray = entry->getArgument(2),
          resultCount = entry->getArgument(3);
    require(
        both(compare(LLVM::ICmpPredicate::eq, inputCount, inputs->size()),
             compare(LLVM::ICmpPredicate::eq, resultCount, results->size())),
        -2005);
    auto nonnull = [&](Value pointer) {
      Value null = LLVM::ZeroOp::create(builder, location, pointer.getType());
      return compare(LLVM::ICmpPredicate::ne, pointer, null);
    };
    if (!inputs->empty())
      require(nonnull(inputArray), -2005);
    if (!results->empty())
      require(nonnull(resultArray), -2005);
    for (size_t i = 0; i < inputs->size(); ++i) {
      if ((*inputs)[i].getAsString() != "index")
        return fail("inputs must be index");
      Value value = LLVM::LoadOp::create(
          builder, location, builder.getI64Type(), slot(inputArray, i), 8);
      values.push_back({value, Scalar::Index});
    }
    if (failed(predicates(graph.getArray("predicates"), true)))
      return failure();
    for (const auto &operation : *operations) {
      auto *object = operation.getAsObject();
      if (!object)
        return fail("operation must be an object");
      if (failed(this->operation(*object)))
        return failure();
    }
    // Validate every result before making any stores. Failed calls cannot
    // leave a partially refreshed launch tuple for a subsequent invocation.
    SmallVector<Value> outputs;
    for (const auto &result : *results) {
      auto value = reference(result);
      if (failed(value))
        return failure();
      if (!addressType(value->type))
        return fail("results must be index or offset");
      outputs.push_back(value->value);
    }
    for (size_t i = 0; i < outputs.size(); ++i)
      LLVM::StoreOp::create(builder, location, outputs[i], slot(resultArray, i),
                            8);
    LLVM::ReturnOp::create(builder, location, constant(0, 32));
    return success();
  }

private:
  OpBuilder &builder;
  Location location;
  LLVM::LLVMFuncOp function;
  SmallVector<TypedValue> values;
  std::string errorMessage;
};
} // namespace

llvm::Expected<OwningOpRef<LLVM::LLVMFuncOp>>
mlir::hip::loom::buildHostLaunch(const llvm::json::Object &graph,
                                 Location location, llvm::StringRef name) {
  OpBuilder builder(location.getContext());
  auto pointer = LLVM::LLVMPointerType::get(location.getContext());
  auto type = LLVM::LLVMFunctionType::get(
      builder.getI32Type(),
      {pointer, builder.getI64Type(), pointer, builder.getI64Type()});
  // The caller may be a conversion rewriter. Build privately so rejection
  // cannot erase operations behind its rollback bookkeeping.
  OwningOpRef<LLVM::LLVMFuncOp> function(
      LLVM::LLVMFuncOp::create(builder, location, name, type));
  Lowering lowering(builder, location, *function);
  if (failed(lowering.emit(graph)))
    return llvm::createStringError("invalid host launch graph: " +
                                   lowering.getError());
  return function;
}

FailureOr<LLVM::LLVMFuncOp>
mlir::hip::loom::lowerHostLaunch(const llvm::json::Object &graph,
                                 OpBuilder &builder, Location location,
                                 llvm::StringRef name) {
  auto function = buildHostLaunch(graph, location, name);
  if (!function)
    return emitError(location) << llvm::toString(function.takeError());
  return cast<LLVM::LLVMFuncOp>(builder.insert(function->release()));
}
