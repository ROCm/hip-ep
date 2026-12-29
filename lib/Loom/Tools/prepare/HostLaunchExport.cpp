/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "HostLaunchExport.h"
#include "iree/base/internal/math.h"
#include "loom/ops/callable_effects.h"
#include "loom/ops/func/ops.h"
#include "loom/ops/index/ops.h"
#include "loom/ops/scalar/ops.h"
#include "loom/ops/scf/ops.h"
#include "loom/pass/value_facts.h"
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool condition, const char *message) {
  if (!condition)
    throw std::invalid_argument(message);
}

const char *typeName(const loom_module_t *module, loom_value_id_t value) {
  auto type = loom_module_value_type(module, value);
  require(loom_type_is_scalar(type), "host launch requires scalar values");
  switch (loom_type_element_type(type)) {
  case LOOM_SCALAR_TYPE_INDEX:
    return "index";
  case LOOM_SCALAR_TYPE_OFFSET:
    return "offset";
  case LOOM_SCALAR_TYPE_I1:
    return "i1";
  case LOOM_SCALAR_TYPE_I32:
    return "i32";
  case LOOM_SCALAR_TYPE_I64:
    return "i64";
  default:
    throw std::invalid_argument("unsupported host launch scalar type");
  }
}

const char *operationName(const loom_op_t *op) {
  switch (op->kind) {
  case LOOM_OP_INDEX_CONSTANT:
    return "constant";
  case LOOM_OP_INDEX_CAST:
    return "cast";
  case LOOM_OP_INDEX_ASSUME:
    return "assume";
  case LOOM_OP_INDEX_ADD:
    return "add";
  case LOOM_OP_INDEX_SUB:
    return "sub";
  case LOOM_OP_INDEX_MUL:
    return "mul";
  case LOOM_OP_INDEX_MADD:
    return "madd";
  case LOOM_OP_INDEX_DIV:
    return "div";
  case LOOM_OP_INDEX_REM:
    return "rem";
  case LOOM_OP_INDEX_MIN:
    return "min";
  case LOOM_OP_INDEX_MAX:
    return "max";
  case LOOM_OP_INDEX_SHRUI:
    return "shrui";
  case LOOM_OP_INDEX_SHLI:
    return "shli";
  case LOOM_OP_INDEX_ANDI:
    return "andi";
  case LOOM_OP_INDEX_CMP:
    return "cmp";
  case LOOM_OP_SCF_SELECT:
    return "select";
  // Boolean logic. Loom canonicalizes conjunctions and disjunctions of
  // comparisons to these operations; the exporter admits only i1 operands.
  case LOOM_OP_SCALAR_ANDI:
    return "andi";
  case LOOM_OP_SCALAR_ORI:
    return "ori";
  case LOOM_OP_SCALAR_XORI:
    return "xori";
  default:
    throw std::invalid_argument("unsupported operation in host launch graph");
  }
}

bool isBooleanLogic(const loom_op_t *op) {
  return op->kind == LOOM_OP_SCALAR_ANDI || op->kind == LOOM_OP_SCALAR_ORI ||
         op->kind == LOOM_OP_SCALAR_XORI;
}

const char *comparisonName(loom_index_cmp_predicate_t predicate) {
  switch (predicate) {
  case LOOM_INDEX_CMP_PREDICATE_EQ:
    return "eq";
  case LOOM_INDEX_CMP_PREDICATE_NE:
    return "ne";
  case LOOM_INDEX_CMP_PREDICATE_SLT:
    return "slt";
  case LOOM_INDEX_CMP_PREDICATE_SLE:
    return "sle";
  case LOOM_INDEX_CMP_PREDICATE_SGT:
    return "sgt";
  case LOOM_INDEX_CMP_PREDICATE_SGE:
    return "sge";
  case LOOM_INDEX_CMP_PREDICATE_ULT:
    return "ult";
  case LOOM_INDEX_CMP_PREDICATE_ULE:
    return "ule";
  case LOOM_INDEX_CMP_PREDICATE_UGT:
    return "ugt";
  case LOOM_INDEX_CMP_PREDICATE_UGE:
    return "uge";
  default:
    throw std::invalid_argument("unsupported host launch comparison");
  }
}

// Native facts provide range inference. This check determines whether each
// surviving scalar operation can be lowered to checked host arithmetic.
// Require every operation to be defined over its full input domain, including
// inactive select arms. Do not reproduce the fact engine's recovery of exact
// results from unknown values.
class DomainProof {
public:
  DomainProof(const loom_module_t *module, loom_func_like_t function)
      : module(module) {
    iree_arena_block_pool_initialize(4096, iree_allocator_system(), &pool);
    loom_pass_value_fact_owner_initialize(&pool, &owner);
    auto status = loom_pass_value_fact_owner_prepare(
        &owner, module, loom_pass_value_fact_scope_function(function), &table);
    if (iree_status_is_ok(status))
      status = loom_value_fact_table_compute(table, module, function);
    if (!iree_status_is_ok(status)) {
      iree_status_ignore(status);
      loom_pass_value_fact_owner_deinitialize(&owner);
      iree_arena_block_pool_deinitialize(&pool);
      throw std::invalid_argument("cannot prove host launch integer domains");
    }
  }
  ~DomainProof() {
    loom_pass_value_fact_owner_deinitialize(&owner);
    iree_arena_block_pool_deinitialize(&pool);
  }
  void check(const loom_op_t *op) const {
    auto operands = loom_op_operands(op);
    auto facts = [&](size_t i) {
      auto result = loom_value_fact_table_lookup(table, operands[i]);
      require(result.range_lo <= result.range_hi,
              "host launch has an empty operand domain");
      return result;
    };
    bool proven = true;
    int64_t ignored;
    switch (op->kind) {
    case LOOM_OP_INDEX_ADD:
      proven =
          iree_checked_add_i64(facts(0).range_lo, facts(1).range_lo,
                               &ignored) &&
          iree_checked_add_i64(facts(0).range_hi, facts(1).range_hi, &ignored);
      break;
    case LOOM_OP_INDEX_SUB:
      proven =
          iree_checked_sub_i64(facts(0).range_lo, facts(1).range_hi,
                               &ignored) &&
          iree_checked_sub_i64(facts(0).range_hi, facts(1).range_lo, &ignored);
      // Native facts clamp address results to their type domain. Check the
      // mathematical lower endpoint before that clamp, including inactive
      // select arms, instead of treating a clamped zero as a range proof.
      if (loom_type_element_type(loom_module_value_type(
              module, loom_op_results(op)[0])) == LOOM_SCALAR_TYPE_OFFSET)
        proven &= facts(0).range_lo >= facts(1).range_hi;
      break;
    case LOOM_OP_INDEX_MUL:
      for (int64_t lhs : {facts(0).range_lo, facts(0).range_hi})
        for (int64_t rhs : {facts(1).range_lo, facts(1).range_hi})
          proven &= iree_checked_mul_i64(lhs, rhs, &ignored);
      break;
    case LOOM_OP_INDEX_MADD:
      // Export as checked mul followed by checked add. Reject overflow in
      // either operation, even if the other operation would bring the final
      // result into range. The generated intermediate must also be valid.
      for (int64_t lhs : {facts(0).range_lo, facts(0).range_hi}) {
        for (int64_t rhs : {facts(1).range_lo, facts(1).range_hi}) {
          int64_t product;
          if (!iree_checked_mul_i64(lhs, rhs, &product)) {
            proven = false;
            continue;
          }
          for (int64_t addend : {facts(2).range_lo, facts(2).range_hi})
            proven &= iree_checked_add_i64(product, addend, &ignored);
        }
      }
      break;
    case LOOM_OP_INDEX_DIV:
    case LOOM_OP_INDEX_REM:
      proven = facts(0).range_lo >= 0 && facts(1).range_lo > 0;
      break;
    case LOOM_OP_INDEX_SHRUI:
      proven = facts(0).range_lo >= 0 && facts(1).range_lo >= 0 &&
               facts(1).range_hi < 64;
      break;
    case LOOM_OP_INDEX_SHLI:
      // Canonicalized multiplication by a power of two. Prove both the shift
      // count and the mathematical result before selecting the 64-bit carrier.
      proven = facts(0).range_lo >= 0 && facts(1).range_lo >= 0 &&
               facts(1).range_hi < 64;
      if (proven)
        proven = static_cast<uint64_t>(facts(0).range_hi) <=
                 (static_cast<uint64_t>(INT64_MAX) >> facts(1).range_hi);
      break;
    case LOOM_OP_INDEX_ANDI:
      // Power-of-two remainders canonicalize to a mask. Nonnegative index
      // operands have identical results for every sufficient integer carrier.
      proven = facts(0).range_lo >= 0 && facts(1).range_lo >= 0;
      break;
    case LOOM_OP_INDEX_CMP:
      if (loom_index_cmp_predicate(op) >= LOOM_INDEX_CMP_PREDICATE_ULT)
        proven = facts(0).range_lo >= 0 && facts(1).range_lo >= 0;
      break;
    case LOOM_OP_INDEX_CAST: {
      auto source =
          loom_type_element_type(loom_module_value_type(module, operands[0]));
      auto destination = loom_type_element_type(
          loom_module_value_type(module, loom_op_results(op)[0]));
      int64_t lower = 0, upper = 0;
      proven = loom_value_facts_scalar_type_domain(destination, &lower, &upper);
      // i32 -> offset deliberately zero-extends its raw payload bits.
      if (!(source == LOOM_SCALAR_TYPE_I32 &&
            destination == LOOM_SCALAR_TYPE_OFFSET))
        proven &= facts(0).range_lo >= lower && facts(0).range_hi <= upper;
      break;
    }
    default:
      break;
    }
    for (size_t i = 0; i < op->result_count; ++i) {
      auto id = loom_op_results(op)[i];
      if (loom_type_element_type(loom_module_value_type(module, id)) ==
          LOOM_SCALAR_TYPE_OFFSET)
        proven &= loom_value_fact_table_lookup(table, id).range_lo >= 0;
    }
    if (!proven)
      throw std::invalid_argument(
          std::string("host launch cannot prove total integer domain for ") +
          operationName(op));
  }

private:
  const loom_module_t *module;
  iree_arena_block_pool_t pool{};
  loom_pass_value_fact_owner_t owner{};
  loom_value_fact_table_t *table = nullptr;
};

class Exporter {
public:
  explicit Exporter(const loom_module_t *module) : module(module) {}

  void define(loom_value_id_t value) {
    require(ordinals.emplace(value, valueCount++).second,
            "duplicate host launch value");
  }
  // Reads |value| through the ordinal already assigned to |existing|.
  void alias(loom_value_id_t value, loom_value_id_t existing) {
    require(ordinals.emplace(value, ordinal(existing)).second,
            "host launch value defined twice");
  }
  size_t ordinal(loom_value_id_t value) const {
    auto it = ordinals.find(value);
    require(it != ordinals.end(), "host launch value precedes its definition");
    return it->second;
  }
  void types(const loom_value_id_t *values, size_t count) {
    out << '[';
    for (size_t i = 0; i < count; ++i) {
      if (i)
        out << ',';
      // These names come from the closed type vocabulary above.
      out << '"' << typeName(module, values[i]) << '"';
    }
    out << ']';
  }
  void references(const loom_value_id_t *values, size_t count) {
    out << '[';
    for (size_t i = 0; i < count; ++i) {
      if (i)
        out << ',';
      out << ordinal(values[i]);
    }
    out << ']';
  }
  void predicates(const loom_predicate_t *values, size_t count,
                  bool functionContract = false) {
    out << '[';
    for (size_t i = 0; i < count; ++i) {
      const auto &predicate = values[i];
      const char *name = loom_predicate_kind_name(predicate.kind);
      // The launch graph's version-1 vocabulary is independent of Loom text
      // spelling. Preserve it for existing graph consumers.
      if (predicate.kind == LOOM_PREDICATE_MULTIPLE_OF) {
        name = "mul";
      } else if (predicate.kind == LOOM_PREDICATE_POWER_OF_TWO) {
        name = "pow2";
      }
      require(name && predicate.arg_count ==
                          loom_predicate_kind_argument_count(predicate.kind),
              "invalid host launch predicate");
      require(predicate.kind != LOOM_PREDICATE_NOT_NAN &&
                  predicate.kind != LOOM_PREDICATE_NOT_INF &&
                  predicate.kind != LOOM_PREDICATE_FINITE,
              "unsupported host launch predicate");
      if (i)
        out << ',';
      out << "{\"kind\":\"" << name << "\",\"arguments\":[";
      for (size_t j = 0; j < predicate.arg_count; ++j) {
        if (functionContract)
          require(
              predicate.arg_tags[j] ==
                  (j == 0 ? LOOM_PRED_ARG_VALUE : LOOM_PRED_ARG_CONST),
              "function launch predicates require an input and literal bounds");
        if (j)
          out << ',';
        if (predicate.arg_tags[j] == LOOM_PRED_ARG_VALUE) {
          require(predicate.args[j] >= 0 &&
                      uint64_t(predicate.args[j]) <= UINT32_MAX,
                  "invalid host launch predicate value");
          out << "{\"value\":"
              << ordinal(static_cast<loom_value_id_t>(predicate.args[j]))
              << '}';
        } else {
          require(predicate.arg_tags[j] == LOOM_PRED_ARG_CONST,
                  "unsupported host launch predicate argument");
          out << "{\"constant\":" << predicate.args[j] << '}';
        }
      }
      out << "]}";
    }
    out << ']';
  }

  const loom_module_t *module;
  std::map<loom_value_id_t, size_t> ordinals;
  size_t valueCount = 0;
  std::ostringstream out;
};
} // namespace

namespace {
// Body of one pure host function: a single structured block of scalar index
// operations ending in func.return.
const loom_block_t *hostFunctionBlock(const loom_module_t *module,
                                      loom_op_t *op) {
  require(op && loom_func_def_isa(op), "host launch requires a function");
  auto function = loom_func_like_cast(const_cast<loom_module_t *>(module), op);
  require(loom_callable_effects_is_pure(function),
          "host launch function must be pure");
  auto *body = loom_func_like_body(function);
  require(body && body->block_count == 1 &&
              !(body->flags & LOOM_REGION_INSTANCE_FLAG_CFG),
          "host launch requires one structured block");
  auto *block = loom_region_const_entry_block(body);
  require(block->last_op && loom_func_return_isa(block->last_op),
          "host launch return missing");
  return block;
}

void exportOperations(Exporter &exporter, const DomainProof &domains,
                      const loom_block_t *block, bool &first) {
  const loom_module_t *module = exporter.module;
  auto &out = exporter.out;
  for (auto *operation = block->first_op; operation != block->last_op;
       operation = operation->next_op) {
    require(operation->region_count == 0,
            "host launch cannot contain nested regions");
    const char *name = operationName(operation);
    domains.check(operation);
    if (!first)
      out << ',';
    first = false;
    if (operation->kind == LOOM_OP_INDEX_MADD) {
      require(operation->operand_count == 3 && operation->result_count == 1,
              "invalid host launch multiply-add arity");
      auto *operands = loom_op_operands(operation);
      auto result = loom_op_results(operation)[0];
      for (auto value : {operands[0], operands[1], operands[2], result})
        require(loom_type_element_type(loom_module_value_type(module, value)) ==
                    LOOM_SCALAR_TYPE_INDEX,
                "host launch multiply-add requires index values");
      // Keep the serialized vocabulary unchanged. The synthetic product has
      // its own ordinal, preceding the original operation's result.
      out << "{\"op\":\"mul\",\"operands\":";
      exporter.references(operands, 2);
      out << ",\"results\":[\"index\"]},{\"op\":\"add\",\"operands\":[";
      auto product = exporter.valueCount++;
      out << product << ',' << exporter.ordinal(operands[2])
          << "],\"results\":[\"index\"]}";
      exporter.define(result);
      continue;
    }
    if (isBooleanLogic(operation)) {
      require(operation->operand_count == 2 && operation->result_count == 1,
              "invalid host launch boolean arity");
      auto *operands = loom_op_operands(operation);
      auto result = loom_op_results(operation)[0];
      for (auto value : {operands[0], operands[1], result}) {
        auto type = loom_module_value_type(module, value);
        require(loom_type_is_scalar(type) &&
                    loom_type_element_type(type) == LOOM_SCALAR_TYPE_I1,
                "host launch bitwise logic requires scalar i1 values");
      }
    }
    out << "{\"op\":\"" << name << "\",\"operands\":";
    exporter.references(loom_op_operands(operation), operation->operand_count);
    out << ",\"results\":";
    exporter.types(loom_op_results(operation), operation->result_count);
    for (size_t i = 0; i < operation->result_count; ++i)
      exporter.define(loom_op_results(operation)[i]);
    if (loom_index_constant_isa(operation))
      out << ",\"value\":"
          << loom_attr_as_i64(loom_index_constant_value(operation));
    if (loom_index_cmp_isa(operation))
      out << ",\"comparison\":\""
          << comparisonName(loom_index_cmp_predicate(operation)) << '"';
    if (loom_index_assume_isa(operation)) {
      auto predicates = loom_index_assume_predicates(operation);
      out << ",\"predicates\":";
      exporter.predicates(predicates.predicate_list, predicates.count);
    }
    out << '}';
  }
}
} // namespace

std::string exportHostLaunch(const loom_module_t *module,
                             const std::vector<loom_op_t *> &functions,
                             const std::vector<int64_t> &constants) {
  require(!functions.empty(), "host launch requires a function");
  Exporter exporter(module);
  auto &out = exporter.out;
  auto first = loom_func_like_cast(const_cast<loom_module_t *>(module),
                                   functions.front());
  uint16_t inputCount = 0;
  const auto *inputs = loom_func_like_arg_ids(first, &inputCount);
  for (size_t i = 0; i < inputCount; ++i) {
    require(loom_type_element_type(loom_module_value_type(module, inputs[i])) ==
                LOOM_SCALAR_TYPE_INDEX,
            "host launch inputs must be index");
    exporter.define(inputs[i]);
  }
  out << "{\"schema_version\":1,\"semantics\":\"bounded-index64\",\"inputs\":";
  exporter.types(inputs, inputCount);
  uint16_t predicateCount = 0;
  const auto *predicates = loom_func_like_predicates(first, &predicateCount);
  out << ",\"predicates\":";
  exporter.predicates(predicates, predicateCount, true);
  out << ",\"operations\":[";
  bool firstOperation = true;
  std::vector<size_t> results;
  for (auto *op : functions) {
    const auto *block = hostFunctionBlock(module, op);
    auto function =
        loom_func_like_cast(const_cast<loom_module_t *>(module), op);
    // Every function evaluates the same issue scalars under the same
    // contract. Later functions read the first function's input ordinals.
    uint16_t count = 0;
    const auto *arguments = loom_func_like_arg_ids(function, &count);
    require(count == inputCount, "host functions disagree on their inputs");
    for (size_t i = 0; i < count; ++i) {
      require(loom_type_equal(loom_module_value_type(module, arguments[i]),
                              loom_module_value_type(module, inputs[i])),
              "host functions disagree on input types");
      if (arguments[i] != inputs[i])
        exporter.alias(arguments[i], inputs[i]);
    }
    DomainProof domains(module, function);
    exportOperations(exporter, domains, block, firstOperation);
    auto returned = loom_func_return_operands(block->last_op);
    for (size_t i = 0; i < returned.count; ++i) {
      auto type = loom_type_element_type(
          loom_module_value_type(module, returned.values[i]));
      require(type == LOOM_SCALAR_TYPE_INDEX || type == LOOM_SCALAR_TYPE_OFFSET,
              "host launch results must be index or offset");
      results.push_back(exporter.ordinal(returned.values[i]));
    }
  }
  // Exact kernel arguments become constant results after the functions'.
  for (int64_t value : constants) {
    if (!firstOperation)
      out << ',';
    firstOperation = false;
    out << "{\"op\":\"constant\",\"operands\":[],\"results\":[\"index\"],"
           "\"value\":"
        << value << '}';
    results.push_back(exporter.valueCount++);
  }
  out << "],\"results\":[";
  for (size_t i = 0; i < results.size(); ++i)
    out << (i ? "," : "") << results[i];
  out << "]}\n";
  return out.str();
}
