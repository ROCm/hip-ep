/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip/Compiler/OpReport.h"
#include "hip/Conversion/UnsupportedOps.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/Transforms/FunctionRoles.h"
#include "hip/debug_log.h"

#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassInstrumentation.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace hip::compiler {

namespace {

struct Frontend {
  llvm::StringLiteral dialect;
  llvm::StringLiteral label;
};

// A new frontend needs its dialect here and a pass named convert-<x>-to-hip.
constexpr Frontend kFrontends[] = {
    {"onnx", "ONNX"}, {"torch", "PyTorch"}, {"ggml", "GGML"}};

const Frontend *frontendOf(mlir::Operation *op) {
  llvm::StringRef dialect = op->getName().getDialectNamespace();
  const auto *it = llvm::find_if(
      kFrontends, [&](const Frontend &f) { return f.dialect == dialect; });
  return it == std::end(kFrontends) ? nullptr : it;
}

// A tensor or a list of tensors. By name: this library does not link the Torch
// dialect.
bool hasTensor(mlir::Type type) {
  return type
      .walk([](mlir::Type part) {
        return mlir::isa<mlir::TensorType>(part) ||
                       part.getAbstractType().getName().ends_with("tensor")
                   ? mlir::WalkResult::interrupt()
                   : mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

// Packs or unpacks the values of other ops.
bool isListOp(mlir::Operation *op) {
  llvm::StringRef name = op->getName().getStringRef();
  return name.starts_with("torch.prim.List") ||
         name.starts_with("torch.prim.Tuple");
}

bool isSourceOp(mlir::Operation *op) {
  llvm::StringRef name = op->getName().getStringRef();
  return frontendOf(op) && llvm::any_of(op->getResultTypes(), hasTensor) &&
         !isListOp(op) && !op->hasTrait<mlir::OpTrait::ConstantLike>() &&
         name != "onnx.Constant" && name != "torch.vtensor.literal";
}

std::string sourceName(mlir::Operation *op) {
  llvm::StringRef name = op->getName().stripDialect();
  // These two ops only carry the name of the real op.
  if (name == "Custom" || name == "operator")
    if (auto real = op->getAttrOfType<mlir::StringAttr>(
            name == "Custom" ? "function_name" : "name"))
      name = real.getValue();
  name.consume_front("torch.");
  name.consume_front("aten.");
  return name.str();
}

using Counts = std::map<std::string, int64_t>;

// The number of each source op `loc` stands for.
llvm::SmallSetVector<uintptr_t, 4> sourcesOf(mlir::Location loc) {
  llvm::SmallSetVector<uintptr_t, 4> sources;
  loc->walk([&](mlir::Location part) {
    auto tag = mlir::dyn_cast<mlir::OpaqueLoc>(part);
    if (tag && tag.getUnderlyingTypeID() == mlir::TypeID::get<OpReport>())
      sources.insert(tag.getUnderlyingLocation());
    return mlir::WalkResult::advance();
  });
  return sources;
}

int64_t total(const Counts &counts) {
  int64_t sum = 0;
  for (const auto &[name, count] : counts)
    sum += count;
  return sum;
}

// "add" for one HIP op, "3 HIP ops: 2 less + 1 where" for several.
std::string toString(const Counts &counts) {
  const int64_t sum = total(counts);
  if (sum == 1)
    return counts.begin()->first;
  std::vector<std::pair<std::string, int64_t>> sorted(counts.begin(),
                                                      counts.end());
  llvm::stable_sort(
      sorted, [](const auto &a, const auto &b) { return a.second > b.second; });
  std::string text = std::to_string(sum) + " HIP ops: ";
  llvm::raw_string_ostream os(text);
  llvm::interleave(
      sorted, os,
      [&](const auto &hipOp) { os << hipOp.second << " " << hipOp.first; },
      " + ");
  return text;
}

// "Conv + 2 Relu": the ops of the model that one HIP op runs.
std::string membersToString(const Counts &members) {
  std::vector<std::pair<std::string, int64_t>> sorted(members.begin(),
                                                      members.end());
  llvm::stable_sort(
      sorted, [](const auto &a, const auto &b) { return a.second < b.second; });
  std::string text;
  llvm::raw_string_ostream os(text);
  llvm::interleave(
      sorted, os,
      [&](const auto &member) {
        if (member.second > 1)
          os << member.second << " ";
        os << member.first;
      },
      " + ");
  return text;
}

enum Section { Unsupported, Split, OneHipOp, Shared, Gone, NoHipOp, NoSource };

constexpr llvm::StringLiteral kSectionNames[] = {
    "UNSUPPORTED",       "SPLIT",     "ONE HIP OP", "SHARED",
    "MERGED OR REMOVED", "NO HIP OP", "NO SOURCE"};

constexpr llvm::StringLiteral kSectionTexts[] = {
    "ops cannot be converted",
    "ops became several HIP ops each",
    "ops became one HIP op each",
    "ops run together with other ops",
    "ops have no HIP op left after optimization",
    "ops need no HIP op",
    "HIP ops come from no known op of the model"};

} // namespace

struct OpReport::State {
  struct HipOps {
    int64_t of(size_t source) const {
      return source < own.size() ? ::hip::compiler::total(own[source]) +
                                       ::hip::compiler::total(shared[source])
                                 : 0;
    }

    std::vector<Counts> own;    // of each source op
    std::vector<Counts> shared; // of each source op, with other source ops
    // The source ops that share a HIP op, and its name.
    std::map<std::pair<std::string, std::string>, int64_t> groups;
    Counts noSource;
    int64_t total = 0;
  };

  ~State() { print(); }

  void tagSourceOps(mlir::ModuleOp module);
  uintptr_t tag(mlir::Operation *op);
  void addUnsupported(mlir::Operation *op);
  HipOps countHipOps(mlir::ModuleOp module) const;
  void findUnconverted(mlir::ModuleOp module);
  void findMarkedUnsupported(mlir::ModuleOp module);
  void print() const;

  const Frontend *frontend = nullptr;
  bool tagged = false;
  std::vector<std::string> sources; // name of each source op
  std::set<uintptr_t> unsupported;  // numbers of source ops
  std::optional<HipOps> converted, latest;
  bool finished = false;
  bool ranPastConversion = false;
  std::string failedPass;
};

// The number of a source op travels in the location, which every rewrite hands
// on. OpaqueLoc prints as the location it wraps, so diagnostics stay the same.
void OpReport::State::tagSourceOps(mlir::ModuleOp module) {
  tagged = true;
  module.walk([&](mlir::Operation *op) {
    if (isSourceOp(op))
      tag(op);
  });
}

uintptr_t OpReport::State::tag(mlir::Operation *op) {
  const uintptr_t source = sources.size();
  frontend = frontendOf(op);
  op->setLoc(mlir::OpaqueLoc::get(source, mlir::TypeID::get<OpReport>(),
                                  op->getLoc()));
  sources.push_back(sourceName(op));
  return source;
}

OpReport::State::HipOps
OpReport::State::countHipOps(mlir::ModuleOp module) const {
  HipOps hipOps;
  hipOps.own.resize(sources.size());
  hipOps.shared.resize(sources.size());
  module.walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
    // The body of an outlined rocMLIR kernel: its dispatch is what runs.
    if (op->hasAttr(mlir::hip::kRockKernelAttrName))
      return mlir::WalkResult::skip();
    // hip.size only copies a number to the GPU.
    if (!mlir::isa<mlir::hip::HipDpsOp>(op) || mlir::isa<mlir::hip::SizeOp>(op))
      return mlir::WalkResult::advance();
    auto tags = sourcesOf(op->getLoc());
    std::string name = op->getName().stripDialect().str();
    ++hipOps.total;
    if (tags.empty()) {
      ++hipOps.noSource[name];
    } else if (tags.size() == 1) {
      ++hipOps.own[tags.front()][name];
    } else {
      Counts members;
      for (uintptr_t tag : tags) {
        ++hipOps.shared[tag][name];
        ++members[sources[tag]];
      }
      ++hipOps.groups[{membersToString(members), name}];
    }
    return mlir::WalkResult::advance();
  });
  return hipOps;
}

void OpReport::State::addUnsupported(mlir::Operation *op) {
  auto tags = sourcesOf(op->getLoc());
  // Without a number: an op that returns no tensor, such as torch.aten.item, or
  // one that a rewrite made without a location.
  if (tags.empty())
    tags.insert(tag(op));
  unsupported.insert(tags.begin(), tags.end());
}

void OpReport::State::findUnconverted(mlir::ModuleOp module) {
  unsupported.clear();
  module.walk([&](mlir::Operation *op) {
    if (isSourceOp(op))
      addUnsupported(op);
  });
}

void OpReport::State::findMarkedUnsupported(mlir::ModuleOp module) {
  auto find = [&](bool listOps) {
    module.walk([&](mlir::Operation *op) {
      if (op->hasAttr(mlir::hip::kUnsupportedAttrName) && frontendOf(op) &&
          isListOp(op) == listOps)
        addUnsupported(op);
    });
  };
  find(/*listOps=*/false);
  // A list op mostly fails because the op it reads from did.
  if (unsupported.empty())
    find(/*listOps=*/true);
}

void OpReport::State::print() const {
  const bool failed = !failedPass.empty();
  if (sources.empty() || (!failed && !converted))
    return;
  const HipOps *shown = latest ? &*latest : converted ? &*converted : nullptr;

  struct Totals {
    int64_t count = 0, hipOps = 0;
  };
  Counts types; // ops of each type
  for (const std::string &name : sources)
    ++types[name];
  // Ops of one type share a line when the same became of them.
  std::map<std::tuple<Section, std::string, std::string>, Totals> grouped;
  auto add = [&](Section section, const std::string &op,
                 const std::string &result, int64_t count, int64_t hipOps) {
    Totals &totals = grouped[{section, op, result}];
    totals.count += count;
    totals.hipOps += hipOps;
  };
  int64_t sharing = 0;
  for (auto [index, name] : llvm::enumerate(sources)) {
    if (unsupported.count(index)) {
      add(Unsupported, name, "", 1, 0);
      continue;
    }
    if (!shown)
      continue;
    sharing += !shown->shared[index].empty();
    const int64_t now = shown->of(index);
    const int64_t before = converted ? converted->of(index) : now;
    if (now == 0) {
      add(before ? Gone : NoHipOp, name, "", 1, 0);
      continue;
    }
    // The line of its group says it all.
    if (now == 1 && shown->own[index].empty())
      continue;
    Counts hipOps = shown->own[index];
    for (const auto &[hipOp, count] : shown->shared[index])
      hipOps["shared " + hipOp] = count;
    std::string result = toString(hipOps);
    if (before && before != now)
      result += " (" + std::to_string(before) + " before optimization)";
    add(now > 1 ? Split : OneHipOp, name, result, 1, now);
  }
  if (shown) {
    for (const auto &[group, count] : shown->groups)
      add(Shared, group.first, group.second, count, count);
    for (const auto &[hipOp, count] : shown->noSource)
      add(NoSource, hipOp, "", count, count);
  }

  struct Line {
    Section section;
    std::string op, result;
    Totals totals;
  };
  std::vector<Line> lines;
  int64_t sectionCounts[std::size(kSectionNames)] = {};
  size_t widths[std::size(kSectionNames)] = {};
  for (const auto &[key, totals] : grouped) {
    auto [section, op, result] = key;
    sectionCounts[section] += totals.count;
    widths[section] = std::max(widths[section], op.size());
    if (section == Unsupported && totals.count != types[op])
      result = "(the model has " + std::to_string(types[op]) + ")";
    else if (!result.empty())
      result = "-> " + result;
    lines.push_back({section, std::move(op), std::move(result), totals});
  }
  // Its lines count HIP ops, its title the ops of the model in them.
  sectionCounts[Shared] = sharing;
  // The types with the most HIP ops come first.
  llvm::stable_sort(lines, [](const Line &a, const Line &b) {
    return std::make_tuple(a.section, -a.totals.hipOps, -a.totals.count) <
           std::make_tuple(b.section, -b.totals.hipOps, -b.totals.count);
  });

  // One write, so that reports of parallel compiles do not mix.
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "[hip-ep report] " << frontend->label << ": " << sources.size()
     << " ops (" << types.size() << " types) -> ";
  if (failed)
    os << "compile FAILED in " << failedPass << "\n";
  else if (ranPastConversion)
    os << converted->total << " HIP ops after conversion -> " << shown->total
       << " after optimization\n";
  else
    os << shown->total << " HIP ops\n";
  std::optional<Section> section;
  for (const Line &line : lines) {
    if (section != line.section) {
      section = line.section;
      os << "  " << kSectionNames[*section] << ": " << sectionCounts[*section];
      if (*section != NoSource)
        os << " of " << sources.size();
      // A HIP op without a source may be one of theirs.
      const bool unsure = *section == NoHipOp && !shown->noSource.empty();
      os << " "
         << (unsure ? llvm::StringRef("ops have no known HIP op")
                    : llvm::StringRef(kSectionTexts[*section]))
         << "\n";
    }
    os << llvm::format("%8lld", static_cast<long long>(line.totals.count))
       << "  ";
    if (line.result.empty())
      os << line.op << "\n";
    else
      os << llvm::left_justify(line.op, widths[line.section]) << " "
         << line.result << "\n";
  }
  llvm::errs() << text;
}

struct OpReport::CleanupPass
    : public mlir::PassWrapper<CleanupPass, mlir::OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CleanupPass)

  llvm::StringRef getArgument() const override {
    return "hip-op-report-cleanup";
  }
  llvm::StringRef getDescription() const override {
    return "Take the numbers of the op report out of the locations";
  }

  void runOnOperation() override {
    mlir::AttrTypeReplacer replacer;
    replacer.addReplacement(
        [](mlir::OpaqueLoc loc) -> std::optional<mlir::Attribute> {
          if (loc.getUnderlyingTypeID() != mlir::TypeID::get<OpReport>())
            return std::nullopt;
          return loc.getFallbackLocation();
        });
    replacer.recursivelyReplaceElementsIn(
        getOperation(), /*replaceAttrs=*/false, /*replaceLocs=*/true);
  }
};

class OpReport::Instrumentation : public mlir::PassInstrumentation {
public:
  explicit Instrumentation(std::shared_ptr<State> state)
      : state_(std::move(state)) {}

  // MLIR has no callback for the end of the outermost pipeline.
  ~Instrumentation() override {
    if (module_ && state_->failedPass.empty())
      finish();
  }

  void runBeforePass(mlir::Pass *pass, mlir::Operation *op) override {
    if (!isOutermost(op))
      return;
    const bool cleanup = mlir::isa<CleanupPass>(pass);
    if (!cleanup) {
      if (!state_->tagged)
        state_->tagSourceOps(module_);
      state_->ranPastConversion |= state_->converted.has_value();
    }
    // No HIP op, or no number, is left after these.
    if (cleanup || pass->getArgument() == "convert-hip-to-llvm") {
      finish();
      state_->finished = true;
    }
  }

  void runAfterPass(mlir::Pass *pass, mlir::Operation *op) override {
    if (!isOutermost(op) || !isConversion(pass))
      return;
    // A second conversion must not hide what was optimized after the first.
    const bool complete = state_->converted && state_->unsupported.empty();
    // A greedy conversion succeeds and leaves what it cannot convert.
    state_->findUnconverted(module_);
    if (!complete)
      state_->converted = state_->countHipOps(module_);
  }

  void runAfterPassFailed(mlir::Pass *pass, mlir::Operation *op) override {
    // The innermost pass fails first, then the adaptors around it. A pass
    // that is not registered has no argument.
    if (state_->failedPass.empty())
      state_->failedPass =
          (pass->getArgument().empty() ? pass->getName() : pass->getArgument())
              .str();
    if (isOutermost(op) && isConversion(pass))
      state_->findMarkedUnsupported(module_);
  }

private:
  void finish() {
    if (state_->finished)
      return;
    // A later pass, such as a plugin's, may have converted what was left.
    if (state_->converted)
      state_->findUnconverted(module_);
    state_->latest = state_->countHipOps(module_);
  }

  static bool isConversion(mlir::Pass *pass) {
    llvm::StringRef name = pass->getArgument();
    return name.starts_with("convert-") && name.ends_with("-to-hip");
  }

  bool isOutermost(mlir::Operation *op) {
    auto module = mlir::dyn_cast<mlir::ModuleOp>(op);
    if (!module || op->getParentOp())
      return false;
    module_ = module;
    return true;
  }

  std::shared_ptr<State> state_;
  mlir::ModuleOp module_;
};

bool OpReport::enabled() { return hipdnn_ep_debug_enabled(); }

void OpReport::attach(mlir::PassManager &pm) {
  if (!enabled())
    return;
  if (!state_)
    state_ = std::make_shared<State>();
  pm.addInstrumentation(std::make_unique<Instrumentation>(state_));
}

void OpReport::registerCleanup() { mlir::PassRegistration<CleanupPass>(); }

void OpReport::addCleanup(mlir::PassManager &pm) {
  if (enabled())
    pm.addPass(std::make_unique<CleanupPass>());
}

} // namespace hip::compiler
