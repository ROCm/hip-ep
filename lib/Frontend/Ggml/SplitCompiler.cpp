/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- SplitCompiler.cpp - Compiling a ggml backend's split ---------------===//
//
// A split is captured as libhipep_backend rebuilt it - its tensors walked
// from its computed nodes to what they read (CaptureGraph.h's observeSplit) -
// and each captured
// value is named by the index describeSplit gives its tensor ("t7"), which
// is how the bindings and the shapes the compile writes find the tensors
// again. Compiling is the whole frontend's: the module emitted with the
// caller's symbols and its extents derived, then lowered and compiled by
// hip-ep's compiler, in this process, to LLVM bitcode the backend JIT-loads
// as the execution provider does its models.
//
//===----------------------------------------------------------------------===//

#include "hip/Frontend/Ggml/SplitCompiler.h"
#include "hip/ggml_q40_runtime_abi.h"

#include "hip/Dialect/Ggml/IR/GgmlDialect.h"
#include "hip/Dialect/Ggml/IR/GgmlLayout.h"
#include "hip/Dialect/Ggml/IR/GgmlOps.h"
#include "hip/Dialect/Ggml/IR/GgmlShapeExpr.h"
#include "hip/Dialect/Ggml/IR/GgmlStatePairs.h"
#include "hip/Dialect/Ggml/Transforms/Passes.h"
#include "hip/Dialect/Ggml/Transforms/StateDonation.h"
#include "hip/Frontend/Ggml/CaptureGraph.h"
#include "hip/Frontend/Ggml/CapturedGraph.h"
#include "hip/Frontend/Ggml/Error.h"
#include "hip/Frontend/Ggml/GgmlEmitter.h"
#include "hip/Frontend/Ggml/GgmlTensor.h"
#include "hip/Frontend/Ggml/SplitGraph.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/Sequence.h"
#include "llvm/Bitcode/BitcodeReader.h"
#include "llvm/Bitcode/BitcodeWriter.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/GlobalVariable.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include "compilation_options_generated.h"
#include "hip/Compiler/CompilerDriver.h"
#include "hip/Support/DiskFileSystem.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace capture = hip::ggml::capture;
namespace fs = std::filesystem;
using hip::ggml::fail;

namespace {

/// The described tensor a captured value is: values are named t<index>.
int64_t describedIndex(const capture::Value &value) {
  if (value.name.size() < 2 || value.name[0] != 't')
    fail("captured value '", value.name, "' is not a described tensor");
  return std::stoll(value.name.substr(1));
}

/// Which described tensor each of the code's inputs and outputs is, in the
/// order the emitter makes them the entry point's arguments and results (the
/// capture's), and which outputs may be written into an input's memory: a
/// state's update that nothing reads the old bytes of afterwards (`donated`,
/// [output, input] pairs).
llvm::json::Value bindings(const capture::CapturedGraph &graph,
                           mlir::ModuleOp module) {
  std::map<int64_t, const capture::Value *> values;
  for (const capture::Value &value : graph.values)
    values.emplace(value.id, &value);
  llvm::json::Array inputs, outputs, donated;
  for (const capture::Input &input : graph.inputs)
    inputs.push_back(describedIndex(*values.at(input.id)));
  for (const capture::Output &output : graph.outputs)
    outputs.push_back(describedIndex(*values.at(output.id)));

  auto entry = module.lookupSymbol<mlir::func::FuncOp>("main_graph");
  std::string reason;
  mlir::FailureOr<llvm::SmallVector<mlir::ggml::StatePair>> pairs =
      mlir::ggml::readStatePairs(entry, reason);
  mlir::FailureOr<llvm::SmallVector<mlir::ggml::StateDonation>> donation =
      mlir::ggml::proveStateDonation(module);
  if (failed(pairs) || failed(donation) || pairs->size() != donation->size())
    fail("the split's states cannot be read: ", reason);
  // Why a state is not updated in place, for whoever wonders where its copy
  // comes from.
  llvm::json::Array copied;
  for (auto [pair, decision] : llvm::zip(*pairs, *donation)) {
    if (decision.inPlace)
      donated.push_back(
          llvm::json::Array{static_cast<int64_t>(pair.outputIndex),
                            static_cast<int64_t>(pair.inputIndex)});
    else
      copied.push_back(llvm::json::Array{static_cast<int64_t>(pair.outputIndex),
                                         decision.reason});
  }
  return llvm::json::Object{{"inputs", std::move(inputs)},
                            {"outputs", std::move(outputs)},
                            {"donated", std::move(donated)},
                            {"copied", std::move(copied)}};
}

/// A shape expression as a compile's shapes spell it: a number, or
/// {"offset": c, "terms": {symbol: coefficient}}.
llvm::json::Value expression(mlir::Attribute attribute) {
  std::optional<mlir::ggml::ShapeExprView> view =
      mlir::ggml::getShapeExprView(attribute);
  if (!view)
    fail("a split tensor's layout holds no shape expression");
  if (view->isConstant())
    return view->offset;
  llvm::json::Object terms;
  for (const auto &[symbol, coefficient] : view->terms)
    terms[symbol.str()] = coefficient;
  return llvm::json::Object{{"offset", view->offset},
                            {"terms", std::move(terms)}};
}

/// Each described tensor's extents, strides and view offset as the module
/// has them once its extents are derived (model.ggml.mlir), and
/// the symbols with their bounds: the guard a split is checked against
/// before this code runs it (SplitShapes). A tensor the module does not
/// hold is null: nothing compiled reads it.
llvm::json::Value shapes(mlir::ModuleOp module,
                         const capture::SplitDescription &description) {
  auto entry = module.lookupSymbol<mlir::func::FuncOp>("main_graph");
  if (!entry)
    fail("the split's module has no main_graph");

  llvm::json::Array tensors;
  for (size_t i = 0; i < description.tensors.size(); ++i)
    tensors.push_back(nullptr);
  const auto record = [&](mlir::Value value, mlir::StringAttr name) {
    mlir::ggml::LayoutAttr layout = mlir::ggml::getGgmlLayout(value);
    if (!name || !layout || name.getValue().size() < 2 ||
        name.getValue()[0] != 't')
      return;
    const size_t index = std::stoul(name.getValue().substr(1).str());
    if (index >= tensors.size())
      return;
    llvm::json::Array ne, nb;
    for (mlir::Attribute e : layout.getExtents())
      ne.push_back(expression(e));
    for (mlir::Attribute e : layout.getStrides())
      nb.push_back(expression(e));
    llvm::json::Object shape{{"ne", std::move(ne)}, {"nb", std::move(nb)}};
    shape["view_offs"] = description.tensors[index].viewSrc >= 0
                             ? expression(layout.getOffset())
                             : llvm::json::Value(static_cast<int64_t>(
                                   description.tensors[index].viewOffs));
    tensors[index] = std::move(shape);
  };
  for (mlir::BlockArgument argument : entry.getArguments())
    record(argument, entry.getArgAttrOfType<mlir::StringAttr>(
                         argument.getArgNumber(), "ggml.source_name"));
  entry.walk([&](mlir::Operation *op) {
    if (op->getNumResults() == 1)
      record(op->getResult(0),
             op->getAttrOfType<mlir::StringAttr>("ggml.source_name"));
  });

  llvm::json::Array symbols;
  if (auto declared = module->getAttrOfType<mlir::ArrayAttr>("ggml.symbols"))
    for (mlir::Attribute attribute : declared) {
      auto d = llvm::dyn_cast<mlir::DictionaryAttr>(attribute);
      auto name = d ? d.getAs<mlir::StringAttr>("name") : nullptr;
      if (!name)
        continue;
      llvm::json::Object symbol{{"name", name.getValue().str()}};
      if (auto minimum = d.getAs<mlir::IntegerAttr>("minimum"))
        symbol["minimum"] = minimum.getInt();
      if (auto maximum = d.getAs<mlir::IntegerAttr>("maximum"))
        symbol["maximum"] = maximum.getInt();
      if (auto product = d.getAs<mlir::ArrayAttr>("product")) {
        llvm::json::Array factors;
        for (mlir::Attribute factor : product)
          factors.push_back(
              llvm::cast<mlir::StringAttr>(factor).getValue().str());
        symbol["product"] = std::move(factors);
      }
      symbols.push_back(std::move(symbol));
    }
  return llvm::json::Object{{"symbols", std::move(symbols)},
                            {"tensors", std::move(tensors)}};
}

/// Whether `path` now holds `text`.
bool writeText(const fs::path &path, const std::string &text) {
  std::ofstream out(path);
  out << text << "\n";
  out.close();
  return static_cast<bool>(out);
}

/// What the disk does not take refuses nothing of the split (Error.h): not a
/// hip::ggml::Error.
void write(const fs::path &path, const llvm::json::Value &document,
           bool pretty = false) {
  if (!writeText(path, pretty ? llvm::formatv("{0:2}", document).str()
                              : llvm::formatv("{0}", document).str()))
    throw std::runtime_error("cannot write " + path.string());
}

/// `info` in the code at `path`, a constant string it exports as
/// kSplitInfoSymbol: the code carries what running it takes, and nothing
/// beside it can disagree with it.
void embedInfo(const fs::path &path, const llvm::json::Value &info) {
  llvm::LLVMContext context;
  std::unique_ptr<llvm::Module> module;
  {
    // Read, not mapped: the file is written over below.
    llvm::ErrorOr<std::unique_ptr<llvm::MemoryBuffer>> buffer =
        llvm::MemoryBuffer::getFile(path.string(), /*IsText=*/false,
                                    /*RequiresNullTerminator=*/false,
                                    /*IsVolatile=*/true);
    if (!buffer)
      throw std::runtime_error("cannot read " + path.string() + ": " +
                               buffer.getError().message());
    llvm::Expected<std::unique_ptr<llvm::Module>> parsed =
        llvm::parseBitcodeFile((*buffer)->getMemBufferRef(), context);
    if (!parsed)
      throw std::runtime_error("cannot read the code in " + path.string() +
                               ": " + llvm::toString(parsed.takeError()));
    module = std::move(*parsed);
  }
  llvm::Constant *text = llvm::ConstantDataArray::getString(
      context, llvm::formatv("{0}", info).str(), /*AddNull=*/true);
  new llvm::GlobalVariable(*module, text->getType(), /*isConstant=*/true,
                           llvm::GlobalValue::ExternalLinkage, text,
                           capture::kSplitInfoSymbol);
  std::error_code ec;
  llvm::raw_fd_ostream out(path.string(), ec, llvm::sys::fs::OF_None);
  if (!ec) {
    llvm::WriteBitcodeToFile(*module, out);
    out.close();
  }
  if (ec || out.has_error()) {
    out.clear_error();
    throw std::runtime_error("cannot write " + path.string());
  }
}

/// Each captured value named by the described tensor it is ("t7"); a leaf
/// read in the shape the description gives it (a cache written whole is read
/// in the shape it is written in).
void nameValues(
    capture::CapturedGraph &graph, const capture::SplitDescription &description,
    const std::unordered_map<const hip::ggml::Tensor *, int64_t> &ids) {
  std::unordered_map<int64_t, int64_t> indexOfId;
  for (size_t i = 0; i < description.originals.size(); ++i) {
    auto found = ids.find(description.originals[i]);
    if (found != ids.end())
      indexOfId.emplace(found->second, static_cast<int64_t>(i));
  }
  for (capture::Value &value : graph.values) {
    auto found = indexOfId.find(value.id);
    if (found == indexOfId.end())
      fail("captured value '", value.name, "' is no described tensor");
    const capture::SplitDescription::Tensor &t =
        description.tensors[found->second];
    value.name = "t" + std::to_string(found->second);
    if (t.op == "NONE")
      for (unsigned d = 0; d < 4; ++d) {
        value.ne[d] = t.ne[d];
        value.nb[d] = static_cast<int64_t>(t.nb[d]);
      }
  }
  std::unordered_map<int64_t, std::string> names;
  for (const capture::Value &value : graph.values)
    names.emplace(value.id, value.name);
  for (capture::Input &input : graph.inputs)
    input.name = names.at(input.id);
  for (capture::Output &output : graph.outputs)
    output.name = names.at(output.id);
  for (capture::Node &node : graph.nodes)
    node.name = names.at(node.id);
}

//===----------------------------------------------------------------------===//
// Which extents are symbols
//===----------------------------------------------------------------------===//
//
// Each extent of what the split reads that is not the model's (a weight's, a
// cache's) is a guess, a size of its own; an extent of one is one (a
// broadcast; a step of one token is code for one row). ggml-symbolize-shapes
// derives the split from the guesses and the lengths and starts of its views
// as unknowns, and learns from what the operations require which guesses are
// one size and which a number. Each class left is a symbol, read where it
// enters, bounded where the split's views stay inside their sources.

/// Where a symbol is put before the symbolizer derives the rest.
struct Seed {
  int32_t tensor = 0;
  int dimension = 0;
  std::string symbol;
  /// The extent is this many times the symbol (an image's width, its patches
  /// times the patch).
  int64_t scale = 1;
};

/// The largest value a symbol is compiled for when nothing bounds it.
constexpr int64_t kUnbounded = std::numeric_limits<int32_t>::max();

std::vector<hip::ggml::emit::CallerSymbol>
callerSymbols(const std::vector<Seed> &seeds,
              const std::map<std::string, int64_t> &bounds, bool products) {
  std::vector<hip::ggml::emit::CallerSymbol> symbols;
  for (const auto &[name, maximum] : bounds) {
    hip::ggml::emit::CallerSymbol symbol;
    symbol.name = name;
    symbol.maximum = maximum;
    for (const Seed &seed : seeds)
      if (seed.symbol == name)
        symbol.places.push_back({"t" + std::to_string(seed.tensor),
                                 static_cast<unsigned>(seed.dimension),
                                 seed.scale});
    symbols.push_back(std::move(symbol));
  }
  // A tensor of two symbolic extents has their product in its strides; an
  // input may carry one (an image's tokens, its columns times its rows).
  for (auto a = bounds.begin(); products && a != bounds.end(); ++a)
    for (auto b = std::next(a); b != bounds.end(); ++b) {
      hip::ggml::emit::CallerSymbol product;
      product.name = a->first + "_" + b->first;
      product.maximum = a->second * b->second;
      product.product = {a->first, b->first};
      for (const Seed &seed : seeds)
        if (seed.symbol == product.name)
          product.places.push_back({"t" + std::to_string(seed.tensor),
                                    static_cast<unsigned>(seed.dimension),
                                    seed.scale});
      symbols.push_back(std::move(product));
    }
  return symbols;
}

/// What ggml-symbolize-shapes inferred of guesses: each guess's class, none
/// for one it fixed at a number, and the least and greatest size of each
/// class its views allow.
struct Inferred {
  std::map<std::string, std::optional<std::string>> classes;
  std::map<std::string, std::pair<int64_t, int64_t>> bounds;
  /// Classes that are the product of two others (an image's tokens), by
  /// their guesses.
  std::map<std::string, std::pair<std::string, std::string>> products;
  /// Guesses that are a multiple of their class (an image's width, its
  /// patches times the patch), and the multiple.
  std::map<std::string, int64_t> scales;
  /// Product classes that are a multiple of their factors' product (an
  /// image's tokens, its patches in threes), and the multiple.
  std::map<std::string, int64_t> productScales;
};

/// The symbols a split's code is compiled with, as the emitter takes them.
std::vector<hip::ggml::emit::CallerSymbol>
callerSymbolsOf(const capture::SymbolSpec &spec) {
  std::vector<hip::ggml::emit::CallerSymbol> symbols;
  for (const capture::SymbolSpec::Symbol &s : spec.symbols) {
    hip::ggml::emit::CallerSymbol symbol;
    symbol.name = s.name;
    symbol.minimum = s.minimum;
    symbol.maximum = s.maximum;
    symbol.product = s.product;
    for (const capture::SymbolSpec::Place &p : s.places)
      symbol.places.push_back({"t" + std::to_string(p.tensor),
                               static_cast<unsigned>(p.dimension), p.scale});
    symbols.push_back(std::move(symbol));
  }
  return symbols;
}

/// ggml-symbolize-shapes on the split with `symbols`: whether every extent
/// follows from them (fails as the pass does), or, inferring, which of them
/// are one size. `symbolized`, when given, takes the module it derived.
Inferred symbolize(const capture::CapturedGraph &graph,
                   std::vector<hip::ggml::emit::CallerSymbol> symbols,
                   bool infer, std::string *symbolized = nullptr) {
  hip::ggml::emit::Options options;
  options.callerSymbols = std::move(symbols);
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::ggml::GgmlDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();
  std::string diagnostics;
  mlir::ScopedDiagnosticHandler handler(&context, [&](mlir::Diagnostic &d) {
    if (d.getSeverity() == mlir::DiagnosticSeverity::Error &&
        diagnostics.empty())
      diagnostics = d.str();
    return mlir::success();
  });
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(
          hip::ggml::emit::serializeModule(graph, options), &context);
  if (!module)
    fail("cannot parse the emitted module");
  if (infer)
    (*module)->setAttr("ggml.infer_symbols", mlir::UnitAttr::get(&context));
  mlir::PassManager manager(&context);
  manager.addPass(mlir::ggml::createGgmlSymbolizeShapesPass());
  if (mlir::failed(manager.run(*module)))
    fail("the extents do not follow: ", diagnostics);
  if (symbolized != nullptr) {
    llvm::raw_string_ostream stream(*symbolized);
    module->print(stream);
  }
  Inferred inferred;
  if (auto classes =
          (*module)->getAttrOfType<mlir::DictionaryAttr>("ggml.inferred"))
    for (mlir::NamedAttribute entry : classes) {
      auto root = llvm::dyn_cast<mlir::StringAttr>(entry.getValue());
      inferred.classes[entry.getName().str()] =
          root ? std::optional<std::string>(root.str()) : std::nullopt;
    }
  if (auto products = (*module)->getAttrOfType<mlir::DictionaryAttr>(
          "ggml.inferred_products"))
    for (mlir::NamedAttribute entry : products)
      if (auto factors = llvm::dyn_cast<mlir::ArrayAttr>(entry.getValue());
          factors && factors.size() == 2)
        inferred.products[entry.getName().str()] = {
            llvm::cast<mlir::StringAttr>(factors[0]).str(),
            llvm::cast<mlir::StringAttr>(factors[1]).str()};
  if (auto scales = (*module)->getAttrOfType<mlir::DictionaryAttr>(
          "ggml.inferred_scales"))
    for (mlir::NamedAttribute entry : scales)
      if (auto scale = llvm::dyn_cast<mlir::IntegerAttr>(entry.getValue()))
        inferred.scales[entry.getName().str()] = scale.getInt();
  if (auto scales = (*module)->getAttrOfType<mlir::DictionaryAttr>(
          "ggml.inferred_product_scales"))
    for (mlir::NamedAttribute entry : scales)
      if (auto scale = llvm::dyn_cast<mlir::IntegerAttr>(entry.getValue()))
        inferred.productScales[entry.getName().str()] = scale.getInt();
  if (auto ranges = (*module)->getAttrOfType<mlir::DictionaryAttr>(
          "ggml.inferred_bounds"))
    for (mlir::NamedAttribute entry : ranges)
      if (auto range =
              llvm::dyn_cast<mlir::DenseI64ArrayAttr>(entry.getValue());
          range && range.size() == 2)
        inferred.bounds[entry.getName().str()] = {range[0], range[1]};
  return inferred;
}

/// The model's memory: weights, and the caches the split reads or writes.
std::vector<bool> modelMemory(const capture::SplitDescription &description) {
  std::vector<bool> isModelMemory = capture::caches(description);
  for (size_t i = 0; i < description.tensors.size(); ++i)
    isModelMemory[i] = isModelMemory[i] || description.tensors[i].weight ||
                       description.tensors[i].cache;
  return isModelMemory;
}

/// The symbols of a split (SplitCompiler.h). Empty when no extent is free:
/// compiled for its sizes.
capture::SymbolSpec deriveSymbols(const capture::SplitDescription &description,
                                  const capture::CapturedGraph &graph,
                                  std::string &symbolized) {
  const std::vector<bool> isModelMemory = modelMemory(description);
  // Only what the capture holds: a tensor it left out is no value to place
  // a guess on.
  std::vector<Seed> guesses;
  std::map<std::string, int64_t> guessBounds;
  std::set<int32_t> captured;
  for (const capture::Value &value : graph.values)
    captured.insert(static_cast<int32_t>(describedIndex(value)));
  for (int32_t t : captured) {
    const capture::SplitDescription::Tensor &x =
        description.tensors[static_cast<size_t>(t)];
    if (x.op != "NONE" || isModelMemory[static_cast<size_t>(t)])
      continue;
    // An extent of one is one - a broadcast, or the one row a decode step
    // has, the two alike in a capture - except an index list's: rows,
    // positions, cells, which count whatever they count and never broadcast
    // (the one row of logits a prompt asks for).
    const std::optional<std::string> type = hip::ggml::typeName(x.type);
    const bool indices = type && (*type == "i32" || *type == "i64");
    for (int d = 0; d < 4; ++d)
      if (x.ne[static_cast<size_t>(d)] > 1 ||
          (indices && d == 0 && x.ne[0] == 1)) {
        guesses.push_back({t, d, "g" + std::to_string(guesses.size())});
        guessBounds[guesses.back().symbol] = kUnbounded;
      }
  }
  if (guesses.empty())
    return {};
  const Inferred inferred =
      symbolize(graph, callerSymbols(guesses, guessBounds, /*products=*/false),
                /*infer=*/true);

  // Each class a symbol, s0, s1, ... in the order they are read - but a
  // class that is the product of two others, which is their product symbol.
  std::map<std::string, std::string> names;
  std::vector<Seed> seeds;
  std::vector<Seed> productSeeds;
  std::map<std::string, int64_t> maxima;
  std::map<std::string, int64_t> minima;
  // A guess's class; a class no guess is (a quotient's) is its own.
  const auto rootOf =
      [&](const std::string &guess) -> std::optional<std::string> {
    auto found = inferred.classes.find(guess);
    if (found == inferred.classes.end())
      return guess;
    return found->second;
  };
  const auto isProduct = [&](const std::string &root) {
    auto product = inferred.products.find(root);
    return product != inferred.products.end() &&
           rootOf(product->second.first) && rootOf(product->second.second) &&
           !inferred.products.count(*rootOf(product->second.first)) &&
           !inferred.products.count(*rootOf(product->second.second));
  };
  for (const Seed &guess : guesses) {
    auto found = inferred.classes.find(guess.symbol);
    if (found == inferred.classes.end() || !found->second)
      continue;
    const std::string &root = *found->second;
    if (isProduct(root)) {
      auto scale = inferred.productScales.find(root);
      productSeeds.push_back(
          {guess.tensor, guess.dimension, root,
           scale == inferred.productScales.end() ? 1 : scale->second});
      continue;
    }
    auto [name, inserted] = names.emplace(root, "");
    if (inserted) {
      name->second = "s" + std::to_string(names.size() - 1);
      int64_t minimum = 1, maximum = kUnbounded;
      if (auto range = inferred.bounds.find(root);
          range != inferred.bounds.end()) {
        minimum = std::max(minimum, range->second.first);
        maximum = std::min(maximum, range->second.second);
      }
      minima[name->second] = minimum;
      maxima[name->second] = maximum;
    }
    auto scale = inferred.scales.find(guess.symbol);
    seeds.push_back({guess.tensor, guess.dimension, name->second,
                     scale == inferred.scales.end() ? 1 : scale->second});
  }
  // A product class's places carry its factors' product symbol, named as
  // callerSymbols names it: the factors in the order of their names.
  for (Seed &seed : productSeeds) {
    const auto &[a, b] = inferred.products.at(seed.symbol);
    auto first = names.find(*rootOf(a)), second = names.find(*rootOf(b));
    if (first == names.end() || second == names.end())
      return {};
    std::string x = first->second, y = second->second;
    if (y < x)
      std::swap(x, y);
    seed.symbol = x + "_" + y;
  }
  if (seeds.empty())
    return {};

  std::map<std::string, capture::SymbolSpec::Symbol> symbols;
  for (const Seed &seed : seeds) {
    capture::SymbolSpec::Symbol &symbol = symbols[seed.symbol];
    symbol.name = seed.symbol;
    symbol.minimum = minima.at(seed.symbol);
    symbol.maximum = maxima.at(seed.symbol);
    symbol.places.push_back({seed.tensor, seed.dimension, seed.scale});
  }
  capture::SymbolSpec spec;
  for (auto &[name, symbol] : symbols)
    spec.symbols.push_back(std::move(symbol));
  const size_t count = spec.symbols.size();
  for (size_t a = 0; a < count; ++a)
    for (size_t b = a + 1; b < count; ++b) {
      capture::SymbolSpec::Symbol product;
      product.name = spec.symbols[a].name + "_" + spec.symbols[b].name;
      product.maximum = spec.symbols[a].maximum * spec.symbols[b].maximum;
      product.product = {spec.symbols[a].name, spec.symbols[b].name};
      for (const Seed &seed : productSeeds)
        if (seed.symbol == product.name)
          product.places.push_back({seed.tensor, seed.dimension, seed.scale});
      spec.symbols.push_back(std::move(product));
    }
  // As the code is compiled, whose compile takes the module derived here:
  // what does not follow from them is compiled for its sizes.
  symbolize(graph, callerSymbolsOf(spec), /*infer=*/false, &symbolized);
  return spec;
}

} // namespace

namespace hip::ggml::capture {

std::unique_ptr<SplitCapture> captureSplit(const SplitNodes &split,
                                           const SplitTensors &tensors,
                                           const SymbolSpec *symbols) {
  auto result = std::make_unique<SplitCapture>();
  if (split.nodes.empty())
    fail("the split computes nothing");
  result->description = describeSplit(split, tensors);
  // What the code computes: the nodes it hands out (as described: not a view
  // of storage outside the split) and what they read. A view nothing of it
  // reads is not captured - its extents (a cache window's length) would be
  // numbers the code is compiled for, to no use.
  std::unordered_map<const hip::ggml::Tensor *, size_t> indexOf;
  for (size_t i = 0; i < result->description.originals.size(); ++i)
    indexOf.emplace(result->description.originals[i], i);
  std::vector<const hip::ggml::Tensor *> nodes;
  std::vector<bool> exported;
  std::unordered_set<const hip::ggml::Tensor *> read;
  for (size_t i = split.nodes.size(); i-- > 0;) {
    const hip::ggml::Tensor *node = split.nodes[i];
    const bool output = result->description.tensors[indexOf.at(node)].output;
    const bool view = hip::ggml::isView(*node);
    if (view && !output && read.count(node) == 0)
      continue;
    nodes.push_back(node);
    exported.push_back(output);
    for (const hip::ggml::Tensor *source : node->src)
      if (source != nullptr)
        read.insert(source);
    if (node->viewSrc != nullptr)
      read.insert(node->viewSrc);
  }
  std::reverse(nodes.begin(), nodes.end());
  std::reverse(exported.begin(), exported.end());
  std::unordered_map<const hip::ggml::Tensor *, int64_t> ids;
  CapturedGraph graph =
      observeSplit(nodes, exported, tensors.weights, "split", &ids);
  if (!graph.untypedNodes.empty())
    fail("the split holds an operation the capture has no semantics for: ",
         graph.untypedNodes.front().operation);
  nameValues(graph, result->description, ids);
  if (symbols == nullptr) {
    try {
      result->symbols =
          deriveSymbols(result->description, graph, result->symbolized);
    } catch (const std::exception &error) {
      // Not derivable at these sizes: compiled for them.
      result->symbols = {};
      result->symbolized.clear();
      result->symbolsError = error.what();
    }
  } else {
    result->symbols = *symbols;
  }
  result->description.originals.clear();
  result->graph = std::move(graph);
  return result;
}

void compileSplit(const SplitCapture &captured,
                  const std::string &directoryName, bool dump,
                  bool q40MatmulNbits) {
  const fs::path directory(directoryName);
  fs::create_directories(directory);

  // The module, its extents derived: what the compiler takes, and what the
  // bindings and shapes are read from. The capture derived it already when it
  // derived the symbols.
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::ggml::GgmlDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();
  std::string text = captured.symbolized;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  if (!text.empty()) {
    module = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
    if (!module)
      fail("cannot parse the derived module");
  } else {
    hip::ggml::emit::Options emitOptions;
    emitOptions.callerSymbols = callerSymbolsOf(captured.symbols);
    module = mlir::parseSourceString<mlir::ModuleOp>(
        hip::ggml::emit::serializeModule(captured.graph, emitOptions),
        &context);
    if (!module)
      fail("cannot parse the emitted module");
    mlir::PassManager manager(&context);
    manager.addPass(mlir::ggml::createGgmlSymbolizeShapesPass());
    if (mlir::failed(manager.run(*module)))
      fail("the compiler cannot derive the split's extents");
    llvm::raw_string_ostream stream(text);
    module->print(stream);
  }
  if (q40MatmulNbits) {
    (*module)->setAttr(HIP_GGML_Q40_MATMUL_NBITS_ATTR,
                       mlir::UnitAttr::get(&context));
    text.clear();
    llvm::raw_string_ostream stream(text);
    module->print(stream);
  }
  const fs::path source = directory / "model.ggml.mlir";
  if (dump && !writeText(source, text))
    throw std::runtime_error("cannot write " + source.string());

  // hip-ep's compiler, in this process: LLVM bitcode, its constants in
  // constants.bin beside it.
  mlir::hip::CompilationOptionsT options;
  // A split's code is one function of thousands of calls, which
  // CalledValuePropagation takes most of the optimization's time over.
  options.skip_called_value_propagation = true;
  mlir::hip::DiskFileSystem files(directory.string().c_str());
  hip::compiler::CompilerDriver driver;
  driver.setFileSystem(&files);
  std::string compileError;
  if (!driver.compile(text, (directory / "model.bc").string(), options,
                      compileError)) {
    // The compiler fails alike where it cannot write model.bc or
    // constants.bin: a disk that no longer takes the module again failed it.
    if (!writeText(source, text))
      throw std::runtime_error("cannot write the code in " +
                               directory.string() + ": " + compileError);
    fail("the HIP compiler refused the module",
         compileError.empty() ? std::string() : ": " + compileError);
  }

  const llvm::json::Value info =
      llvm::json::Object{{"bindings", bindings(captured.graph, *module)},
                         {"shapes", shapes(*module, captured.description)},
                         {"symbols", toJson(captured.symbols)}};
  embedInfo(directory / "model.bc", info);
  if (dump) {
    write(directory / "info.json", info, /*pretty=*/true);
    write(directory / "split.json", toJson(captured.description));
  } else {
    // The compiler writes the constants' manifest beside constants.bin; the
    // code reads constants.bin alone.
    std::error_code ignored;
    fs::remove(directory / "model.constants.json", ignored);
  }
}

} // namespace hip::ggml::capture
