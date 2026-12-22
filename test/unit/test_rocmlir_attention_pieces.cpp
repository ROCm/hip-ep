/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// An attention that arrives as separate ops, from the fusion to the embedded
// binary, compiled for gfx1151 without a GPU. For each form the test checks
// the description of the region (describeRockAttention), that the kernel
// reaches rocMLIR as one rock.attention with the expected native attributes
// and body inputs, that it compiles, and that a rejected kernel puts the
// ops of the graph back exactly. The forms the description refuses are
// checked against the rule they break.

#include "attention_pieces_graphs.h"
#include "rocmlir_attention_test.h"

#include "hip/Compiler/RocMlir/RocMlirKernelCompiler.h"
#include "hip/Conversion/HipToTosa/HipToTosaLegality.h"
#include "hip/InitAllPasses.h"

#include "mlir/Dialect/Rock/utility/tosaUtils.h"

#include <cmath>
#include <map>
#include <optional>
#include <tuple>

namespace {

using mlir::hip::AttentionDesc;

struct Graph {
  const char *name;
  const char *text;
  /// What the description holds.
  float scale = 1.0f;
  /// The scalar behind the tensor scale.
  float scaleAfter = 1.0f;
  unsigned scoreTerms = 0;
  bool scoreScale = false;
  bool causal = false;
  /// The fill value of the one score term that is a selection by flags (a
  /// hip.where with run-time flags), and whether a set flag takes it.
  std::optional<float> fill;
  bool fillWhereSet = false;
  /// The number of such terms; the fill value above is that of the last.
  unsigned fills = 1;
  bool keyColumns = true;
  /// The kernels of the fusion, the attention kernel included.
  int kernels = 1;
  /// The inputs of the pre-softmax body besides the scores.
  unsigned bodyInputs = 0;
};

Graph graph(const char *name, const char *text) { return {name, text}; }

std::vector<Graph> supportedGraphs() {
  std::vector<Graph> graphs;
  auto add = [&](const char *name, const char *text) -> Graph & {
    graphs.push_back(graph(name, text));
    return graphs.back();
  };
  add("plain f16", kPlain);
  add("plain f32", kF32);
  add("plain bf16", kBf16);
  add("rank 3", kRank3);
  add("K as rows", kKRows).keyColumns = false;
  add("scale by a product", kScaleMul).scale = 0.353516f;
  add("scale by a division", kScaleDiv).scale = 1.0f / 2.828125f;
  add("scale by a reciprocal", kScaleReciprocal).scale = 0.125f;
  add("scale in two steps the same way", kScaleChain).scale = 0.125f;
  // 0.5945313 as f16, on Q and on K.
  add("scale on Q and K", kScaleQk).scale = 0.5947266f * 0.5947266f;
  // The scale stays on Q, outside the region, as a prologue of the kernel.
  add("scale that enlarges Q", kScaleQEnlarges);
  {
    Graph &perHead = add("scale for each head", kScalePerHead);
    perHead.scoreScale = true;
    perHead.bodyInputs = 1;
  }
  {
    // A scalar behind the tensor scale stays behind it, whichever way it
    // moves the scores.
    for (auto [name, text, scalar] :
         {std::tuple{"scale for each head, then a scalar that shrinks",
                     kScalePerHeadThenShrink, 0.5f},
          std::tuple{"scale for each head, then a scalar that enlarges",
                     kScalePerHeadThenEnlarge, 2.0f}}) {
      Graph &scaled = add(name, text);
      scaled.scaleAfter = scalar;
      scaled.scoreScale = true;
      scaled.bodyInputs = 1;
    }
  }
  {
    Graph &terms = add("position bias and mask", kTerms);
    terms.scale = 0.353516f;
    terms.scoreTerms = terms.bodyInputs = 2;
  }
  {
    Graph &twice = add("one mask added twice", kTermTwice);
    twice.scoreTerms = twice.bodyInputs = 2;
  }
  {
    Graph &window = add("window mask on a 5-D view", kTermWindow);
    window.scoreTerms = window.bodyInputs = 1;
  }
  {
    Graph &decomposed = add("decomposed position bias", kTermDecomposed);
    decomposed.scoreTerms = decomposed.bodyInputs = 2;
  }
  {
    Graph &causal = add("causal mask added", kCausalAdd);
    causal.scale = 0.353516f;
    causal.causal = true;
  }
  add("causal mask selected", kCausalWhere).causal = true;
  add("causal mask selected, inverted", kCausalWhereUpper).causal = true;
  {
    Graph &weak = add("triangle of a weak fill", kCausalWeakFill);
    weak.scoreTerms = weak.bodyInputs = 1;
  }
  {
    // Run-time flags are a selection with any fill value the softmax reads:
    // -inf, a value that does not mask, the lowest value, and flags for
    // each head.
    for (auto [name, text, fill] :
         {std::tuple{"key flags", kFlagsKey, -INFINITY},
          std::tuple{"key flags, weak fill value", kFlagsWeakFill, -100.0f},
          std::tuple{"key flags, lowest fill value", kFlagsFiniteFill,
                     -65504.0f},
          std::tuple{"flags for each head", kFlagsPerHead, -INFINITY}}) {
      Graph &flags = add(name, text);
      flags.fill = fill;
      flags.fillWhereSet = true;
      flags.scoreTerms = flags.bodyInputs = 1;
    }
  }
  {
    // The causal mask is the kernel's also next to the flags, with any
    // masking fill.
    for (auto [name, text] :
         {std::pair{"causal mask and key flags, -inf fills", kCausalFlags},
          std::pair{"causal mask with a finite fill and key flags",
                    kCausalFiniteFillFlags}}) {
      Graph &both = add(name, text);
      both.causal = true;
      both.fill = -INFINITY;
      both.fillWhereSet = true;
      both.scoreTerms = both.bodyInputs = 1;
    }
  }
  {
    // A constant triangle with a fill value that masks is the causal mask
    // of the kernel. Where that is not the graph, the triangle is an input
    // that the region reads as flags: with a fill value that does not mask,
    // and in front of flags that give a key behind the query a score again.
    Graph &weak =
        add("triangle selected with a weak fill value", kCausalWhereWeakFill);
    weak.fill = -100.0f;
    weak.scoreTerms = weak.bodyInputs = 1;
    Graph &unmasked = add("causal mask, then flags with a weak fill value",
                          kCausalThenWeakFlags);
    unmasked.fill = 0.0f;
    unmasked.fillWhereSet = true;
    unmasked.fills = 2;
    unmasked.scoreTerms = unmasked.bodyInputs = 2;
  }
  {
    Graph &viewed = add("key flags behind a reshape", kFlagsKeyViewed);
    viewed.fill = -INFINITY;
    viewed.fillWhereSet = true;
    viewed.scoreTerms = viewed.bodyInputs = 1;
    Graph &flags = add("query and key flags", kFlagsQueryKey);
    flags.fill = -INFINITY;
    flags.scoreTerms = flags.bodyInputs = 1;
  }
  {
    Graph &added = add("mask of a hip.where, added", kWhereAdded);
    added.scoreTerms = added.bodyInputs = 1;
  }
  {
    Graph &casts = add("f32 softmax between casts", kCastPair);
    casts.scale = 0.353516f;
    casts.scoreTerms = casts.bodyInputs = 1;
  }
  add("heads folded into the batch", kHeadsFolded);
  {
    Graph &neighbours = add("projection, views and residual", kNeighbours);
    neighbours.scale = 0.353516f;
    neighbours.scoreTerms = neighbours.bodyInputs = 1;
    neighbours.kernels = 2;
  }
  return graphs;
}

struct Refusal {
  const char *name;
  const char *text;
  const char *reasonPart;
  /// The pass takes the graph in another reading: the refused one is the
  /// reading with every op inside the region.
  bool otherReading = false;
};

const Refusal kRefusals[] = {
    {"rank 5", kRank5, "rank 3 or 4"},
    {"Q transposed", kQTransposed, "transposes Q"},
    {"probabilities transposed", kProbabilitiesTransposed,
     "second product transposes"},
    {"scale 0", kScaleZero, "0 or not finite"},
    {"scale after a term", kScaleAfterTerm, "scaled after"},
    {"scale that enlarges Q, in the region", kScaleQEnlarges,
     "stays in front of the product", /*otherReading=*/true},
    {"scales that go down and up", kScaleDownUp, "go up and down"},
    {"multiplied mask", kMaskMultiplied, "scaled after"},
    {"term that broadcasts the scores", kTermGrows, "changes their shape"},
    {"constant term in the region", kCausalWeakFill, "not a causal mask",
     /*otherReading=*/true},
    {"+inf fill value with run-time flags", kFlagsPositiveFill, "NaN or +inf"},
    {"weak fill value of a constant triangle", kCausalWhereWeakFill,
     "does not fill with a value that masks", /*otherReading=*/true},
    {"weak fill value behind a causal mask", kCausalThenWeakFlags,
     "gives a key behind the query a score again", /*otherReading=*/true},
    {"cast without the cast back", kCastUnpaired, "come as a pair"},
    {"narrowing cast", kCastNarrowing, "not the one cast"},
    {"op on the probabilities", kProbabilitiesOp, "op on the probabilities"},
    {"softmax over the queries", kSoftmaxOtherAxis, "op on the probabilities"},
    {"softmax over half a row", kSoftmaxRegrouped, "over the keys"},
    {"rows regrouped", kRowsRegrouped, "one row for each query"},
    {"K shared by the batch", kKShared, "same batch dimensions"},
    {"V shared by the batch", kVShared, "same batch dimensions"},
};

mlir::hip::RocMlirAttentionOp findRegion(mlir::Operation *root) {
  mlir::hip::RocMlirAttentionOp found;
  root->walk([&](mlir::hip::RocMlirAttentionOp region) { found = region; });
  return found;
}

/// Wraps every op of main_graph in one hip.rocmlir_attention, whatever the
/// ops are: the description must refuse what is not an attention.
mlir::hip::RocMlirAttentionOp wrapAll(mlir::ModuleOp module) {
  auto main = module.lookupSymbol<mlir::func::FuncOp>("main_graph");
  mlir::Block &block = main.getBody().front();
  mlir::Operation *ret = block.getTerminator();
  mlir::Value result = ret->getOperand(0);
  llvm::SmallVector<mlir::Value> inputs(llvm::drop_begin(block.getArguments()));
  mlir::OpBuilder builder(ret);
  auto region = mlir::hip::RocMlirAttentionOp::create(
      builder, ret->getLoc(), result.getType(), block.getArgument(0), inputs);
  mlir::Block *body = &region.getBody().emplaceBlock();
  for (mlir::BlockArgument argument : block.getArguments())
    body->addArgument(argument.getType(), argument.getLoc());
  for (mlir::Operation &op : llvm::make_early_inc_range(block))
    if (&op != ret && &op != region.getOperation())
      op.moveBefore(body, body->end());
  for (auto [outer, inner] :
       llvm::zip(block.getArguments(), body->getArguments()))
    outer.replaceUsesWithIf(inner, [&](mlir::OpOperand &use) {
      return use.getOwner()->getBlock() == body;
    });
  mlir::OpBuilder inBody = mlir::OpBuilder::atBlockEnd(body);
  mlir::hip::YieldOp::create(inBody, ret->getLoc(), mlir::ValueRange{result});
  ret->setOperand(0, region.getResult());
  return region;
}

mlir::func::FuncOp attentionKernel(mlir::ModuleOp module) {
  for (auto func : module.getOps<mlir::func::FuncOp>())
    if (func->hasAttr("rock.kernel") && findRegion(func))
      return func;
  return nullptr;
}

bool isAttentionKernel(llvm::StringRef name) {
  return name.contains("attention");
}

/// The op names of `root` with their counts, without the bookkeeping ops
/// that the fusion makes and drops around a kernel.
std::map<std::string, int> opCounts(mlir::Operation *root) {
  std::map<std::string, int> counts;
  root->walk([&](mlir::Operation *op) {
    llvm::StringRef name = op->getName().getStringRef();
    if (op != root && name.starts_with("hip.") && name != "hip.rocmlir" &&
        name != "hip.rocmlir_attention" && name != "hip.yield")
      ++counts[name.str()];
  });
  return counts;
}

void testDescription(mlir::MLIRContext &context, const Graph &graph) {
  const std::string name = graph.name;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(graph.text, &context);
  mlir::PassManager pm(&context);
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::hip::createFuseRocMlirAttentionPass());
  mlir::hip::RocMlirAttentionOp region;
  if (module && mlir::succeeded(pm.run(*module)))
    region = findRegion(module->getOperation());
  check(static_cast<bool>(region), name + ": the pass wraps the ops");
  if (!region)
    return;
  std::string reason;
  mlir::FailureOr<AttentionDesc> desc =
      mlir::hip::describeRockAttention(region, &reason);
  check(mlir::succeeded(desc), name + ": described " + reason);
  if (mlir::failed(desc))
    return;
  check(desc->queryLayout == AttentionDesc::Layout::BNSH &&
            desc->kvLayout == AttentionDesc::Layout::BNSH &&
            desc->keyColumns == graph.keyColumns &&
            desc->packing == AttentionDesc::Packing::Separate,
        name + ": heads-major layouts");
  check(std::fabs(desc->scale - graph.scale) < 1e-5f &&
            desc->scoreScaleAfter == graph.scaleAfter,
        name + ": scale");
  check(desc->scoreTerms.size() == graph.scoreTerms &&
            static_cast<bool>(desc->scoreScale.value) == graph.scoreScale,
        name + ": score terms and tensor scale");
  // A hip.where with run-time flags is a term with its fill value, never the
  // key padding mask of the operation, which is added.
  llvm::SmallVector<AttentionDesc::ScoreInput, 1> fills;
  for (const AttentionDesc::ScoreInput &term : desc->scoreTerms)
    if (term.fill)
      fills.push_back(term);
  check(desc->causal == graph.causal &&
            desc->keyPadding == AttentionDesc::KeyPadding::None &&
            !desc->keyPaddingMask &&
            fills.size() == (graph.fill ? graph.fills : 0u) &&
            (!graph.fill || (*fills.back().fill == *graph.fill &&
                             fills.back().fillWhereSet == graph.fillWhereSet)),
        name + ": causal and the selection by flags");
  // Every value of the description is an operand of the region.
  llvm::SmallVector<mlir::Value> values = {desc->query, desc->key, desc->value};
  if (desc->scoreScale.value)
    values.push_back(desc->scoreScale.value);
  for (const AttentionDesc::ScoreInput &term : desc->scoreTerms)
    values.push_back(term.value);
  check(llvm::all_of(values,
                     [&](mlir::Value value) {
                       return llvm::is_contained(region.getInputs(), value);
                     }),
        name + ": the description names operands of the region");
  check(desc->seqKV() == desc->seqNew && !desc->projectionBias &&
            !desc->pastKey && !desc->wantsPresent && !desc->wantsQK,
        name + ": no cache, no projection bias, one result");
}

void testRefusal(mlir::MLIRContext &context, const Refusal &refusal) {
  const std::string name = std::string("refused: ") + refusal.name;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(refusal.text, &context);
  if (!module) {
    check(false, name + ": the graph parses");
    return;
  }
  // The pass leaves the ops as they are.
  mlir::OwningOpRef<mlir::ModuleOp> passed = module->clone();
  mlir::PassManager pm(&context);
  pm.addNestedPass<mlir::func::FuncOp>(
      mlir::hip::createFuseRocMlirAttentionPass());
  std::string before = printGraph(*passed);
  if (!refusal.otherReading)
    check(mlir::succeeded(pm.run(*passed)) &&
              !findRegion(passed->getOperation()) &&
              printGraph(*passed) == before,
          name + ": the pass leaves the graph unchanged");
  // The description names the rule.
  std::string reason;
  bool described = mlir::succeeded(
      mlir::hip::describeRockAttention(wrapAll(*module), &reason));
  check(!described && llvm::StringRef(reason).contains(refusal.reasonPart),
        name + ": reason \"" + reason + "\" names \"" + refusal.reasonPart +
            "\"");
}

void testKernel(mlir::MLIRContext &context, const Graph &graph) {
  const std::string name = graph.name;
  mlir::OwningOpRef<mlir::ModuleOp> original =
      mlir::parseSourceString<mlir::ModuleOp>(graph.text, &context);
  mlir::OwningOpRef<mlir::ModuleOp> off =
      fuse(context, graph.text, /*attention=*/false);
  mlir::OwningOpRef<mlir::ModuleOp> fused =
      fuse(context, graph.text, /*attention=*/true);
  if (!original || !off || !fused) {
    check(false, name + ": the graph parses and the fusion runs");
    return;
  }
  // The switch: off, the products are matmul kernels and the softmax stays in
  // main_graph, as without this fusion.
  auto offMain = off->lookupSymbol<mlir::func::FuncOp>("main_graph");
  check(countOps(offMain, "hip.miopen.softmax") == 1 &&
            !findRegion(off->getOperation()),
        name + ": attention=false keeps the softmax in main_graph");

  auto main = fused->lookupSymbol<mlir::func::FuncOp>("main_graph");
  mlir::func::FuncOp kernel = attentionKernel(*fused);
  Counts outlined = count(*fused);
  check(kernel && outlined.kernels == graph.kernels &&
            outlined.dispatches == graph.kernels &&
            countOps(main, "hip.miopen.softmax") == 0 &&
            countOps(main, "hip.matmul") == 0 && !findRegion(main),
        name + ": the fusion outlines the attention into a kernel");
  if (!kernel)
    return;
  const std::string kernelName = kernel.getSymName().str();
  check(isAttentionKernel(kernelName), name + ": the kernel is named for it");

  {
    mlir::OwningOpRef<mlir::ModuleOp> module = fused->clone();
    mlir::OwningOpRef<mlir::ModuleOp> kernels =
        mlir::hip::takeRocMlirKernelsAsTosaModule(*module, "gfx1151");
    mlir::OwningOpRef<mlir::ModuleOp> single =
        kernels ? mlir::hip::takeRocMlirKernelModule(*kernels, kernelName)
                : nullptr;
    check(single && isTosaAttentionKernel(single->getOperation()),
          name + ": convert-hip-to-tosa leaves TOSA and one attention op");
    mlir::hip::CompiledKernel highLevel;
    bool ok = single &&
              mlir::hip::runRocMlirOnKernel(
                  *single, "gfx1151", /*stopAfterHighLevel=*/true, highLevel);
    check(ok, name + ": the kernel passes the rocMLIR high-level pipeline");
    if (ok) {
      llvm::StringRef ir = highLevel.highLevelMlir;
      check(countOps(single->getOperation(), "rock.attention") == 1 &&
                countOps(single->getOperation(), "rock.gemm") == 0 &&
                ir.count("hip.") == 0 && ir.count("tosa.") == 0,
            name + ": the kernel is one rock.attention and no hip or tosa op");
      check(ir.contains("softmaxType = f32"), name + ": f32 scores");
      check(ir.contains("causal") == graph.causal,
            name + ": the causal attribute");
      unsigned bodyInputs = 0;
      size_t at = ir.find("otherIns(");
      if (at != llvm::StringRef::npos)
        bodyInputs = ir.substr(at).split(':').first.count('%');
      check(bodyInputs == graph.bodyInputs,
            name + ": the inputs of the pre-softmax body");
    }
  }

  llvm::SmallVector<std::string> reasons;
  auto onHipPath = [&](llvm::StringRef name, llvm::StringRef reason) {
    reasons.push_back((name + ": " + reason).str());
  };
  mlir::hip::RocMlirEmbedOptions options;
  options.arch = "gfx1151";
  options.onHipPath = onHipPath;

  {
    mlir::OwningOpRef<mlir::ModuleOp> module = fused->clone();
    check(mlir::succeeded(
              mlir::hip::compileAndEmbedRocMlirKernels(*module, options)),
          name + ": the attention kernel compiles");
    Counts counts = count(*module);
    check(counts.dispatches == graph.kernels &&
              counts.dispatchesWithBinary == graph.kernels && reasons.empty(),
          name + ": every dispatch carries a binary and nothing ran as hip "
                 "ops");
  }

  auto compileOne = [](mlir::ModuleOp single, llvm::StringRef name,
                       mlir::hip::CompiledKernel &out) {
    return !isAttentionKernel(name) &&
           mlir::hip::compileRocMlirDefaultPerfConfig(single, "gfx1151", out);
  };
  auto queueOne = [](mlir::ModuleOp single, llvm::StringRef name,
                     mlir::hip::CompiledKernel &out) {
    return isAttentionKernel(name) ||
           mlir::hip::compileRocMlirDefaultPerfConfig(single, "gfx1151", out);
  };
  auto finish = [](llvm::StringMap<mlir::hip::CompiledKernel> &) {
    return true;
  };
  struct Rejection {
    const char *stage;
    mlir::hip::RocMlirEmbedOptions options;
  };
  Rejection compileFails{"compile", options};
  compileFails.options.compileOne = compileOne;
  Rejection deferredFails{"deferred compile", options};
  deferredFails.options.compileOne = queueOne;
  deferredFails.options.finishCompiles = finish;

  // The hip ops of the other kernels, which stay outlined.
  std::map<std::string, int> elsewhere;
  for (auto func : fused->getOps<mlir::func::FuncOp>())
    if (func->hasAttr("rock.kernel") && func != kernel)
      for (const auto &[op, number] : opCounts(func))
        elsewhere[op] += number;
  auto originalMain = original->lookupSymbol<mlir::func::FuncOp>("main_graph");

  for (const Rejection &rejection : {compileFails, deferredFails}) {
    const std::string stage = name + ": " + rejection.stage;
    mlir::OwningOpRef<mlir::ModuleOp> module = fused->clone();
    reasons.clear();
    check(mlir::succeeded(mlir::hip::compileAndEmbedRocMlirKernels(
              *module, rejection.options)),
          stage + " fails: the module still compiles");
    Counts counts = count(*module);
    check(counts.kernels == 0 && counts.dispatches == graph.kernels - 1 &&
              counts.dispatchesWithBinary == graph.kernels - 1 &&
              !findRegion(module->getOperation()),
          stage + " fails: the other kernels keep their binaries and no "
                  "region is left");
    auto restoredMain = module->lookupSymbol<mlir::func::FuncOp>("main_graph");
    if (graph.kernels == 1) {
      // main_graph computes its result with the ops of the graph before the
      // fusion, op by op.
      check(printGraph(*module) == printGraph(*original),
            stage + " fails: main_graph is the graph before the fusion");
    } else {
      // The ops of the attention kernel are back; the ops of the other
      // kernels stay outlined.
      std::map<std::string, int> restored = opCounts(restoredMain);
      for (const auto &[op, number] : elsewhere)
        restored[op] += number;
      check(restored == opCounts(originalMain),
            stage + " fails: every op of the kernel is back in main_graph");
    }
    check(reasons.size() == 1 && isAttentionKernel(reasons[0]) &&
              llvm::StringRef(reasons[0])
                  .ends_with(std::string(": ") + rejection.stage),
          stage + " fails: reported with the kernel and the stage");

    mlir::hip::RocMlirEmbedOptions strictRejection = rejection.options;
    strictRejection.strict = true;
    mlir::OwningOpRef<mlir::ModuleOp> strictModule = fused->clone();
    mlir::ScopedDiagnosticHandler quiet(
        &context, [](mlir::Diagnostic &) { return mlir::success(); });
    check(mlir::failed(mlir::hip::compileAndEmbedRocMlirKernels(
              *strictModule, strictRejection)),
          stage + " fails, strict: the module fails");
  }
}

/// Two attention kernels whose regions hold copies of one ordered constant
/// fall back at different times: one when its compile fails, the other when
/// its deferred compile fails. In either order main_graph must not end with
/// two constants of one serialization order, which hip-externalize-constants
/// rejects.
void testSharedConstantFallback(mlir::MLIRContext &context) {
  mlir::OwningOpRef<mlir::ModuleOp> fused =
      fuse(context, kTwoSharedScale, /*attention=*/true);
  if (!fused || count(*fused).kernels != 2) {
    check(false, "shared scale: the fusion outlines two attention kernels");
    return;
  }
  for (bool firstFailsAtOnce : {true, false}) {
    const std::string stage =
        std::string("shared scale, the ") +
        (firstFailsAtOnce ? "first" : "second") +
        " compiled kernel fails at once and the other one deferred";
    mlir::OwningOpRef<mlir::ModuleOp> module = fused->clone();
    unsigned seen = 0;
    mlir::hip::RocMlirEmbedOptions options;
    options.arch = "gfx1151";
    // True without a binary queues the kernel; false fails it at once.
    auto compileOne = [&](mlir::ModuleOp, llvm::StringRef,
                          mlir::hip::CompiledKernel &) {
      return (seen++ == 0) != firstFailsAtOnce;
    };
    auto finish = [](llvm::StringMap<mlir::hip::CompiledKernel> &) {
      return true;
    };
    options.compileOne = compileOne;
    options.finishCompiles = finish;
    check(mlir::succeeded(
              mlir::hip::compileAndEmbedRocMlirKernels(*module, options)) &&
              seen == 2,
          stage + ": the module still compiles");
    Counts counts = count(*module);
    auto main = module->lookupSymbol<mlir::func::FuncOp>("main_graph");
    check(counts.kernels == 0 && counts.dispatches == 0 &&
              !findRegion(module->getOperation()) &&
              countOps(main, "hip.miopen.softmax") == 2,
          stage + ": both attentions are back as their ops");
    std::map<int64_t, int> orders;
    module->walk([&](mlir::hip::ConstantOp constant) {
      if (mlir::IntegerAttr order = constant.getSerializationOrderAttr())
        ++orders[order.getInt()];
    });
    check(llvm::all_of(orders,
                       [](const auto &entry) { return entry.second == 1; }),
          stage + ": no two constants share a serialization order");
  }
}

/// isMaskingFill is the rule rocMLIR applies to its own masks.
void testMaskingFill() {
  using llvm::APFloat;
  std::vector<APFloat> values;
  for (double value : {-1.0e30, -65504.0, -10001.0, -10000.0, -9999.0, -9984.0,
                       -100.0, -0.0, 0.0, 1.0e4})
    for (const llvm::fltSemantics *semantics :
         {&APFloat::IEEEhalf(), &APFloat::BFloat(), &APFloat::IEEEsingle()}) {
      APFloat converted(value);
      bool losesInfo = false;
      converted.convert(*semantics, APFloat::rmNearestTiesToEven, &losesInfo);
      values.push_back(converted);
    }
  for (const llvm::fltSemantics *semantics :
       {&APFloat::IEEEhalf(), &APFloat::BFloat(), &APFloat::IEEEsingle()}) {
    values.push_back(APFloat::getInf(*semantics, /*Negative=*/true));
    values.push_back(APFloat::getInf(*semantics, /*Negative=*/false));
    values.push_back(APFloat::getLargest(*semantics, /*Negative=*/true));
  }
  bool agree = true;
  for (const APFloat &value : values)
    agree &= mlir::hip::isMaskingFill(value) ==
             mlir::rock::isMaskingNegInfValue(value);
  check(agree, "isMaskingFill agrees with rocMLIR's masking rule");
}

} // namespace

int main() {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  hip::compiler::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  mlir::hip::registerRocMlirDialects(context);

  testMaskingFill();
  testSharedConstantFallback(context);
  for (const Graph &graph : supportedGraphs()) {
    testDescription(context, graph);
    testKernel(context, graph);
  }
  for (const Refusal &refusal : kRefusals)
    testRefusal(context, refusal);

  if (g_failures) {
    llvm::errs() << g_failures << " check(s) failed\n";
    return 1;
  }
  llvm::outs() << "rocmlir attention pieces passed\n";
  return 0;
}
