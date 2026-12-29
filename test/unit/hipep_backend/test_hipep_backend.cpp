/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- test_hipep_backend.cpp - libhipep_backend without a device --------===//
//
// A split as a ggml backend describes it (hipep_backend.h), built as ggml
// builds its graphs and described as ggml-hip describes it: what the
// library rebuilds of it
// (Graph.h), which extents the split's operations make one size and which the
// model fixes, what a dynamic signature keeps, whether compiled shapes fit a
// split, and which operations it takes.
//===----------------------------------------------------------------------===//

#include "Graph.h"
#include "Ops.h"
#include "ggml_graph_builder.h"

#include "hip/Conversion/GgmlToHip/MulMatProducts.h"
#include "hip/Conversion/GgmlToHip/PackedMatmulAdmission.h"
#include "hip/Conversion/GgmlToHip/Passes.h"
#include "hip/Dialect/Ggml/IR/GgmlDialect.h"
#include "hip/Dialect/Hip/IR/HipDialect.h"
#include "hip/Dialect/Hip/IR/HipKQuant.h"
#include "hip/Dialect/Hip/Transforms/Passes.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Frontend/Ggml/GgmlEmitter.h"
#include "hip/Frontend/Ggml/GgmlTensor.h"
#include "hip/Frontend/Ggml/SplitCompiler.h"
#include "hip/kquant_abi.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/STLExtras.h"

#include "llvm/ADT/StringRef.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace capture = hip::ggml::capture;
using hip::ggml::Tensor;

using namespace hipep_backend_test;

namespace {

int failures = 0;

void check(bool passed, const std::string &what) {
  if (passed)
    return;
  std::printf("  FAILED: %s\n", what.c_str());
  ++failures;
}

/// The symbol whose places include (tensor, dimension), or null.
const capture::SymbolSpec::Symbol *symbolAt(const capture::SymbolSpec &spec,
                                            int32_t tensor, int dimension) {
  for (const capture::SymbolSpec::Symbol &s : spec.symbols)
    for (const capture::SymbolSpec::Place &p : s.places)
      if (p.tensor == tensor && p.dimension == dimension)
        return &s;
  return nullptr;
}

capture::SymbolSpec deriveSymbols(const SplitDescBuilder &builder) {
  hipep_backend::Graph graph(builder.desc());
  return capture::captureSplit(graph.split, graph.tensors, nullptr)->symbols;
}

/// One attention layer as llama.cpp builds it, the way the backend is handed
/// it: its activation a copy the scheduler made of another device's tensor,
/// the cache's window as wide as the mask, the cache written at the step's
/// rows.
struct AttentionLayer : Context {
  std::vector<const Tensor *> nodes;
  AttentionLayer(int64_t tokens, int64_t slots) {
    Tensor *positions = named(tensor(kI32, {tokens}), "inp_pos");
    Tensor *x = named(tensor(kF32, {64, tokens}), "ROCm0#node_1#0");
    Tensor *w = named(tensor(kF32, {64, 64}), "blk.0.attn_q.weight");
    Tensor *q = reshape3d(mulMat(w, x), 16, 4, tokens);
    q = rope(q, positions, 16, 0, 4096, 10000.0f);
    Tensor *cache = named(tensor(kF16, {64, 1024}), "cache_k_l0");
    Tensor *rows = named(tensor(kI64, {tokens}), "self_k_idxs");
    Tensor *written = setRows(cache, x, rows);
    Tensor *k = view3d(cache, 16, 4, slots, 16 * 2, 64 * 2, 0);
    Tensor *mask = named(tensor(kF16, {slots, tokens}), "kq_mask");
    Tensor *out = flashAttn(permute(q, 0, 2, 1, 3), permute(k, 0, 2, 1, 3),
                            permute(k, 0, 2, 1, 3), mask, 0.25f);
    nodes = forward({written, out});
  }
  SplitDescBuilder splitDesc() const {
    return SplitDescBuilder(nodes, {"blk.0.attn_q.weight"}, {"cache_k_l0"});
  }
  int32_t leafIndex(const char *name) const {
    const SplitDescBuilder d = splitDesc();
    for (size_t i = 0; i < d.tensors.size(); ++i)
      if (std::strcmp(d.tensors[i].name, name) == 0 &&
          std::strcmp(d.tensors[i].op, "NONE") == 0)
        return static_cast<int32_t>(i);
    return -1;
  }
  /// The cache's window.
  int32_t cacheWindowIndex() const {
    const SplitDescBuilder d = splitDesc();
    for (size_t i = 0; i < d.tensors.size(); ++i)
      if (std::strcmp(d.tensors[i].op, "VIEW") == 0)
        return static_cast<int32_t>(i);
    return -1;
  }
};

//===----------------------------------------------------------------------===//
// The checks
//===----------------------------------------------------------------------===//

void testAttentionLayerSymbols() {
  const AttentionLayer layer(6, 256);
  const capture::SymbolSpec spec = deriveSymbols(layer.splitDesc());
  const auto *tokens = symbolAt(spec, layer.leafIndex("inp_pos"), 0);
  const auto *slots = symbolAt(spec, layer.leafIndex("kq_mask"), 0);
  check(tokens && slots && tokens != slots,
        "inp_pos and kq_mask carry two symbols");
  if (!tokens || !slots)
    return;
  check(symbolAt(spec, layer.leafIndex("kq_mask"), 1) == tokens,
        "the mask's rows are the queries");
  check(symbolAt(spec, layer.leafIndex("self_k_idxs"), 0) == tokens,
        "a row per token is written");
  check(symbolAt(spec, layer.leafIndex("ROCm0#node_1#0"), 1) == tokens,
        "the copy's rows are the positions RoPE turns");
  check(symbolAt(spec, layer.leafIndex("ROCm0#node_1#0"), 0) == nullptr,
        "a product's shared extent is the weight's");
  check(symbolAt(spec, layer.cacheWindowIndex(), 2) == nullptr,
        "the window's width is derived, not read");
  for (int d = 0; d < 4; ++d) {
    check(symbolAt(spec, layer.leafIndex("blk.0.attn_q.weight"), d) == nullptr,
          "the weight is fixed");
    check(symbolAt(spec, layer.leafIndex("cache_k_l0"), d) == nullptr,
          "the cache is fixed");
  }
  check(slots->maximum == 1024,
        "the mask is as wide as the window, bounded by the cache it is a "
        "window of");
}

void testEqualExtentsAreSeparateSymbols() {
  const AttentionLayer layer(256, 256);
  const capture::SymbolSpec spec = deriveSymbols(layer.splitDesc());
  const auto *tokens = symbolAt(spec, layer.leafIndex("inp_pos"), 0);
  const auto *slots = symbolAt(spec, layer.leafIndex("kq_mask"), 0);
  check(tokens && slots && tokens != slots,
        "256 tokens and 256 slots are two symbols");
  check(symbolAt(spec, layer.leafIndex("ROCm0#node_1#0"), 1) == tokens,
        "the copy's rows are the tokens");
}

void testSingleTokenIsStatic() {
  const AttentionLayer layer(1, 256);
  const capture::SymbolSpec spec = deriveSymbols(layer.splitDesc());
  check(symbolAt(spec, layer.leafIndex("inp_pos"), 0) == nullptr,
        "one token is no symbol");
  const auto *slots = symbolAt(spec, layer.leafIndex("kq_mask"), 0);
  check(slots != nullptr, "the slots still are");
}

/// A split reading a copy the scheduler made of a tensor computed elsewhere:
/// nothing outside the split says what it counts.
void testSchedulerCopyInput() {
  Context c;
  Tensor *copy = c.named(c.tensor(kF32, {64, 7}), "ROCm0#inp_embd_rows#0");
  Tensor *w = c.named(c.tensor(kF32, {64, 32}), "blk.0.ffn.weight");
  const SplitDescBuilder split({c.mulMat(w, copy)}, {"blk.0.ffn.weight"});
  const capture::SymbolSpec spec = deriveSymbols(split);
  const int32_t copyIndex = split.indexOf(copy);
  check(symbolAt(spec, copyIndex, 1) != nullptr,
        "the copy's rows are a symbol");
  check(symbolAt(spec, copyIndex, 0) == nullptr, "its width is the weight's");
}

/// A split that only reshapes what it reads: the reshape says the width is
/// its heads' (a number), the rotation that the positions are its rows.
void testReshapeFixesWidth() {
  Context c;
  Tensor *x = c.named(c.tensor(kF32, {64, 7}), "ROCm0#node_1#0");
  Tensor *positions = c.named(c.tensor(kI32, {7}), "ROCm0#inp_pos#0");
  Tensor *reshaped = c.reshape3d(x, 16, 4, 7);
  Tensor *rotated = c.rope(reshaped, positions, 16, 0, 4096, 10000.0f);
  const SplitDescBuilder split(Context::forward({rotated}), {});
  const capture::SymbolSpec spec = deriveSymbols(split);
  const auto *rows = symbolAt(spec, split.indexOf(x), 1);
  check(rows != nullptr && symbolAt(spec, split.indexOf(positions), 0) == rows,
        "the rows are the positions");
  check(symbolAt(spec, split.indexOf(x), 0) == nullptr,
        "the width is the reshape's heads");
}

/// A split that reads keys another backend rotated ([head width, heads,
/// tokens]) and writes them to the cache as rows ([width * heads, tokens]):
/// the view that merges the two says they multiply to the row's width.
void testMergedViewFixesHeads() {
  Context c;
  Tensor *keys = c.named(c.tensor(kF32, {16, 4, 7}), "Kcur-0");
  Tensor *rows = c.named(c.tensor(kI64, {7}), "ROCm0#attn_inp_k_idxs#0");
  Tensor *cache = c.named(c.tensor(kF16, {64, 256}), "cache_k_l0");
  Tensor *flat = c.view2d(keys, 64, 7, keys->nb[2], 0);
  const SplitDescBuilder split(Context::forward({c.setRows(cache, flat, rows)}),
                               {}, {"cache_k_l0"});
  const capture::SymbolSpec spec = deriveSymbols(split);
  const auto *tokens = symbolAt(spec, split.indexOf(rows), 0);
  check(tokens != nullptr && symbolAt(spec, split.indexOf(keys), 2) == tokens,
        "a row is written per token");
  check(symbolAt(spec, split.indexOf(keys), 0) == nullptr &&
            symbolAt(spec, split.indexOf(keys), 1) == nullptr,
        "the head width and the heads are the row's");
}

/// The split's tensors numbered sources first, as the library describes it;
/// any other numbering is refused.
/// A mixture of experts' router as llama.cpp builds it (build_moe_ffn): the
/// probabilities of `experts`, the `selected` largest of each token's, and
/// those divided by their sum. Only the tokens vary; the experts and how many
/// are selected are the model's.
void testRoutingSymbols() {
  constexpr int64_t experts = 8, selected = 2, tokens = 5;
  Context c;
  Tensor *x = c.named(c.tensor(kF32, {64, tokens}), "ROCm0#attn_out-0#0");
  Tensor *gate =
      c.named(c.tensor(kF32, {64, experts}), "blk.0.ffn_gate_inp.weight");
  Tensor *probs = c.softMax(c.mulMat(gate, x));
  Tensor *sorted = c.argsortDescending(probs);
  Tensor *chosen = c.view2d(sorted, selected, tokens, sorted->nb[1], 0);
  Tensor *weights = c.getRows(c.reshape3d(probs, 1, experts, tokens), chosen);
  Tensor *rows = c.reshape2d(weights, selected, tokens);
  Tensor *normalized = c.div(rows, c.sumRows(rows));
  const SplitDescBuilder split(Context::forward({normalized}),
                               {"blk.0.ffn_gate_inp.weight"});
  const capture::SymbolSpec spec = deriveSymbols(split);
  check(symbolAt(spec, split.indexOf(x), 1) != nullptr,
        "the router's rows are a symbol");
  check(symbolAt(spec, split.indexOf(x), 0) == nullptr,
        "its width is the gate's");
}

/// llama.cpp's sampling reads each sampled row of the logits at a fixed
/// offset: code of any number of rows is code of at least as many as the
/// furthest row read needs, and only runs splits that have them.
void testViewsBoundSymbol() {
  Context c;
  Tensor *x = c.named(c.tensor(kF32, {16, 5}), "ROCm0#result_norm#0");
  Tensor *head = c.named(c.tensor(kF32, {16, 8}), "output.weight");
  Tensor *logits = c.mulMat(head, x);
  Tensor *row = c.view2d(logits, 8, 1, logits->nb[1], 3 * logits->nb[1]);
  const SplitDescBuilder split(Context::forward({c.softMax(row)}),
                               {"output.weight"});
  const capture::SymbolSpec spec = deriveSymbols(split);
  const auto *rows = symbolAt(spec, split.indexOf(x), 1);
  check(rows != nullptr, "the step's rows are a symbol");
  check(rows && rows->minimum == 4, "the fourth row read needs four rows");
}

/// Rows written by parts, each a column range of one state (llama.cpp's
/// DFlash target writes each layer's input to its own range): one write of
/// the joined rows, the state's whole.
void testPartialRowWrites() {
  constexpr int64_t tokens = 5, width = 4, cells = 16;
  Context c;
  Tensor *state = c.named(c.tensor(kF32, {2 * width, cells}), "layer_inp_dev");
  Tensor *rows = c.named(c.tensor(kI64, {tokens}), "ROCm0#rows#0");
  Tensor *first = c.named(c.tensor(kF32, {width, tokens}), "ROCm0#a#0");
  Tensor *second = c.named(c.tensor(kF32, {width, tokens}), "ROCm0#b#0");
  Tensor *written[2];
  for (int part = 0; part < 2; ++part)
    written[part] =
        c.setRows(c.view2d(state, width, cells, state->nb[1],
                           static_cast<size_t>(part) * width * typeSize(kF32)),
                  part == 0 ? first : second, rows);
  SplitDescBuilder split(Context::forward({written[0], written[1]}), {},
                         {"layer_inp_dev"});
  // ggml hands on the last write: what the state is after both.
  split.tensors[static_cast<size_t>(split.indexOf(written[0]))].exported =
      false;
  hipep_backend::Graph graph(split.desc());
  std::unique_ptr<capture::SplitCapture> captured =
      capture::captureSplit(graph.split, graph.tensors, nullptr);
  check(captured->symbolsError.empty() &&
            symbolAt(captured->symbols, split.indexOf(rows), 0) != nullptr,
        "the written rows are a symbol");
  const std::string module =
      hip::ggml::emit::serializeModule(captured->graph, {});
  const auto count = [&](const char *what) {
    size_t n = 0;
    for (size_t at = module.find(what); at != std::string::npos;
         at = module.find(what, at + 1))
      ++n;
    return n;
  };
  check(count("ggml.concat") == 1, "the parts' rows are joined");
  check(count("ggml.set_rows") == 1, "and written once");
}

/// The emitted module of a split, and how often `what` appears in it.
struct Emitted {
  std::string module;
  size_t count(const char *what) const {
    size_t n = 0;
    for (size_t at = module.find(what); at != std::string::npos;
         at = module.find(what, at + 1))
      ++n;
    return n;
  }
};

Emitted emit(const SplitDescBuilder &split) {
  hipep_backend::Graph graph(split.desc());
  std::unique_ptr<capture::SplitCapture> captured =
      capture::captureSplit(graph.split, graph.tensors, nullptr);
  return {hip::ggml::emit::serializeModule(captured->graph, {})};
}

/// A recurrent state's step (llama.cpp's build_rs): a cell zeroed, the kept
/// states copied into rows of it, and a copy of no states last. Each write
/// of whole rows is the state with them replaced (ggml.store); the write of
/// nothing leaves it as it was, the state the step hands on.
/// Whole rows pooled and the functions GGML spells as operations of their own
/// (attention temperature tuning, a squared ReLU): the module has them all.
/// Whether `graph` exports the node of `t`'s name.
bool isExported(const hipep_backend::Graph &graph, const Tensor *t) {
  for (size_t i = 0; i < graph.split.nodes.size(); ++i)
    if (graph.split.nodes[i]->name == t->name)
      return graph.split.exported[i];
  return false;
}

/// A split's last node that its caller reads without marking it an output
/// (an encoder's embeddings, read as the graph's last node): nothing in the
/// split reads it, so it is a result all the same, and a view of it makes
/// the node it views one. Without that, the code would compute nothing.
void testUnmarkedResults() {
  Context c;
  Tensor *x = c.named(c.tensor(kF32, {8, 3}), "ROCm0#x#0");
  Tensor *sum = c.named(c.add(x, x), "sum");
  Tensor *last = c.named(c.add(sum, x), "last");
  Tensor *viewed = c.named(c.add(x, sum), "viewed");
  Tensor *view = c.named(c.reshape2d(viewed, 4, 6), "view");
  SplitDescBuilder split(Context::forward({last, view}), {});
  for (const Tensor *t : {sum, last, viewed, view})
    split.tensors[static_cast<size_t>(split.indexOf(t))].exported = false;
  hipep_backend::Graph graph(split.desc());
  auto exported = [&](const Tensor *t) { return isExported(graph, t); };
  check(exported(last), "an unread last node is a result");
  check(exported(viewed), "the node an unread view views is a result");
  check(!exported(sum), "a node the split reads stays internal");
  // And the code computes them: the module keeps every ADD, and both results
  // leave it.
  Emitted module;
  bool emitted = true;
  try {
    module = emit(split);
  } catch (const std::exception &e) {
    std::printf("    %s\n", e.what());
    emitted = false;
  }
  check(emitted, "a split of unmarked results is emitted");
  check(module.count("ggml.add ") == 3, "its three additions are computed");
  check(module.count("ggml.io_kind = \"model\"") == 2,
        "the unread last node and the viewed node are its results");

  // Through a chain of views (a reshape, then a permute) to the node they
  // view; a write into memory outside the split (a copy into another tensor)
  // is not made one; a node its caller marks stays marked.
  Context d;
  Tensor *y = d.named(d.tensor(kF32, {8, 3}), "ROCm0#y#0");
  Tensor *outside = d.named(d.tensor(kF32, {8, 3}), "ROCm0#outside#0");
  Tensor *chained = d.named(d.add(y, y), "chained");
  Tensor *permuted =
      d.named(d.permute(d.reshape3d(chained, 4, 2, 3), 1, 0, 2, 3), "permuted");
  Tensor *copied = d.named(d.cpy(d.add(y, y), outside), "copied");
  Tensor *marked = d.named(d.add(y, y), "marked");
  SplitDescBuilder more(Context::forward({permuted, copied, marked}), {});
  for (const Tensor *t : {chained, permuted, copied})
    more.tensors[static_cast<size_t>(more.indexOf(t))].exported = false;
  hipep_backend::Graph moreGraph(more.desc());
  auto moreExported = [&](const Tensor *t) { return isExported(moreGraph, t); };
  check(moreExported(chained), "the node a chain of views views is a result");
  check(!moreExported(permuted) && !moreExported(copied),
        "neither the view itself nor a copy into another tensor");
  check(moreExported(marked), "a marked result stays one");

  // An operation that names itself as an operand (ggml_cast's destination)
  // is still unread.
  Context e;
  Tensor *z = e.named(e.tensor(kF32, {8, 3}), "ROCm0#z#0");
  Tensor *self = e.named(e.add(z, z), "self");
  self->src[1] = self;
  SplitDescBuilder selfSplit(Context::forward({self}), {});
  selfSplit.tensors[static_cast<size_t>(selfSplit.indexOf(self))].exported =
      false;
  hipep_backend::Graph selfGraph(selfSplit.desc());
  check(isExported(selfGraph, self),
        "an unread node that is its own operand is a result");
}

void testPooledRows() {
  Context c;
  Tensor *x = c.named(c.tensor(kF32, {64, 3}), "ROCm0#x#0");
  Tensor *pooled = c.pool1d(x, /*GGML_OP_POOL_MAX=*/0, 64);
  Tensor *squared = c.function("SQR", c.unary(x, /*RELU=*/6));
  Tensor *rooted =
      c.function("LOG", c.function("SQRT", c.unary(x, /*CEIL=*/19)));
  SplitDescBuilder split(Context::forward({pooled, squared, rooted}), {});
  bool emitted = true;
  Emitted module;
  try {
    module = emit(split);
  } catch (const std::exception &e) {
    std::printf("    %s\n", e.what());
    emitted = false;
  }
  check(emitted, "pooled rows and the functions are emitted");
  check(module.count("ggml.pool_1d") == 1 &&
            module.count("#ggml.pool_kind<maximum>") == 1,
        "a pool of the rows' maximum");
  check(module.count("ggml.sqr ") == 1 && module.count("ggml.sqrt ") == 1 &&
            module.count("ggml.log") == 1,
        "SQR, SQRT and LOG");
}

void testRecurrentStateWrites() {
  constexpr int64_t width = 8, cells = 4;
  const size_t row = width * typeSize(kF32);
  Context c;
  Tensor *state = c.named(c.tensor(kF32, {width, cells}), "cache_s_l0");
  Tensor *zeroed = c.fillInPlace(c.view2d(state, width, 1, row, 0), 0.0f);
  Tensor *kept = c.named(c.tensor(kF32, {width, 2}), "ROCm0#kept#0");
  Tensor *slots = c.cpy(kept, c.view2d(state, width, 2, row, 2 * row));
  Tensor *nothing = c.named(c.tensor(kF32, {width, 0}), "ROCm0#none#0");
  Tensor *none = c.cpy(nothing, c.view2d(state, width, 0, row, 0));
  SplitDescBuilder split(Context::forward({zeroed, slots, none}), {},
                         {"cache_s_l0"});
  for (const Tensor *t : {zeroed, slots})
    split.tensors[static_cast<size_t>(split.indexOf(t))].exported = false;
  bool emitted = true;
  Emitted module;
  try {
    module = emit(split);
  } catch (const std::exception &e) {
    std::printf("    %s\n", e.what());
    emitted = false;
  }
  check(emitted, "a state written last by a copy of nothing is emitted");
  check(module.count("ggml.store") == 2, "both rows' writes are stores");
}

/// Views of nothing: one inside a state of elements (a window of no states
/// a step copies nothing into) is nothing, the split computable as it is;
/// one of rows of nothing (a step's rows past its last layer when it
/// outputs none) is made one row, as those rows are.
void testEmptyViews() {
  constexpr int64_t width = 8, cells = 4;
  const size_t row = width * typeSize(kF32);
  const auto padded = [](const SplitDescBuilder &split, const Tensor *t) {
    hipep_backend::Graph graph(split.desc());
    return std::count(graph.padded.begin(), graph.padded.end(),
                      split.indexOf(t)) != 0;
  };
  {
    Context c;
    Tensor *state = c.named(c.tensor(kF32, {width, cells}), "cache_s_l0");
    Tensor *nothing = c.named(c.tensor(kF32, {width, 0}), "ROCm0#none#0");
    Tensor *window = c.view2d(state, width, 0, row, 2 * row);
    Tensor *none = c.cpy(nothing, window);
    SplitDescBuilder split(Context::forward({none}), {}, {"cache_s_l0"});
    check(!padded(split, window),
          "a view of no rows inside a state is nothing");
  }
  {
    Context c;
    Tensor *table = c.named(c.tensor(kF32, {width, 6}), "ROCm0#rows#0");
    Tensor *ids = c.named(c.tensor(kI32, {0}), "ROCm0#ids#0");
    Tensor *kept = c.getRows(table, ids);
    Tensor *flat = c.reshape2d(kept, width, 0);
    SplitDescBuilder split(Context::forward({flat}));
    check(padded(split, kept) && padded(split, flat),
          "a view of rows of nothing is one row, as they are");
  }
}

/// Rows written through a view of a state that arranges each row otherwise
/// (llama.cpp's convolution states: [columns, slot, channel] over rows of
/// [channel, column]): the updates arranged as the state's rows are, then
/// written into the state itself.
void testRearrangedStateRows() {
  constexpr int64_t columns = 3, channels = 2, slots = 4, written = 2;
  Context c;
  const size_t element = typeSize(kF32);
  Tensor *state =
      c.named(c.tensor(kF32, {columns * channels, slots}), "cache_r_l0");
  Tensor *view = c.view3d(state, columns, slots, channels,
                          columns * channels * element, columns * element, 0);
  Tensor *updates =
      c.named(c.tensor(kF32, {columns, written, channels}), "ROCm0#rows#0");
  Tensor *ids = c.named(c.tensor(kI32, {written}), "ROCm0#ids#0");
  Tensor *rows = c.setRows(view, updates, ids);
  SplitDescBuilder split(Context::forward({rows}), {}, {"cache_r_l0"});
  const Emitted module = emit(split);
  check(module.count("ggml.permute") == 1 && module.count("ggml.cont") == 1,
        "the updates arranged as the state's rows");
  check(module.count("ggml.set_rows") == 1 &&
            module.count("-> tensor<1x1x4x6xf32") >= 1,
        "and written into the state itself");
}

/// Products with quantization scales (ggml_mul_mat_ext,
/// ggml_mul_mat_id_ext): the weight's multiplies the product - an expert's
/// gathered by the routes' ids, as GGML spelled it before the products
/// carried their scales - and the input's, which cancels, is left out.
void testProductScales() {
  const auto supported = [](const Tensor *op) {
    SplitDescBuilder d({}, {});
    d.addTensor(op, {op}, true);
    return hipep_backend::supports(d.desc());
  };
  Context c;
  Tensor *experts = c.tensor(kQ4K, {256, 8, 4});
  Tensor *routed = c.named(c.tensor(kF32, {256, 1, 3}), "ROCm0#routed#0");
  Tensor *ids = c.named(c.tensor(kI32, {2, 3}), "ROCm0#ids#0");
  const auto scaled = [&](Tensor *weightScale, Tensor *inputScale) {
    Tensor *product = c.mulMatId(experts, routed, ids);
    product->src[3] = weightScale;
    product->src[4] = inputScale;
    return product;
  };
  check(supported(scaled(c.tensor(kF32, {4}), nullptr)) &&
            supported(scaled(c.tensor(kF32, {8, 4}), c.tensor(kF32, {1}))),
        "experts' products with their scales");
  check(!supported(scaled(c.tensor(kF16, {4}), nullptr)),
        "none with an F16 scale");

  const Emitted perExpert = emit(SplitDescBuilder(
      Context::forward({scaled(c.tensor(kF32, {4}), c.tensor(kF32, {1}))}),
      {}));
  check(perExpert.count("ggml.mul_mat_id") == 1 &&
            perExpert.count("ggml.repeat") == 1 &&
            perExpert.count("ggml.get_rows") == 1 &&
            perExpert.count("ggml.mul ") == 1,
        "an expert's scale gathered by the routes and multiplied");
  check(perExpert.count("tensor<1x3x2x1xf32") >= 1, "one value a route");
  const Emitted perChannel = emit(SplitDescBuilder(
      Context::forward({scaled(c.tensor(kF32, {8, 4}), nullptr)}), {}));
  check(perChannel.count("ggml.get_rows") == 1 &&
            perChannel.count("tensor<1x3x2x8xf32") >= 1,
        "an expert's output channels' scales: a row a route");

  Tensor *product = c.mulMat(c.tensor(kQ4K, {256, 8}),
                             c.named(c.tensor(kF32, {256, 4}), "ROCm0#b#0"));
  product->src[2] = c.tensor(kF32, {8});
  check(supported(product), "a product with its output channels' scales");
  const Emitted plain = emit(SplitDescBuilder(Context::forward({product}), {}));
  check(plain.count("ggml.mul_mat ") == 1 && plain.count("ggml.mul ") == 1 &&
            plain.count("ggml.get_rows") == 0,
        "multiplied by them as they are");
}

/// Rows written into some of a state's columns (an indexer's pooled keys
/// beside its raw ones in one cache row): each written row's other columns
/// read back and joined with the new ones, the rows written whole. A view of
/// the state's other columns built before the write and read after it reads
/// what the state holds then.
void testColumnRowWrites() {
  constexpr int64_t tokens = 3, width = 4, cells = 16;
  const size_t element = typeSize(kF32);
  Context c;
  Tensor *state = c.named(c.tensor(kF32, {2 * width, cells}), "cache_k_l0");
  Tensor *window = c.view2d(state, width, cells, state->nb[1], 0);
  Tensor *rows = c.named(c.tensor(kI64, {tokens}), "ROCm0#rows#0");
  Tensor *keys = c.named(c.tensor(kF32, {width, tokens}), "ROCm0#keys#0");
  Tensor *written = c.setRows(
      c.view2d(state, width, cells, state->nb[1], width * element), keys, rows);
  Tensor *read = c.add(window, window);
  SplitDescBuilder split(Context::forward({window, written, read}), {},
                         {"cache_k_l0"});
  for (const Tensor *t : {window, written})
    split.tensors[static_cast<size_t>(split.indexOf(t))].exported = false;
  bool emitted = true;
  Emitted module;
  try {
    module = emit(split);
  } catch (const std::exception &e) {
    std::printf("    %s\n", e.what());
    emitted = false;
  }
  check(emitted, "a write of some of a state's columns is emitted");
  check(module.count("ggml.cpy") == 1 && module.count("ggml.get_rows") == 1 &&
            module.count("ggml.concat") == 1,
        "the rows' first columns read back and joined before the new ones");
  check(module.count("ggml.set_rows") == 1 &&
            module.count("-> tensor<1x1x16x8xf32") >= 1,
        "and the rows written whole");
  check(module.count("rebuilt.") >= 1,
        "the earlier view of the state rebuilt from it");
}

/// ggml_cast points its destination at itself: no operand.
void testCastIsItsOwnDestination() {
  Context c;
  Tensor *ids = c.named(c.tensor(kI32, {4}), "ROCm0#ids#0");
  SplitDescBuilder split(Context::forward({c.cast(ids, kF32)}));
  const Emitted module = emit(split);
  check(module.count("implicit_destination = true") == 1,
        "a cast makes its own destination");
}

/// An input carries ggml's input flag, the scheduler's copy of it none: one
/// split all the same, whose one constant is the weight.
void testInputFlagIsNoSignature() {
  Context c;
  Tensor *w = c.named(c.tensor(kF32, {64, 32}), "blk.0.ffn.weight");
  Tensor *input = c.named(c.tensor(kF32, {64, 7}), "inp_embd");
  input->flags = 1; // GGML_TENSOR_FLAG_INPUT
  Tensor *copy = c.named(c.tensor(kF32, {64, 7}), "ROCm0#inp_embd#0");
  const SplitDescBuilder flagged({c.mulMat(w, input)}, {"blk.0.ffn.weight"});
  const SplitDescBuilder unflagged({c.mulMat(w, copy)}, {"blk.0.ffn.weight"});
  const hipep_backend::Graph a(flagged.desc());
  const hipep_backend::Graph b(unflagged.desc());
  check(capture::signature(a.description) == capture::signature(b.description),
        "an input and the scheduler's copy of it are one split");
  for (const SplitDescBuilder *split : {&flagged, &unflagged}) {
    const Emitted module = emit(*split);
    check(module.count("ggml.source_kind = \"constant\"") == 1 &&
              module.count("ggml.source_kind = \"input\"") == 1,
          "the weight is the one constant");
  }
}

void testDescriptionOrder() {
  const AttentionLayer layer(6, 256);
  SplitDescBuilder split = layer.splitDesc();
  bool read = true;
  try {
    hipep_backend::Graph graph(split.desc());
  } catch (const std::exception &) {
    read = false;
  }
  check(read, "a description numbered sources first is read");
  // The first two tensors swapped, every index with them.
  std::vector<hipep_backend_tensor_desc> swapped = split.tensors;
  std::swap(swapped[0], swapped[1]);
  const auto renumber = [](int32_t &i) { i = i == 0 ? 1 : i == 1 ? 0 : i; };
  for (hipep_backend_tensor_desc &t : swapped) {
    for (int32_t &s : t.src)
      renumber(s);
    renumber(t.view_src);
  }
  hipep_backend_split_desc desc = split.desc();
  desc.tensors = swapped.data();
  bool refused = false;
  try {
    hipep_backend::Graph graph(desc);
  } catch (const std::exception &) {
    refused = true;
  }
  check(refused, "a description numbered otherwise is refused");
}

capture::SplitDescription::Tensor leafTensor(std::initializer_list<int64_t> ne,
                                             bool weight = false) {
  capture::SplitDescription::Tensor t;
  t.op = "NONE";
  int d = 0;
  for (int64_t n : ne)
    t.ne[d++] = n;
  t.weight = weight;
  return t;
}

capture::SplitDescription::Tensor
nodeTensor(const char *op, std::initializer_list<int32_t> src,
           std::initializer_list<int64_t> ne) {
  capture::SplitDescription::Tensor t = leafTensor(ne);
  t.op = op;
  int i = 0;
  for (int32_t s : src)
    t.src[i++] = s;
  return t;
}

/// One attention layer's split, described: positions, activation, weight,
/// product, rotation, cache, mask, window, attention, rows, cache write; the
/// positions are the step's tokens.
capture::SplitDescription attentionSplit(int64_t tokens, int64_t slots,
                                         int64_t rows = 1024) {
  capture::SplitDescription d;
  d.tensors.push_back(leafTensor({tokens}));
  d.tensors.push_back(leafTensor({64, tokens}));
  d.tensors.push_back(leafTensor({64, 64}, /*weight=*/true));
  d.tensors.push_back(nodeTensor("MUL_MAT", {2, 1}, {64, tokens}));
  d.tensors.push_back(nodeTensor("RESHAPE", {3}, {16, 4, tokens}));
  d.tensors.push_back(nodeTensor("ROPE", {4, 0}, {16, 4, tokens}));
  d.tensors.push_back(leafTensor({64, rows}));
  d.tensors.push_back(leafTensor({slots, tokens}));
  capture::SplitDescription::Tensor view =
      nodeTensor("VIEW", {6}, {16, 4, slots});
  view.viewSrc = 6;
  d.tensors.push_back(view);
  d.tensors.push_back(
      nodeTensor("FLASH_ATTN_EXT", {5, 8, 8, 7}, {16, 4, tokens}));
  d.tensors.push_back(leafTensor({tokens}));
  capture::SplitDescription::Tensor write =
      nodeTensor("SET_ROWS", {6, 3, 10}, {64, rows});
  write.viewSrc = 6;
  d.tensors.push_back(write);
  return d;
}

void testDynamicSignature() {
  check(capture::dynamicSignature(attentionSplit(6, 256)) ==
            capture::dynamicSignature(attentionSplit(9, 512)),
        "other sizes are one dynamic signature");
  check(capture::signature(attentionSplit(6, 256)) !=
            capture::signature(attentionSplit(9, 512)),
        "other sizes are other signatures");
  check(capture::dynamicSignature(attentionSplit(6, 256)) !=
            capture::dynamicSignature(attentionSplit(6, 256, 2048)),
        "another cache size is another dynamic signature");
  check(capture::dynamicSignature(attentionSplit(1, 256)) ==
            capture::dynamicSignature(attentionSplit(6, 256)),
        "a step of one token is one too (code of many runs it)");
  // A sparse attention's bound on the cells a row keeps follows the context.
  capture::SplitDescription small = attentionSplit(6, 256);
  capture::SplitDescription large = attentionSplit(6, 512);
  small.tensors[9].opParams[4] = 259;
  large.tensors[9].opParams[4] = 2051;
  check(capture::dynamicSignature(small) == capture::dynamicSignature(large),
        "a sparse attention's cell bound is no other dynamic signature");
  // A top-k of a whole row and one of a part of a row are other code.
  const auto topK = [](int64_t row, int64_t k) {
    capture::SplitDescription d;
    d.tensors.push_back(leafTensor({row, 3}));
    d.tensors.push_back(nodeTensor("TOP_K", {0}, {k, 3}));
    d.tensors.back().type = 26;
    return d;
  };
  check(capture::dynamicSignature(topK(64, 64)) ==
            capture::dynamicSignature(topK(100, 100)),
        "top-k of whole rows of any length is one dynamic signature");
  check(capture::dynamicSignature(topK(600, 512)) ==
            capture::dynamicSignature(topK(800, 512)),
        "so is top-k of a part of rows of any length");
  check(capture::dynamicSignature(topK(64, 64)) !=
            capture::dynamicSignature(topK(600, 512)),
        "a whole row's top-k and a part's are two");
  // An attention over the caches of several sequences (a stream each) and
  // one over a single cache are two; the number of streams is a size.
  const auto streams = [](int64_t n) {
    capture::SplitDescription d = attentionSplit(6, 256);
    d.tensors[5].ne[3] = n; // the rotated queries
    d.tensors[8].ne[3] = n; // the cache's window
    d.tensors[9].ne[3] = n; // the attention
    return d;
  };
  check(capture::dynamicSignature(streams(1)) !=
            capture::dynamicSignature(streams(2)),
        "an attention over one cache and one over several are two");
  check(capture::dynamicSignature(streams(2)) ==
            capture::dynamicSignature(streams(4)),
        "attentions over any number of caches are one");
}

void testCompiledShapesFit() {
  // Compiled for the activation's rows as s0 (bounded 1..16) and their
  // bytes as 256 * s0.
  using llvm::json::Array, llvm::json::Object;
  const auto times = [](int64_t coefficient) {
    return Object{{"offset", 0}, {"terms", Object{{"s0", coefficient}}}};
  };
  const llvm::json::Value shapes = Object{
      {"symbols",
       Array{Object{{"name", "s0"}, {"minimum", 1}, {"maximum", 16}}}},
      {"tensors", Array{Object{{"ne", Array{64, times(1), 1, 1}},
                               {"nb", Array{4, 256, times(256), times(256)}},
                               {"view_offs", 0}}}}};
  const capture::SplitShapes fitted(shapes);
  const auto one = [](int64_t rows) {
    capture::SplitDescription d;
    capture::SplitDescription::Tensor t = leafTensor({64, rows});
    t.nb[0] = 4, t.nb[1] = 256,
    t.nb[2] = t.nb[3] = static_cast<size_t>(256 * rows);
    d.tensors.push_back(t);
    return d;
  };
  check(fitted.fits(one(6)) && fitted.fits(one(16)), "6 and 16 rows fit");
  check(!fitted.fits(one(17)), "17 rows do not");
  capture::SplitDescription strided = one(6);
  strided.tensors[0].nb[1] = 512;
  check(!fitted.fits(strided), "another stride does not");
  // A dimension of one element steps nowhere: its stride is anything.
  capture::SplitDescription unit = one(6);
  unit.tensors[0].nb[2] = 4096;
  check(fitted.fits(unit), "a stride of a dimension of one says nothing");
}

void testSupportedOps() {
  Context c;
  Tensor *a = c.tensor(kQ4K, {256, 8});
  Tensor *b = c.tensor(kF32, {256, 4});
  const auto supported = [](const Tensor *op) {
    SplitDescBuilder d({}, {});
    d.addTensor(op, {op}, true);
    return hipep_backend::supports(d.desc());
  };
  check(supported(c.mulMat(a, b)), "a product by a packed weight");
  const auto supportedWith = [](const Tensor *op, const Tensor *weight) {
    SplitDescBuilder d({}, {weight->name});
    d.addTensor(op, {op}, true);
    return hipep_backend::supports(d.desc());
  };
  Tensor *bf16 =
      Context::named(c.tensor(kBF16, {256, 8}), "blk.3.indexer.k_proj.weight");
  check(supportedWith(c.mulMat(bf16, b), bf16), "bf16 weight in prefill");
  check(supportedWith(c.mulMat(bf16, c.tensor(kF32, {256, 1})), bf16),
        "bf16 weight in decode");
  check(!supported(c.mulMat(b, bf16)), "no bf16 activation");
  // A block format the native kernels read is admitted whether or not a
  // compiler backend also lowers it.
  Tensor *q40 = Context::named(c.tensor(kQ40, {256, 8}), "blk.0.q40.weight");
  check(supported(c.mulMat(q40, b)), "a q4_0 product by the native kernels");
  // A block encoding only a compiler backend reads (tq2_0) exactly when the
  // compiler lowers it here, and only where the lowering takes it
  // (PackedMatmulAdmission.h), so an admitted node never fails its split.
  Tensor *tq20 = Context::named(c.tensor(kTQ20, {256, 8}), "blk.0.tq20.weight");
  const bool lowered =
      llvm::is_contained(mlir::hip::getPackedMatmulEncodings(), "tq2_0");
  std::printf("  the compiler %s tq2_0 on this device\n",
              lowered ? "lowers" : "does not lower");
  check(supportedWith(c.mulMat(tq20, b), tq20) == lowered,
        "a product by a tq2_0 weight when the compiler lowers tq2_0");
  check(!supported(c.mulMat(tq20, b)),
        "no tq2_0 product by a tensor that is not a model weight");
  Tensor *batched =
      Context::named(c.tensor(kTQ20, {256, 8, 2}), "blk.0.batched.weight");
  check(!supportedWith(c.mulMat(batched, c.tensor(kF32, {256, 4, 2})), batched),
        "no tq2_0 product by a batched weight");
  check(!supported(c.mulMat(b, a)), "no product of a packed activation");
  // A product in a native format the compiler also lowers is bounded like
  // the others: its dynamic code would serve any later graph the backend
  // admits.
  const bool q4kLowered =
      llvm::is_contained(mlir::hip::getPackedMatmulEncodings(), "q4_K");
  Tensor *many = c.tensor(kF32, {256, mlir::hip::kMaxPackedMatmulRows + 1});
  check(supported(c.mulMat(a, many)) == !q4kLowered,
        "a q4_K product of more than 2^20 rows only without a backend for it");
  Tensor *bound = c.tensor(kF32, {256, mlir::hip::kMaxPackedMatmulRows});
  check(supported(c.mulMat(a, bound)), "a q4_K product of 2^20 rows");
  // A product's precisions choose its product (MulMatProducts.h;
  // testMulMatProducts takes every combination): a product by a quantized
  // weight reads its activations in Q8_1, so one whose activations are kept
  // above 8 bits is left to ggml-hip, and a hint too.
  Tensor *precise = c.mulMat(a, b);
  precise->opParams[0] = 10; // GGML_PREC_F32
  check(supported(precise), "a product with F32 accumulation");
  Tensor *preciseQ40 = c.mulMat(q40, b);
  preciseQ40->opParams[0] = 15; // GGML_PREC_BF16
  check(supportedWith(preciseQ40, q40),
        "a q4_0 product with BF16 accumulation");
  Tensor *eightBits = c.mulMat(a, b);
  eightBits->opParams[3] = 30; // GGML_PREC_Q8 for the activations
  check(supported(eightBits), "a product whose activations may be 8 bits");
  Tensor *keptF32 = c.mulMat(a, b);
  keptF32->opParams[3] = 10; // GGML_PREC_F32 for the activations
  check(!supported(keptF32), "no q4_K product of activations kept in F32");
  // A dense weight's product may always be f32.
  Tensor *half = Context::named(c.tensor(kF16, {256, 8}), "blk.0.f16.weight");
  Tensor *halfKept = c.mulMat(half, b);
  halfKept->opParams[3] = 10;
  check(supportedWith(halfKept, half),
        "an f16 weight's product of activations kept in F32");
  Tensor *halfF32 = c.mulMat(half, b);
  halfF32->opParams[0] = 10;
  check(supportedWith(halfF32, half),
        "an f16 weight's product with an F32 result");
  Tensor *halfBF16 = c.mulMat(half, b);
  halfBF16->opParams[0] = 15;
  check(supportedWith(halfBF16, half), "an f16 product with BF16 accumulation");
  Tensor *bf16Kept = c.mulMat(bf16, b);
  bf16Kept->opParams[3] = 10;
  check(supportedWith(bf16Kept, bf16),
        "a product by a bf16 weight of activations kept in F32");
  Tensor *hinted = c.mulMat(q40, b);
  hinted->opParams[1] = 1;
  check(!supportedWith(hinted, q40), "no q4_0 product with a hint");
  {
    mlir::hip::PackedMatmulOperands operands;
    operands.encoding = "q4_0";
    operands.weight = {256, 8, 1, 1};
    operands.activations = {256, 4, 1, 1};
    operands.weightIsModelConstant = true;
    operands.weightRowsDense = true;
    operands.activationsDenseF32 = true;
    const auto accepts = [](llvm::StringRef) { return true; };
    check(!mlir::hip::packedMatmulRefusal(operands, accepts),
          "the shared admission takes a default q4_0 product");
    operands.accumulation = mlir::hip::kGgmlPrecBF16;
    check(!mlir::hip::packedMatmulRefusal(operands, accepts),
          "the shared admission takes a BF16 accumulation (F32 allows it)");
    operands.accumulation = 25;
    check(mlir::hip::packedMatmulRefusal(operands, accepts) ==
              llvm::StringRef("a precision GGML does not define"),
          "the shared admission refuses a precision GGML does not define");
    operands.accumulation = mlir::hip::kGgmlPrecUndefined;
    operands.activationPrecision = mlir::hip::kGgmlPrecQ8;
    check(!mlir::hip::packedMatmulRefusal(operands, accepts),
          "the shared admission takes activations allowed 8 bits");
    operands.activationPrecision = mlir::hip::kGgmlPrecF16;
    check(mlir::hip::packedMatmulRefusal(operands, accepts) ==
              llvm::StringRef("no product keeps the precisions it asks for"),
          "the shared admission refuses activations kept in F16");
    operands.activationPrecision = mlir::hip::kGgmlPrecUndefined;
    operands.hint = 1;
    check(mlir::hip::packedMatmulRefusal(operands, accepts) ==
              llvm::StringRef("a nonzero hint"),
          "the shared admission refuses a hint");
    operands.hint = 0;
    operands.activations[1] = mlir::hip::kMaxPackedMatmulRows;
    check(!mlir::hip::packedMatmulRefusal(operands, accepts),
          "the shared admission takes 2^20 rows");
    operands.activations[1] = mlir::hip::kMaxPackedMatmulRows + 1;
    check(mlir::hip::packedMatmulRefusal(operands, accepts).has_value(),
          "the shared admission refuses more rows than launches fit");
    operands.activations[1] = 4;
    // q4_0: 2^20 rows of 64 blocks of 18 bytes is 1.2 GB; of 128, 2.4 GB.
    operands.weight = {2048, 1 << 20, 1, 1};
    operands.activations[0] = 2048;
    check(!mlir::hip::packedMatmulRefusal(operands, accepts),
          "the shared admission takes a 1.2 GB weight");
    operands.weight[0] = operands.activations[0] = 4096;
    check(mlir::hip::packedMatmulRefusal(operands, accepts) ==
              llvm::StringRef("weight larger than 2^31-1 bytes"),
          "the shared admission refuses a weight over 2^31-1 bytes");
    operands.weight = {32, mlir::hip::kMaxPackedMatmulColumns + 1, 1, 1};
    operands.activations[0] = 32;
    check(mlir::hip::packedMatmulRefusal(operands, accepts) ==
              llvm::StringRef("output columns outside 1..2^22"),
          "the shared admission refuses more columns than launches fit");
    operands.weight = {32, 1 << 18, 1, 1};
    operands.activations = {32, int64_t{1} << 17, 1, 1};
    check(!mlir::hip::packedMatmulRefusal(operands, accepts),
          "the shared admission takes 2^35 outputs");
    operands.activations[1] += 1;
    check(mlir::hip::packedMatmulRefusal(operands, accepts) ==
              llvm::StringRef("rows times columns above 2^35"),
          "the shared admission refuses more outputs than launches fit");
  }
  Tensor *experts = c.tensor(kQ4K, {256, 8, 4});
  Tensor *routed = c.tensor(kF32, {256, 1, 3});
  Tensor *expertIds = c.tensor(kI32, {2, 3});
  check(supported(c.mulMatId(experts, routed, expertIds)),
        "the experts' products by packed experts");
  check(!supported(c.mulMatId(c.tensor(kF16, {256, 8, 4}), routed, expertIds)),
        "none by f16 experts (no lowering takes them)");
  check(!supported(c.mulMatId(experts, c.tensor(kF16, {256, 1, 3}), expertIds)),
        "none of f16 activations");
  check(supported(c.add(b, b)), "a sum");
  Tensor *h = c.tensor(kBF16, {256, 4});
  check(!supported(c.add(h, h)), "no bf16 sum (the runtime has none)");
  Tensor *dst = c.tensor(kF32, {256, 4});
  check(supported(c.cpy(b, dst)), "a copy into another tensor (a state)");
  Tensor *packed = c.tensor(kQ4K, {256, 4});
  check(!supported(c.cpy(b, packed)), "no copy into a packed tensor");
  check(supported(c.padRows(b, 1)), "zeros after the rows");
  Tensor *circular = c.padRows(b, 1);
  circular->opParams[8] = 1;
  check(!supported(circular), "no circular pad");
  check(supported(c.pool1d(b, 0, 256)) && supported(c.pool1d(b, 1, 64)),
        "whole windows pooled");
  check(!supported(c.pool1d(b, 0, 100)), "no window that leaves a remainder");
  check(supported(c.unary(b, 6)) && supported(c.unary(b, 19)) &&
            supported(c.unary(b, 8)) && !supported(c.unary(b, 3)),
        "ReLU, ceil and GELU, not step");
  check(supported(c.function("SQR", b)) && supported(c.function("SQRT", b)) &&
            supported(c.function("LOG", b)),
        "SQR, SQRT and LOG");
  check(supported(c.softMax(b)) && supported(c.argsortDescending(b)) &&
            supported(c.sumRows(b)) && supported(c.div(b, c.sumRows(b))),
        "a router's softmax, sort, sum and division");
  check(supported(c.repeat(c.tensor(kF32, {1, 4}), {16, 4})), "a repeat");
  Tensor *ids = c.tensor(kI32, {3});
  check(supported(c.getRows(a, ids)), "a packed table's rows");
  check(!supported(
            c.getRows(c.tensor(kQ4K, {256, 8, 2}), c.tensor(kI32, {3, 2}))),
        "no rows of a packed table per batch row");
  check(supported(c.getRows(b, ids)), "f32 rows");
  check(supported(c.getRows(c.tensor(kF16, {256, 8}), ids)),
        "f16 rows (a cache's), as f32");
  check(supported(c.getRows(c.tensor(kI32, {1, 8}), ids)),
        "i32 rows (positions of the rows a step keeps)");
  check(
      !supported(c.getRows(c.tensor(kI32, {1, 8, 2}), c.tensor(kI32, {3, 2}))),
      "no i32 rows per batch row");
  check(supported(c.cast(ids, kF32)), "i32 ids as f32 (ggml_cast)");
  check(supported(c.fillInPlace(c.viewOf(b), 0.0f)), "a state's cell zeroed");
  check(supported(c.fillInPlace(c.viewOf(c.tensor(kF16, {256, 4})), 0.0f)),
        "an f16 fill (an attention mask)");
  check(!supported(c.fillInPlace(c.viewOf(c.tensor(kI32, {256, 4})), 0.0f)),
        "no i32 fill (the lowering has none)");
  // ggml 1.3's sources that no lowering reads: an attention's bias
  // (ggml_flash_attn_ext_set_bias). A product's scales are read
  // (testProductScales).
  Tensor *q = c.tensor(kF32, {64, 4, 2});
  Tensor *kv = c.tensor(kF16, {64, 32, 2});
  Tensor *biased = c.flashAttn(q, kv, kv, c.tensor(kF16, {32, 4}), 0.125f);
  check(supported(biased), "an attention");
  biased->src[6] = c.tensor(kF32, {8, 2, 4});
  check(!supported(biased), "no attention with a bias");
  // A description of ggml 1.3 is read, one of another minor version is not.
  const auto supportedAt = [](const Tensor *op, uint32_t version) {
    SplitDescBuilder d({}, {});
    d.addTensor(op, {op}, true);
    hipep_backend_split_desc desc = d.desc();
    desc.ggml_version = version;
    return hipep_backend::supports(desc);
  };
  check(supportedAt(c.mulMat(a, b), 10300), "a split of ggml 1.3");
  check(!supportedAt(c.mulMat(a, b), 10200), "no split of ggml 1.2");
}

/// ggml's type numbers (GgmlTensor.h) name types the dialect has a block
/// layout of, and the packed weight formats' and Q8_1's layouts are the
/// kernels'.
void testTypeTable() {
  int named = 0;
  for (int32_t t = 0; t < 64; ++t) {
    const std::optional<std::string> name = hip::ggml::typeName(t);
    if (!name)
      continue;
    ++named;
    check(hip::ggml::typeLayout(t).has_value(), *name + " has a block layout");
  }
  check(named == 36, "ggml has 36 types");
  check(hip::ggml::typeName(12) == std::string("q4_K") &&
            hip::ggml::typeName(26) == std::string("i32") &&
            !hip::ggml::typeName(4).has_value(),
        "q4_K is 12, i32 26, 4 a removed type");
  const auto layout = [](int32_t type) { return *hip::ggml::typeLayout(type); };
  // Every packed weight format's block is the GGML type's of that name.
  int formats = 0;
  for (int32_t t = 0; t < 64; ++t) {
    const std::optional<std::string> name = hip::ggml::typeName(t);
    if (!name)
      continue;
#define CHECK_FORMAT(NAME, name_, id, values, bytes, alignment)                \
  if (llvm::StringRef(*name).equals_insensitive(#name_)) {                     \
    ++formats;                                                                 \
    check(layout(t).typeSize == (bytes) &&                                     \
              layout(t).blockElements == (values),                             \
          *name + "'s blocks are the kernels'");                               \
  }
    HIP_KQUANT_FORMATS(CHECK_FORMAT)
#undef CHECK_FORMAT
  }
  check(formats == 20, "every packed weight format is a GGML type");
  check(layout(9).typeSize == HIP_Q8_1_BLOCK_SIZE &&
            layout(9).blockElements == HIP_Q8_1_BLOCK_ELEMENTS,
        "Q8_1's blocks are the kernels'");
}

/// Which of a split's inputs are the model's weights: what another split
/// computed is read from outside too, with other values each step.
void testModelWeights() {
  Context c;
  Tensor *up = Context::named(c.tensor(kF32, {32, 64}), "up.weight");
  Tensor *down = Context::named(c.tensor(kF32, {8, 16}), "down.weight");
  Tensor *computed = Context::named(c.tensor(kF32, {64, 8}), "node_7");
  Tensor *x = Context::named(c.tensor(kF32, {32, 1}), "inp");
  const SplitDescBuilder desc(
      Context::forward({c.mulMat(down, c.mulMat(computed, c.mulMat(up, x)))}),
      {"up.weight", "down.weight"});
  hipep_backend::Graph graph(desc.desc());
  const auto captured =
      capture::captureSplit(graph.split, graph.tensors, nullptr);
  const std::string module =
      hip::ggml::emit::serializeModule(captured->graph, {});
  size_t marked = 0;
  for (size_t at = 0;
       (at = module.find("ggml.model_weight", at)) != std::string::npos; ++at)
    ++marked;
  check(marked == 2, "only the two weights are marked as weights");
}

/// The products the split of `builder` lowers to (convert-ggml-to-hip), by
/// what each does to the numbers (MulMatProducts.h); nothing when the
/// lowering fails, its first diagnostic in `error`. `symbolize`: with the
/// symbols the backend derives for its extents, as it compiles a split.
std::optional<std::vector<mlir::hip::MulMatProduct>>
loweredProducts(const SplitDescBuilder &builder, std::string &error,
                bool symbolize = true) {
  using mlir::hip::MulMatProduct;
  hipep_backend::Graph graph(builder.desc());
  const auto captured =
      capture::captureSplit(graph.split, graph.tensors, nullptr);
  mlir::DialectRegistry registry;
  registry.insert<mlir::func::FuncDialect, mlir::ggml::GgmlDialect,
                  mlir::hip::HipDialect>();
  mlir::MLIRContext context(registry);
  context.loadAllAvailableDialects();
  // A refusal is an outcome here, not output.
  mlir::ScopedDiagnosticHandler quiet(&context, [&](mlir::Diagnostic &d) {
    if (error.empty())
      error = d.str();
    return mlir::success();
  });
  const std::string text =
      captured->symbolized.empty() || !symbolize
          ? hip::ggml::emit::serializeModule(captured->graph, {})
          : captured->symbolized;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  if (!module)
    return std::nullopt;
  mlir::PassManager manager(&context);
  manager.addPass(mlir::hip::createHipAddContextArgPass());
  mlir::hip::ConvertGgmlToHipPassOptions options;
  llvm::append_range(options.packedEncodings,
                     mlir::hip::getPackedMatmulEncodings());
  manager.addPass(mlir::hip::createConvertGgmlToHipPass(options));
  if (mlir::failed(manager.run(*module)))
    return std::nullopt;
  std::vector<MulMatProduct> products;
  module->walk([&](mlir::Operation *op) {
    const llvm::StringRef name = op->getName().getStringRef();
    if (name.starts_with("hip.kquant_m") || name == "hip.matmul_packed") {
      products.push_back(MulMatProduct::Q8);
      return;
    }
    if (name != "hip.matmul")
      return;
    // (context, A, B, output): rows of A's type, the runtime's product
    // rounding an f16 B's many rows into f16 (runtimeMayScaleRows).
    const auto a = mlir::cast<mlir::ShapedType>(op->getOperand(1).getType());
    const auto b = mlir::cast<mlir::ShapedType>(op->getOperand(2).getType());
    std::optional<int64_t> rows = 1;
    for (int64_t extent : a.getShape().drop_back())
      rows = mlir::ShapedType::isDynamic(extent) || !rows
                 ? std::nullopt
                 : std::optional<int64_t>(*rows * extent);
    const bool oneMatrix = b.getDimSize(0) == 1 && b.getDimSize(1) == 1;
    products.push_back(a.getElementType().isF16()    ? MulMatProduct::F16
                       : a.getElementType().isBF16() ? MulMatProduct::BF16
                       : b.getElementType().isF16() &&
                               mlir::hip::runtimeMayScaleRows(rows, oneMatrix)
                           ? MulMatProduct::ScaledF16
                           : MulMatProduct::F32);
  });
  return products;
}

/// Every precision of a product by every kind of weight, in a decode step,
/// an encoder and a prompt, through the backend's admission and the
/// lowering (MulMatProducts.h): the backend admits exactly what the table
/// takes, and a node it admits lowers, by the product the table picks,
/// which keeps what the precisions ask for.
void testMulMatProducts() {
  using mlir::hip::MulMatProduct;
  using mlir::hip::MulMatWeight;
  for (MulMatWeight weight : {MulMatWeight::F32, MulMatWeight::F16,
                              MulMatWeight::BF16, MulMatWeight::Quantized}) {
    const auto with = mlir::hip::mulMatProducts(weight, true);
    const auto without = mlir::hip::mulMatProducts(weight, false);
    check(!without.empty() && with.take_back(without.size()) == without,
          "a weight's products without halfRows are a tail of those with it");
  }
  // Each precision GGML defines, and one it does not.
  constexpr int32_t kPrecisions[] = {0, 10, 15, 20, 30, 40, 25};
  struct Weight {
    int32_t type;
    MulMatWeight kind;
    const char *name;
  };
  const Weight weights[] = {{kF32, MulMatWeight::F32, "f32"},
                            {kF16, MulMatWeight::F16, "f16"},
                            {kBF16, MulMatWeight::BF16, "bf16"},
                            {kQ4K, MulMatWeight::Quantized, "q4_K"},
                            {kQ40, MulMatWeight::Quantized, "q4_0"}};
  enum class Site { Decode, Encoder, Prompt };
  int lowered = 0;
  for (const Weight &weight : weights)
    for (Site site : {Site::Decode, Site::Encoder, Site::Prompt})
      for (int32_t accumulation : kPrecisions)
        for (int32_t activations : kPrecisions) {
          const std::string what =
              std::string(weight.name) + " weight, accumulation " +
              std::to_string(accumulation) + ", activations " +
              std::to_string(activations) + ", " +
              (site == Site::Decode    ? "decode"
               : site == Site::Encoder ? "encoder"
                                       : "prompt");
          Context c;
          Tensor *w =
              Context::named(c.tensor(weight.type, {256, 64}), "blk.0.weight");
          const int64_t rows = site == Site::Decode ? 1 : 128;
          Tensor *product = c.mulMat(w, c.tensor(kF32, {256, rows}));
          product->opParams[0] = accumulation;
          product->opParams[3] = activations;
          std::vector<const Tensor *> nodes = Context::forward({product});
          // A graph that writes a cache is a decoder's: its products are
          // the runtime's.
          if (site != Site::Encoder) {
            Tensor *cache =
                Context::named(c.tensor(kF32, {64, 1024}), "cache_k_l0");
            Tensor *slots = Context::named(c.tensor(kI64, {rows}), "idxs");
            nodes =
                Context::forward({product, c.setRows(cache, product, slots)});
          }
          // The backend is asked node by node.
          SplitDescBuilder node({}, {w->name});
          node.addTensor(product, {product}, true);
          const bool admitted = hipep_backend::supports(node.desc());
          const SplitDescBuilder desc(nodes, {w->name}, {"cache_k_l0"});
          check(admitted == !mlir::hip::mulMatRefusal(weight.kind, accumulation,
                                                      activations, 0),
                "the backend admits by the table: " + what);
          if (!admitted)
            continue;
          ++lowered;
          std::string error;
          const auto products = loweredProducts(desc, error);
          if (!products || products->size() != 1) {
            check(false,
                  "an admitted product lowers, once: " + what + ": " + error);
            continue;
          }
          const MulMatProduct made = products->front();
          check(mlir::hip::allowsProduct(made, accumulation, activations),
                "the product keeps the precisions: " + what);
          // The runtime's ScaledF16 product of few rows is an f32 one.
          const auto picks = [&](bool halfRows) {
            const auto picked = mlir::hip::selectMulMatProduct(
                weight.kind, halfRows, accumulation, activations);
            return made == picked || (picked == MulMatProduct::ScaledF16 &&
                                      made == MulMatProduct::F32);
          };
          check(picks(false) || picks(true),
                "the product is the one the table picks: " + what);
        }
  // The experts' products by packed experts.
  for (int32_t accumulation : kPrecisions)
    for (int32_t activations : kPrecisions) {
      const std::string what = "experts, accumulation " +
                               std::to_string(accumulation) + ", activations " +
                               std::to_string(activations);
      Context c;
      Tensor *experts = Context::named(c.tensor(kQ4K, {256, 32, 4}),
                                       "blk.0.ffn_up_exps.weight");
      Tensor *routed = c.mulMatId(experts, c.tensor(kF32, {256, 1, 3}),
                                  c.tensor(kI32, {2, 3}));
      routed->opParams[0] = accumulation;
      routed->opParams[3] = activations;
      const SplitDescBuilder desc(Context::forward({routed}), {experts->name});
      const bool admitted = hipep_backend::supports(desc.desc());
      check(admitted == !mlir::hip::mulMatRefusal(MulMatWeight::Quantized,
                                                  accumulation, activations, 0),
            "the backend admits by the table: " + what);
      if (!admitted)
        continue;
      ++lowered;
      // Static: ids handed in, rather than picked by the graph, leave the
      // routes' extents nothing to derive them from.
      std::string error;
      const auto products = loweredProducts(desc, error, /*symbolize=*/false);
      check(products && products->size() == 1 &&
                products->front() == MulMatProduct::Q8,
            "admitted experts lower to a Q8_1 product: " + what + ": " + error);
    }
  std::printf("  %d admitted products lowered\n", lowered);
}

/// Compiles one packed projection per GGML block encoding, at M = 1 and
/// 128, through the split capture and compiler the backend uses, into
/// <root>/<encoding>/<m>/ for every encoding supports() admits; prints the
/// encodings the compiler lowers through hip.matmul_packed on this device
/// ("lowered") and the formats the native kernels read ("native", the
/// predicate supports() uses). packed_routing.py checks which runtime
/// wrapper each compiled model calls.
void compilePackedRouting(const std::filesystem::path &root) {
  for (const std::string &encoding : mlir::hip::getPackedMatmulEncodings())
    std::printf("lowered %s\n", encoding.c_str());
  for (int32_t format = 0; format < 64; ++format) {
    const std::optional<std::string> name = hip::ggml::typeName(format);
    if (name && mlir::hip::kquant::parseGgmlTypeName(*name))
      std::printf("native %s\n", name->c_str());
  }
  for (int32_t format = 0; format < 64; ++format) {
    const std::optional<std::string> name = hip::ggml::typeName(format);
    const auto layout = hip::ggml::typeLayout(format);
    if (!name || !layout || layout->blockElements == 1)
      continue;
    for (int m : {1, 128}) {
      Context c;
      Tensor *w =
          Context::named(c.tensor(format, {layout->blockElements * 8, 65}),
                         "projection.weight");
      Tensor *a = c.tensor(kF32, {layout->blockElements * 8, m});
      SplitDescBuilder desc({c.mulMat(w, a)}, {w->name});
      if (!hipep_backend::supports(desc.desc()))
        continue;
      hipep_backend::Graph graph(desc.desc());
      auto captured =
          capture::captureSplit(graph.split, graph.tensors, nullptr);
      const std::filesystem::path directory = root / *name / std::to_string(m);
      std::filesystem::create_directories(directory);
      capture::compileSplit(*captured, directory.string());
      std::printf("compiled %s %d\n", name->c_str(), m);
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 3 && std::string(argv[1]) == "--compile-packed-routing") {
    compilePackedRouting(argv[2]);
    return failures == 0 ? 0 : 1;
  }
  std::printf("hipep_backend:\n");
  testAttentionLayerSymbols();
  testEqualExtentsAreSeparateSymbols();
  testSingleTokenIsStatic();
  testSchedulerCopyInput();
  testInputFlagIsNoSignature();
  testReshapeFixesWidth();
  testMergedViewFixesHeads();
  testRoutingSymbols();
  testViewsBoundSymbol();
  testPooledRows();
  testUnmarkedResults();
  testRecurrentStateWrites();
  testEmptyViews();
  testRearrangedStateRows();
  testColumnRowWrites();
  testProductScales();
  testCastIsItsOwnDestination();
  testPartialRowWrites();
  testDescriptionOrder();
  testModelWeights();
  testDynamicSignature();
  testCompiledShapesFit();
  testSupportedOps();
  testMulMatProducts();
  testTypeTable();
  if (failures != 0) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("  all checks passed\n");
  return 0;
}
