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

#include "hip/Conversion/GgmlToHip/PackedMatmulAdmission.h"
#include "hip/Dialect/Hip/IR/HipKQuant.h"
#include "hip/Dialect/Hip/Transforms/Pipelines.h"
#include "hip/Frontend/Ggml/GgmlEmitter.h"
#include "hip/Frontend/Ggml/GgmlTensor.h"
#include "hip/Frontend/Ggml/SplitCompiler.h"
#include "hip/kquant_abi.h"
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
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace capture = hip::ggml::capture;
using hip::ggml::Tensor;

namespace {

int failures = 0;

void check(bool passed, const std::string &what) {
  if (passed)
    return;
  std::printf("  FAILED: %s\n", what.c_str());
  ++failures;
}

//===----------------------------------------------------------------------===//
// Graphs built as ggml builds them (ggml.c's constructors), on no device
//===----------------------------------------------------------------------===//

/// ggml's type numbers the tests use.
constexpr int32_t kF32 = 0, kF16 = 1, kQ40 = 2, kQ4K = 12, kI32 = 26, kI64 = 27,
                  kBF16 = 30, kTQ20 = 35;

size_t typeSize(int32_t type) {
  return static_cast<size_t>(hip::ggml::typeLayout(type)->typeSize);
}

struct Context {
  std::deque<Tensor> tensors;

  /// ggml_new_tensor_impl: a view's source is the root of a view chain.
  Tensor *tensor(int32_t type, std::initializer_list<int64_t> ne,
                 const size_t *nb = nullptr, const Tensor *viewSrc = nullptr,
                 size_t viewOffs = 0) {
    if (viewSrc != nullptr && viewSrc->viewSrc != nullptr) {
      viewOffs += viewSrc->viewOffs;
      viewSrc = viewSrc->viewSrc;
    }
    Tensor &t = tensors.emplace_back();
    t.type = type;
    int d = 0;
    for (int64_t n : ne)
      t.ne[d++] = n;
    if (nb != nullptr) {
      std::copy(nb, nb + 4, t.nb);
    } else {
      const auto layout = *hip::ggml::typeLayout(type);
      t.nb[0] = static_cast<size_t>(layout.typeSize);
      t.nb[1] = t.nb[0] * static_cast<size_t>(t.ne[0] / layout.blockElements);
      for (int i = 2; i < 4; ++i)
        t.nb[i] = t.nb[i - 1] * static_cast<size_t>(t.ne[i - 1]);
    }
    t.viewSrc = viewSrc;
    t.viewOffs = viewOffs;
    return &t;
  }
  Tensor *like(const Tensor *a) {
    return tensor(a->type, {a->ne[0], a->ne[1], a->ne[2], a->ne[3]});
  }
  Tensor *viewOf(const Tensor *a) {
    return tensor(a->type, {a->ne[0], a->ne[1], a->ne[2], a->ne[3]}, a->nb, a);
  }
  static Tensor *named(Tensor *t, const char *name) {
    t->name = name;
    return t;
  }

  Tensor *mulMat(const Tensor *a, const Tensor *b) {
    Tensor *r = tensor(kF32, {a->ne[1], b->ne[1], b->ne[2], b->ne[3]});
    r->op = "MUL_MAT";
    r->src[0] = a, r->src[1] = b;
    return r;
  }
  Tensor *mulMatId(const Tensor *as, const Tensor *b, const Tensor *ids) {
    Tensor *r = tensor(kF32, {as->ne[1], ids->ne[0], b->ne[2], 1});
    r->op = "MUL_MAT_ID";
    r->src[0] = as, r->src[1] = b, r->src[2] = ids;
    return r;
  }
  Tensor *add(const Tensor *a, const Tensor *b) {
    Tensor *r = like(a);
    r->op = "ADD";
    r->src[0] = a, r->src[1] = b;
    return r;
  }
  Tensor *cpy(const Tensor *a, const Tensor *b) {
    Tensor *r = viewOf(b);
    r->op = "CPY";
    r->src[0] = a, r->src[1] = b;
    return r;
  }
  Tensor *reshape3d(const Tensor *a, int64_t ne0, int64_t ne1, int64_t ne2) {
    Tensor *r = tensor(a->type, {ne0, ne1, ne2}, nullptr, a);
    r->op = "RESHAPE";
    r->src[0] = a;
    return r;
  }
  /// ggml_rope_ext without frequency factors.
  Tensor *rope(const Tensor *a, const Tensor *positions, int nDims, int mode,
               int nCtxOrig, float freqBase) {
    Tensor *r = like(a);
    const float floats[6] = {freqBase, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    r->opParams[1] = nDims;
    r->opParams[2] = mode;
    r->opParams[4] = nCtxOrig;
    std::memcpy(r->opParams + 5, floats, sizeof(floats));
    r->op = "ROPE";
    r->src[0] = a, r->src[1] = positions;
    return r;
  }
  Tensor *view(const Tensor *a, std::initializer_list<int64_t> ne,
               const size_t (&nb)[4], size_t offset) {
    Tensor *r = tensor(a->type, ne, nb, a, offset);
    std::memcpy(r->opParams, &offset, sizeof(offset));
    r->op = "VIEW";
    r->src[0] = a;
    return r;
  }
  Tensor *view2d(const Tensor *a, int64_t ne0, int64_t ne1, size_t nb1,
                 size_t offset) {
    const size_t nb[4] = {typeSize(a->type), nb1, nb1 * ne1, nb1 * ne1};
    return view(a, {ne0, ne1}, nb, offset);
  }
  Tensor *view3d(const Tensor *a, int64_t ne0, int64_t ne1, int64_t ne2,
                 size_t nb1, size_t nb2, size_t offset) {
    const size_t nb[4] = {typeSize(a->type), nb1, nb2, nb2 * ne2};
    return view(a, {ne0, ne1, ne2}, nb, offset);
  }
  Tensor *permute(const Tensor *a, int a0, int a1, int a2, int a3) {
    Tensor *r = viewOf(a);
    const int axes[4] = {a0, a1, a2, a3};
    for (int i = 0; i < 4; ++i) {
      r->ne[axes[i]] = a->ne[i];
      r->nb[axes[i]] = a->nb[i];
      r->opParams[i] = axes[i];
    }
    r->op = "PERMUTE";
    r->src[0] = a;
    return r;
  }
  Tensor *setRows(const Tensor *a, const Tensor *b, const Tensor *c) {
    Tensor *r = viewOf(a);
    r->op = "SET_ROWS";
    r->src[0] = b, r->src[1] = c, r->src[2] = a;
    return r;
  }
  Tensor *flashAttn(const Tensor *q, const Tensor *k, const Tensor *v,
                    const Tensor *mask, float scale) {
    Tensor *r = tensor(kF32, {v->ne[0], q->ne[2], q->ne[1], q->ne[3]});
    const float floats[3] = {scale, 0.0f, 0.0f};
    std::memcpy(r->opParams, floats, sizeof(floats));
    r->op = "FLASH_ATTN_EXT";
    r->src[0] = q, r->src[1] = k, r->src[2] = v, r->src[3] = mask;
    return r;
  }

  Tensor *reshape2d(const Tensor *a, int64_t ne0, int64_t ne1) {
    Tensor *r = tensor(a->type, {ne0, ne1}, nullptr, a);
    r->op = "RESHAPE";
    r->src[0] = a;
    return r;
  }
  /// ggml_soft_max: no mask, a scale of one.
  Tensor *softMax(const Tensor *a) {
    Tensor *r = like(a);
    const float floats[2] = {1.0f, 0.0f};
    std::memcpy(r->opParams, floats, sizeof(floats));
    r->op = "SOFT_MAX";
    r->src[0] = a;
    return r;
  }
  /// ggml_argsort, largest first.
  Tensor *argsortDescending(const Tensor *a) {
    Tensor *r = tensor(kI32, {a->ne[0], a->ne[1], a->ne[2], a->ne[3]});
    r->opParams[0] = 1; // GGML_SORT_ORDER_DESC
    r->op = "ARGSORT";
    r->src[0] = a;
    return r;
  }
  /// ggml_get_rows: F32 rows, or I32 ones of an I32 table.
  Tensor *getRows(const Tensor *a, const Tensor *b) {
    Tensor *r = tensor(a->type == kI32 ? kI32 : kF32,
                       {a->ne[0], b->ne[0], b->ne[1], b->ne[2]});
    r->op = "GET_ROWS";
    r->src[0] = a, r->src[1] = b;
    return r;
  }
  Tensor *sumRows(const Tensor *a) {
    Tensor *r = tensor(a->type, {1, a->ne[1], a->ne[2], a->ne[3]});
    r->op = "SUM_ROWS";
    r->src[0] = a;
    return r;
  }
  Tensor *div(const Tensor *a, const Tensor *b) {
    Tensor *r = like(a);
    r->op = "DIV";
    r->src[0] = a, r->src[1] = b;
    return r;
  }
  /// ggml_repeat_4d: `a` tiled to `ne`.
  Tensor *repeat(const Tensor *a, std::initializer_list<int64_t> ne) {
    Tensor *r = tensor(a->type, ne);
    r->op = "REPEAT";
    r->src[0] = a;
    return r;
  }
  /// ggml_fill_inplace: `value` into `a`'s own bytes.
  Tensor *fillInPlace(const Tensor *a, float value) {
    Tensor *r = viewOf(a);
    std::memcpy(r->opParams, &value, sizeof(value));
    r->op = "FILL";
    r->src[0] = a;
    return r;
  }
  /// ggml_cast: `a`'s elements as `type`, the copy its own destination.
  Tensor *cast(const Tensor *a, int32_t type) {
    Tensor *r = tensor(type, {a->ne[0], a->ne[1], a->ne[2], a->ne[3]});
    r->op = "CPY";
    r->src[0] = a, r->src[1] = r;
    return r;
  }
  /// ggml_pad: `rows` rows of zeros after the last.
  Tensor *padRows(const Tensor *a, int32_t rows) {
    Tensor *r =
        tensor(a->type, {a->ne[0], a->ne[1] + rows, a->ne[2], a->ne[3]});
    r->opParams[3] = rows;
    r->op = "PAD";
    r->src[0] = a;
    return r;
  }

  /// ggml_build_forward_expand's nodes: what `roots` compute, sources first.
  static std::vector<const Tensor *>
  forward(std::initializer_list<const Tensor *> roots) {
    std::vector<const Tensor *> nodes;
    std::unordered_set<const Tensor *> visited;
    std::function<void(const Tensor *)> visit = [&](const Tensor *t) {
      if (!visited.insert(t).second)
        return;
      for (const Tensor *source : t->src)
        if (source != nullptr)
          visit(source);
      if (t->op != "NONE")
        nodes.push_back(t);
    };
    for (const Tensor *root : roots)
      visit(root);
    return nodes;
  }
};

//===----------------------------------------------------------------------===//
// A split description, built as ggml-hip builds it
// (ggml-cuda/hipep/split-desc.cpp)
//===----------------------------------------------------------------------===//

struct SplitDescBuilder {
  std::vector<hipep_backend_tensor_desc> tensors;
  std::vector<const Tensor *> originals;
  std::unordered_map<const Tensor *, int32_t> index;
  /// Weights and caches by name: on the CPU no buffer says so.
  std::unordered_set<std::string> weights;
  std::unordered_set<std::string> caches;

  hipep_backend_split_desc desc() const {
    hipep_backend_split_desc d{};
    d.abi = HIPEP_BACKEND_ABI_VERSION;
    d.tensor_size = sizeof(hipep_backend_tensor_desc);
    d.ggml_version = 10000; // ggml 1.0.0
    d.tensors = tensors.data();
    d.n_tensors = tensors.size();
    return d;
  }

  hipep_backend_tensor_desc leafDesc(const Tensor *t) const {
    hipep_backend_tensor_desc d{};
    d.op = "NONE";
    d.name = t->name.c_str();
    d.type = t->type;
    for (int i = 0; i < 4; ++i) {
      d.ne[i] = t->ne[i];
      d.nb[i] = t->nb[i];
    }
    for (int32_t &s : d.src)
      s = -1;
    d.view_src = -1;
    d.flags = t->flags | 16; // GGML_TENSOR_FLAG_COMPUTE
    d.role = weights.count(t->name)  ? HIPEP_BACKEND_ROLE_WEIGHT
             : caches.count(t->name) ? HIPEP_BACKEND_ROLE_KV_CACHE
                                     : HIPEP_BACKEND_ROLE_NODE;
    return d;
  }
  void setOp(hipep_backend_tensor_desc &d, const Tensor *t, const int32_t *src,
             int32_t view) {
    d.op = t->op.c_str();
    std::memcpy(d.op_params, t->opParams, sizeof(d.op_params));
    for (int i = 0; i < hip::ggml::kMaxSources; ++i)
      d.src[i] = src[i];
    d.view_src = view;
    d.view_offs = t->viewOffs;
  }
  int32_t push(const Tensor *t, hipep_backend_tensor_desc d) {
    const int32_t i = static_cast<int32_t>(tensors.size());
    for (int32_t &s : d.src)
      if (s == -2)
        s = i;
    tensors.push_back(d);
    originals.push_back(t);
    index.emplace(t, i);
    return i;
  }
  int32_t addSource(const Tensor *t,
                    const std::unordered_set<const Tensor *> &nodes) {
    if (t == nullptr)
      return -1;
    if (auto found = index.find(t); found != index.end())
      return found->second;
    // ggml-hipep's rule: any view of an outside tensor, ggml_view_tensor's
    // op-NONE alias included, stays a view.
    if (t->viewSrc != nullptr && nodes.count(t) == 0)
      return addTensor(t, nodes, false);
    return push(t, leafDesc(t));
  }
  int32_t addTensor(const Tensor *t,
                    const std::unordered_set<const Tensor *> &nodes,
                    bool node) {
    int32_t src[hip::ggml::kMaxSources];
    for (int i = 0; i < hip::ggml::kMaxSources; ++i)
      src[i] = t->src[i] == t ? -2 : addSource(t->src[i], nodes);
    const int32_t view = addSource(t->viewSrc, nodes);
    hipep_backend_tensor_desc d = leafDesc(t);
    setOp(d, t, src, view);
    d.in_split = node;
    d.exported = node;
    return push(t, d);
  }

  /// The split: `nodes`, in order.
  SplitDescBuilder(const std::vector<const Tensor *> &nodes,
                   std::unordered_set<std::string> weightNames = {},
                   std::unordered_set<std::string> cacheNames = {})
      : weights(std::move(weightNames)), caches(std::move(cacheNames)) {
    const std::unordered_set<const Tensor *> set(nodes.begin(), nodes.end());
    for (const Tensor *n : nodes)
      addTensor(n, set, true);
  }

  int32_t indexOf(const Tensor *t) const {
    auto found = index.find(t);
    return found == index.end() ? -1 : found->second;
  }
};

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

/// A recurrent state's step (llama.cpp's build_rs): a cell zeroed, the kept
/// states copied into rows of it, and a copy of no states last. Each write
/// of whole rows is the state with them replaced (ggml.store); the write of
/// nothing leaves it as it was, the state the step hands on.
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
  // MulMatToHip refuses another precision or a hint whatever the weight, so
  // the backend never admits them (GLM4 and JAIS2 ask for F32 precision).
  Tensor *precise = c.mulMat(a, b);
  precise->opParams[0] = 10; // GGML_PREC_F32
  check(!supported(precise), "no product with F32 precision");
  Tensor *preciseQ40 = c.mulMat(q40, b);
  preciseQ40->opParams[0] = 10;
  check(!supportedWith(preciseQ40, q40), "no q4_0 product with F32 precision");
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
    operands.defaultPrecision = false;
    check(mlir::hip::packedMatmulRefusal(operands, accepts) ==
              llvm::StringRef("a precision other than the default"),
          "the shared admission refuses another precision");
    operands.defaultPrecision = true;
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
  Tensor *ids = c.tensor(kI32, {2, 3});
  check(supported(c.mulMatId(experts, routed, ids)),
        "the experts' products by packed experts");
  check(!supported(c.mulMatId(c.tensor(kF16, {256, 8, 4}), routed, ids)),
        "none by f16 experts (no lowering takes them)");
  check(!supported(c.mulMatId(experts, c.tensor(kF16, {256, 1, 3}), ids)),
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
  check(supported(c.softMax(b)) && supported(c.argsortDescending(b)) &&
            supported(c.sumRows(b)) && supported(c.div(b, c.sumRows(b))),
        "a router's softmax, sort, sum and division");
  Tensor *indices = c.tensor(kI32, {3});
  check(supported(c.getRows(b, indices)), "f32 rows");
  check(supported(c.getRows(c.tensor(kF16, {256, 8}), indices)),
        "f16 rows (a cache's), as f32");
  check(supported(c.getRows(c.tensor(kI32, {1, 8}), indices)),
        "i32 rows (positions of the rows a step keeps)");
  check(
      !supported(c.getRows(c.tensor(kI32, {1, 8, 2}), c.tensor(kI32, {3, 2}))),
      "no i32 rows per batch row");
  check(supported(c.repeat(c.tensor(kF32, {1, 4}), {16, 4})), "a repeat");
  check(supported(c.getRows(a, indices)), "a packed table's rows");
  check(!supported(
            c.getRows(c.tensor(kQ4K, {256, 8, 2}), c.tensor(kI32, {3, 2}))),
        "no rows of a packed table per batch row");
  check(supported(c.cast(indices, kF32)), "i32 ids as f32 (ggml_cast)");
  check(supported(c.fillInPlace(c.viewOf(b), 0.0f)), "a state's cell zeroed");
  check(supported(c.fillInPlace(c.viewOf(c.tensor(kF16, {256, 4})), 0.0f)),
        "an f16 fill (an attention mask)");
  check(!supported(c.fillInPlace(c.viewOf(c.tensor(kI32, {256, 4})), 0.0f)),
        "no i32 fill (the lowering has none)");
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
  testReshapeFixesWidth();
  testMergedViewFixesHeads();
  testRoutingSymbols();
  testViewsBoundSymbol();
  testUnmarkedResults();
  testRecurrentStateWrites();
  testEmptyViews();
  testRearrangedStateRows();
  testColumnRowWrites();
  testCastIsItsOwnDestination();
  testPartialRowWrites();
  testDescriptionOrder();
  testDynamicSignature();
  testCompiledShapesFit();
  testSupportedOps();
  testTypeTable();
  if (failures != 0) {
    std::printf("%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("  all checks passed\n");
  return 0;
}
