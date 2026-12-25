/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ggml_graph_builder.h - ggml graphs as a backend sees them ----------===//
//
// Graphs built as ggml builds them (ggml.c's constructors, on no device) and
// their split descriptions as ggml-hip hands them to libhipep_backend
// (hipep_backend.h). Shared by the backend's tests.
//===----------------------------------------------------------------------===//

#ifndef HIPEP_BACKEND_TEST_GGML_GRAPH_BUILDER_H
#define HIPEP_BACKEND_TEST_GGML_GRAPH_BUILDER_H

#include "hipep_backend.h"

#include "hip/Frontend/Ggml/GgmlTensor.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hipep_backend_test {

using hip::ggml::Tensor;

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
  Tensor *pool1d(const Tensor *input, int32_t kind, int32_t kernel) {
    Tensor *result = tensor(input->type, {input->ne[0] / kernel, input->ne[1],
                                          input->ne[2], input->ne[3]});
    result->opParams[0] = kind;
    result->opParams[1] = kernel;
    result->opParams[2] = kernel;
    result->op = "POOL_1D";
    result->src[0] = input;
    return result;
  }
  Tensor *unary(const Tensor *input, int32_t kind) {
    Tensor *result = like(input);
    result->opParams[0] = kind;
    result->op = "UNARY";
    result->src[0] = input;
    return result;
  }
  Tensor *function(const char *operation, const Tensor *input) {
    Tensor *result = like(input);
    result->op = operation;
    result->src[0] = input;
    return result;
  }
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
  /// ggml_gated_delta_net_ext of one kept state, replaying the pending
  /// tokens `pk`, `pv`, `pgb` (the gates, then the betas) when given.
  Tensor *gatedDeltaNet(const Tensor *q, const Tensor *k, const Tensor *v,
                        const Tensor *g, const Tensor *b, const Tensor *s,
                        const Tensor *pk = nullptr, const Tensor *pv = nullptr,
                        const Tensor *pgb = nullptr,
                        const Tensor *counts = nullptr, bool keep = false) {
    const int64_t width = v->ne[0], heads = v->ne[1], tokens = v->ne[2],
                  sequences = v->ne[3];
    Tensor *r =
        tensor(kF32, {width * heads, tokens * sequences + width * sequences});
    r->op = "GATED_DELTA_NET";
    r->opParams[0] = 1;
    const Tensor *sources[] = {q, k, v, g, b, s, pk, pv, pgb, counts};
    for (int i = 0; i < 10; ++i)
      r->src[i] = sources[i];
    if (pk != nullptr) {
      r->opParams[1] = static_cast<int32_t>(pk->ne[2]);
      r->opParams[2] = keep ? 1 : 0;
    }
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
    if (t->viewSrc != nullptr && t->op != "NONE" && nodes.count(t) == 0)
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

} // namespace hipep_backend_test

#endif // HIPEP_BACKEND_TEST_GGML_GRAPH_BUILDER_H
