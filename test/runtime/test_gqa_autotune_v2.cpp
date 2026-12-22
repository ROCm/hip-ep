/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// GPU-free boundary checks use the real loader and a small valid versioned
// table.
#include "gqa_autotune.h"
#include "gqa_autotune_generated.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace fbs = hipdnn_ep::gqa_autotune::fbs;
static std::vector<unsigned char> fixture() {
  flatbuffers::FlatBufferBuilder b;
  using K = fbs::GqaConfigKind;
  using P = fbs::GqaPhase;
  using D = fbs::GqaHeadDim;
  using T = fbs::GqaKvDtype;
  const std::vector<fbs::GqaTuneConfig> configs = {
      {K::Decode, 0, 16, 0, 0, 0, 0},       {K::Prefill, 0, 32, 3, 0, 0, 2},
      {K::DecodeStream, 0, 0, 6, 0, 0, 0},  {K::DecodeStream, 0, 0, 3, 0, 0, 0},
      {K::Prefill, 0, 32, 6, 0, 0, 2},      {K::Prefill, 0, 32, 2, 0, 0, 4},
      {K::PrefillSliced, 0, 32, 6, 0, 0, 2}};
  const std::vector<fbs::GqaTunePoint> points = {
      {P::Decode, D::D256, T::Fp16, 0, 32, 24, 4, 1, 1, 2008},
      {P::PrefillV8x, D::D256, T::Fp16, 1, 0, 24, 4, 1, 512, 512}};
  const std::vector<fbs::GqaTunePointV2> v2 = {
      {P::Decode, D::D256, T::Fp16, 2, 5, 24, 4, 1, 1, 2008, 0},
      {P::Decode, D::D256, T::Fp16, 3, 2, 24, 4, 1, 1, 2008, 4096},
      {P::Decode, D::D256, T::Fp16, 2, 64, 24, 4, 1, 1, 17, 0},
      {P::PrefillV8x, D::D256, T::Fp16, 4, 0, 24, 4, 1, 512, 512, 0},
      {P::PrefillV8x, D::D256, T::Fp16, 5, 0, 24, 4, 1, 512, 512, 17},
      {P::PrefillV8x, D::D256, T::Fp16, 6, 1, 24, 4, 1, 512, 16384, 0}};
  const auto cs = b.CreateVectorOfStructs(configs);
  const auto ps = b.CreateVectorOfStructs(points);
  const auto vs = b.CreateVectorOfStructs(v2);
  const auto arch = b.CreateString("gfx1151");
  const auto abi = b.CreateString("gqa-v4");
  fbs::GqaAutotuneLutBuilder root(b);
  root.add_schema_version(10);
  root.add_gpu_arch(arch);
  root.add_kernel_abi(abi);
  root.add_configs(cs);
  root.add_points(ps);
  root.add_v2_points(vs);
  fbs::FinishGqaAutotuneLutBuffer(b, root.Finish());
  return {b.GetBufferPointer(), b.GetBufferPointer() + b.GetSize()};
}
static const auto data = fixture();
extern "C" const unsigned char *const kGqaLutBlobs[] = {data.data()};
extern "C" const size_t kGqaLutBlobSizes[] = {data.size()};
extern "C" const size_t kGqaLutBlobCount = 1;

#define CHECK(expr)                                                            \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);     \
      return 1;                                                                \
    }                                                                          \
  } while (0)
int main() {
#ifdef _WIN32
  _putenv_s("HIPDNN_EP_GQA_ARCH", "gfx1151");
#else
  setenv("HIPDNN_EP_GQA_ARCH", "gfx1151", 1);
#endif
  using namespace hipdnn_ep;
  void *policy = hip_gqa_autotune_create("lookup");
  CHECK(hip_gqa_autotune_table_loaded());
  CHECK(hip_gqa_autotune_invalid_points() == 0);
  GqaDecodeRequest d{0, 1, 24, 4, 256, 2008, 64, 0};
  GqaDecodeResult old{};
  hip_gqa_autotune_resolve_decode(policy, &d, &old);
  CHECK(!old.config.use_wmma && old.config.bkv == 16 &&
        old.config.splits == 32);
  GqaDecodeResultV2 n{};
  hip_gqa_autotune_resolve_decode_v2(policy, &d, &n);
  CHECK(n.source == GqaTuneSource::Exact &&
        n.config.route == HIP_GQA_DECODE_STREAM);
  CHECK(n.config.hb == 6 && n.config.splits == 5 && n.config.bkv == 0);
  d.local_window = 4096;
  hip_gqa_autotune_resolve_decode_v2(policy, &d, &n);
  CHECK(n.config.route == HIP_GQA_DECODE_STREAM && n.config.hb == 3 &&
        n.config.splits == 2);
  d.local_window = 2048;
  hip_gqa_autotune_resolve_decode_v2(policy, &d, &n);
  CHECK(n.config.route == HIP_GQA_DECODE_LEGACY && n.config.splits == 32);
  d.local_window = 0;
  d.effective_skv = 17;
  hip_gqa_autotune_resolve_decode_v2(policy, &d, &n);
  CHECK(n.config.route == HIP_GQA_DECODE_STREAM && n.config.splits == 2);
  GqaPrefillRequest p{GqaPrefillVariant::V8x, 1, 24, 4, 256, 512, 512, 0};
  GqaPrefillResultV2 f{};
  hip_gqa_autotune_resolve_prefill_v2(policy, &p, &f);
  CHECK(f.source == GqaTuneSource::Exact && f.config.hb == 6 && f.sliced == 0);
  p.local_window = 17;
  hip_gqa_autotune_resolve_prefill_v2(policy, &p, &f);
  CHECK(f.source == GqaTuneSource::Exact && f.config.hb == 2 &&
        f.config.nd == 4);
  p.local_window = 0;
  p.seq_kv = 16384;
  hip_gqa_autotune_resolve_prefill_v2(policy, &p, &f);
  CHECK(f.sliced == 1 && f.config.hb == 6);
  p.local_window = 1024;
  hip_gqa_autotune_resolve_prefill_v2(policy, &p, &f);
  CHECK(f.sliced == 0);
  hip_gqa_autotune_destroy(policy);
  std::puts("GQA versioned LUT boundary checks PASS");
  return 0;
}
