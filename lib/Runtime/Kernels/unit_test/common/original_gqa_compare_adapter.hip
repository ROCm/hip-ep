/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Exact original production source is supplied as FLASH_SOURCE at build.
// Namespace/symbol isolation and read-only config diagnostics change no math.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>
#include <sstream>
#define hip_gqa_rope hipdnn_original_hip_gqa_rope
#define hip_gqa_transpose_mid_dims hipdnn_original_hip_gqa_transpose_mid_dims
#define hip_gqa_kv_cache_append hipdnn_original_hip_gqa_kv_cache_append
#define hip_gqa_kv_cache_concat hipdnn_original_hip_gqa_kv_cache_concat
#define hip_gqa_dequant_kv_i8_to_fp16 hipdnn_original_hip_gqa_dequant_kv_i8_to_fp16
#define hip_gqa_expand_kv hipdnn_original_hip_gqa_expand_kv
#define hip_gqa_split_qkv hipdnn_original_hip_gqa_split_qkv
#define hip_gqa_causal_mask hipdnn_original_hip_gqa_causal_mask
#define hip_gqa_causal_mask_f32 hipdnn_original_hip_gqa_causal_mask_f32
#define hip_gqa_add_attention_bias_f32 hipdnn_original_hip_gqa_add_attention_bias_f32
#define hip_gqa_bias_key_extent hipdnn_original_hip_gqa_bias_key_extent
#define hip_gqa_softmax_f32_to_f16 hipdnn_original_hip_gqa_softmax_f32_to_f16
#define hip_gqa_softmax_f32_to_f32 hipdnn_original_hip_gqa_softmax_f32_to_f32
#define hip_gqa_softmax_f32_to_out_biased hipdnn_original_hip_gqa_softmax_f32_to_out_biased
#define hip_gqa_softmax_inplace hipdnn_original_hip_gqa_softmax_inplace
#define hip_gqa_flash_decode hipdnn_original_hip_gqa_flash_decode
#define hip_gqa_flash_decode_configured hipdnn_original_hip_gqa_flash_decode_configured
#define hip_gqa_flash_decode_configured_v2 hipdnn_original_hip_gqa_flash_decode_configured_v2
#define hip_gqa_decode_stream_candidates hipdnn_original_hip_gqa_decode_stream_candidates
#define hip_gqa_flash_decode_online_v2 hipdnn_original_hip_gqa_flash_decode_online_v2
#define hip_gqa_flash_decode_fused_copy hipdnn_original_hip_gqa_flash_decode_fused_copy
#define hip_gqa_flash_prefill_v2 hipdnn_original_hip_gqa_flash_prefill_v2
#define hip_gqa_flash_prefill hipdnn_original_hip_gqa_flash_prefill
#define hip_gqa_flash_prefill_v3_configured hipdnn_original_hip_gqa_flash_prefill_v3_configured
#define hip_gqa_prefill_workspace_size_v2 hipdnn_original_hip_gqa_prefill_workspace_size_v2
#define hip_gqa_flash_prefill_configured_v2 hipdnn_original_hip_gqa_flash_prefill_configured_v2
#define hip_gqa_flash_prefill_online_v2 hipdnn_original_hip_gqa_flash_prefill_online_v2
#define hip_gqa_fused_decode hipdnn_original_hip_gqa_fused_decode
#include "hip_custom_kernels.h"
#include "hip_arch_compat.h"
#include "debug_log.h"
#include "../../hip/autotune/gqa/gqa_autotune.h"
#include "original_gqa_source.h"
// Keep current Page helper declarations in the same namespace as the isolated
// production definitions. Global declarations make argument-dependent lookup
// ambiguous when the exact source also contains the Page backend.
namespace original_flash {
#include "gqa_paged_attention.h"
#include HIPDNN_ORIGINAL_GQA_SOURCE
}
// The optional new route forwards to the current linked production kernel.
// Legacy catalog/append/rotary arithmetic stays in the exact FLASH_SOURCE.
#undef hip_gqa_flash_decode_configured_v2
#undef hip_gqa_decode_stream_candidates
#undef hip_gqa_flash_decode_online_v2
#undef hip_gqa_prefill_workspace_size_v2
#undef hip_gqa_flash_prefill_configured_v2
#undef hip_gqa_flash_prefill_online_v2
#include "ut_gqa_rank.h"
extern "C" int hip_gqa_decode_stream_candidates(int,int,int,int,int,int,hip_gqa_decode_config_v2*,int);
using GqaPagedConfig = original_flash::GqaPagedConfig;
static thread_local std::string original_forced_config;
extern "C" const char* hipdnn_ut_original_config() {
  if(!original_forced_config.empty())return original_forced_config.c_str();
  static thread_local std::string value;std::ostringstream out;
  for(const auto& p:original_flash::g_flash_decode_cache){const auto& c=p.second;out<<"decode:key="<<p.first<<";wmma="<<int(c.use_wmma)<<";splits="<<c.splits<<";bkv="<<c.bkv<<"|";}
  for(const auto& p:original_flash::g_v6x_cfg_cache){const auto& c=p.second;out<<"v6x:key="<<p.first<<";hb="<<c.hb<<";qw="<<c.qw<<";mt="<<c.mt<<";bkv="<<c.bkv<<"|";}
  for(const auto& p:original_flash::g_v8x_cfg_cache){const auto& c=p.second;out<<"v8x:key="<<p.first<<";nd="<<c.nd<<";hb="<<c.hb<<";bkv="<<c.bkv<<"|";}
  value=out.str();return value.c_str();
}

extern "C" int hipdnn_ut_original_prefill_configured(const void* Q,const void* K,const void* V,void* O,
    int B,int H,int G,int sq,int skv,int D,int capacity,int past,float scale,int window,const GqaPagedConfig* c) {
  original_forced_config="fixed:original:splits="+std::to_string(c->splits)+";bkv="+std::to_string(c->bkv)+";hb="+std::to_string(c->hb)+";qw="+std::to_string(c->qw)+";mt="+std::to_string(c->mt)+";nd="+std::to_string(c->nd);
  return original_flash::hipdnn_original_hip_gqa_flash_prefill_v3_configured(nullptr,Q,K,V,O,B,H,G,sq,skv,D,capacity,past,scale,window,nullptr,H,0,c->hb,c->qw,c->mt,c->bkv,c->nd,nullptr,0);
}
extern "C" int hipdnn_ut_original_decode_configured(const void* Q,const void* K,const void* V,void* O,void* partial,
    int B,int H,int G,int D,int skv,int capacity,float scale,const void* lengths,int window,const GqaPagedConfig* c) {
  const int bkv=D>=256?8:D==128||D==96?32:16;
  original_forced_config="fixed:original:wmma=0;splits="+std::to_string(c->splits)+";bkv="+std::to_string(bkv);
  return original_flash::hipdnn_original_hip_gqa_flash_decode_configured(nullptr,Q,K,V,O,partial,B,H,G,D,skv,capacity,64,scale,lengths,window,nullptr,0,HIP_KV_DTYPE_FP16,nullptr,nullptr,0,c->splits,bkv,nullptr,0);
}

#include "ut_original_gqa_compare.h"
// The current prefill entry shares the production arithmetic with Page.
// The original source remains available as route 0 for a fixed baseline.
extern "C" int hipdnn_ut_shared_prefill_workspace_size(int B,int H,int D,int sq,
    int capacity,int window,size_t* bytes) {
  return ::hip_gqa_prefill_workspace_size_v2(B,H,D,sq,capacity,window,bytes);
}
extern "C" int hipdnn_ut_original_native_prefill(const void* Q,const void* K,const void* V,
    void* O,void* workspace,size_t workspace_bytes,int B,int H,int G,int sq,int skv,
    int D,int capacity,int past,float scale,int window,const HipdnnUtOriginalConfig* c) {
  if(!c)return -1;
  const auto& g=c->geometry;
  if(!c->route)return hipdnn_ut_original_prefill_configured(Q,K,V,O,B,H,G,sq,skv,D,
      capacity,past,scale,window,&g);
  hip_gqa_prefill_config_v2 config{g.hb,g.qw,g.mt,g.bkv,g.nd,g.splits};
  int rc=-1;
  if(c->route==1)rc=::hip_gqa_flash_prefill_configured_v2(nullptr,Q,K,V,O,workspace,
      workspace_bytes,B,H,G,sq,skv,D,capacity,past,scale,window,&config,sizeof(config));
  else if(c->route==2)rc=::hip_gqa_flash_prefill_online_v2(nullptr,Q,K,V,O,workspace,
      workspace_bytes,B,H,G,sq,skv,D,capacity,past,scale,window,&config,sizeof(config));
  original_forced_config="shared-prefill:nd="+std::to_string(config.nd)+
      ";hb="+std::to_string(config.hb)+";bkv="+std::to_string(config.bkv)+
      ";sliced="+std::to_string(config.sliced);
  return rc;
}
extern "C" int hipdnn_ut_original_selected(int decode,int B,int H,int G,int D,int sq,int skv,int window,HipdnnUtOriginalConfig* out) {
  if(!out)return -1;
  if(decode){
    const int len=window>0?std::min(skv,window):skv;
    const auto it=original_flash::g_flash_decode_cache.find(original_flash::flashDecodeKey(B,H,G,D,len,false));
    if(it==original_flash::g_flash_decode_cache.end())return -1;
    *out={{it->second.splits,it->second.bkv,0,0,0,0},int(it->second.use_wmma)};
  }else{
    const auto key=original_flash::prefillTuneKey(D,sq,skv,H,G,window,false);
    if(D==256){auto it=original_flash::g_v8x_cfg_cache.find(key);if(it==original_flash::g_v8x_cfg_cache.end())return -1;const auto& c=it->second;*out={{0,c.bkv,c.hb,0,0,c.nd},0};}
    else{auto it=original_flash::g_v6x_cfg_cache.find(key);if(it==original_flash::g_v6x_cfg_cache.end())return -1;const auto& c=it->second;*out={{0,c.bkv,c.hb,c.qw,c.mt,0},0};}
  }
  return 0;
}
extern "C" int hipdnn_ut_original_candidates(int decode,int H,int G,int D,int skv,int window,
    HipdnnUtOriginalConfig* output,int capacity) {
  std::vector<HipdnnUtOriginalConfig> values;
  if(decode) {
    int splits[7],n=0;
    const int len=window>0?std::min(skv,window):skv;
    original_flash::flashDecodeCandidateSplits(len,64,splits,n);
    const bool wmma_ok=original_flash::flash_decode_wmma_supported(D,H/G);
    for(int wmma : {0,1}) {
      if(wmma&&!wmma_ok)continue;
      const int nb=wmma&&D==64?2:1;
      for(int bi=0;bi<nb;++bi)for(int i=0;i<n;++i) {
        const int bkv=bi?32:16;
        if(!original_flash::flashDecodeTallTileUseful(bkv,len,splits[i]))continue;
        values.push_back({{splits[i],bkv,0,0,0,0},wmma});
      }
    }
#ifdef HIP_GQA_HAS_STREAM_V2
    if (D == 128 || D == 256) {
      hip_gqa_decode_config_v2 configs[2];
      const int length=window>0?std::min(skv,window):skv;
      const int count=::hip_gqa_decode_stream_candidates(1,H,G,D,length,64,configs,2);
      for(int i=0;i<count;++i)values.push_back({{configs[i].splits,0,configs[i].hb,0,0,0},0,HIP_GQA_DECODE_STREAM});
    }
#endif
  } else if(D==256) {
    original_flash::PrefillV8xCfg configs[original_flash::kPrefillV8xMaxCandidates];
    const int n=original_flash::prefillV8xCandidates(D,H,G,configs);
    for(int i=0;i<n;++i)values.push_back({{0,configs[i].bkv,configs[i].hb,0,0,configs[i].nd},0});
  } else {
    original_flash::PrefillV6xCfg configs[original_flash::kPrefillV6xMaxCandidates];
    const int n=original_flash::prefillV6xCandidates(D,H,G,window,configs);
    for(int i=0;i<n;++i)values.push_back({{0,configs[i].bkv,configs[i].hb,configs[i].qw,configs[i].mt,0},0});
  }
  if(!output)return int(values.size());
  if(capacity<int(values.size()))return -1;
  std::copy(values.begin(),values.end(),output);return int(values.size());
}
extern "C" int hipdnn_ut_original_native_decode(const void* Q,const void* K,const void* V,void* O,void* partial,
    int B,int H,int G,int D,int skv,int capacity,float scale,const void* lengths,int window,const HipdnnUtOriginalConfig* c) {
  const auto& g=c->geometry;
#ifdef HIP_GQA_HAS_STREAM_V2
  if (c->route == 2) {
    hip_gqa_decode_config_v2 selected{};
    const int rc=::hip_gqa_flash_decode_online_v2(nullptr,Q,K,V,O,partial,
        B,H,G,D,skv,capacity,64,scale,lengths,window,&selected,sizeof(selected));
    original_forced_config="online:shared:route="+std::to_string(selected.route)+
        ";wmma="+std::to_string(selected.use_wmma)+";splits="+std::to_string(selected.splits)+
        ";bkv="+std::to_string(selected.bkv)+";hb="+std::to_string(selected.hb);
    return rc;
  }
  if (c->route == HIP_GQA_DECODE_STREAM) {
    const hip_gqa_decode_config_v2 config{HIP_GQA_DECODE_STREAM, c->wmma, g.splits, g.bkv, g.hb};
    original_forced_config="fixed:stream:splits="+std::to_string(g.splits)+";hb="+std::to_string(g.hb);
    return ::hip_gqa_flash_decode_configured_v2(nullptr,Q,K,V,O,partial,
        B,H,G,D,skv,capacity,64,scale,lengths,window,nullptr,0,HIP_KV_DTYPE_FP16,
        nullptr,nullptr,nullptr,0,&config,sizeof(config));
  }
#endif
  if (c->route != 0) return -1;
  original_forced_config="fixed:original:wmma="+std::to_string(c->wmma)+";splits="+std::to_string(g.splits)+";bkv="+std::to_string(g.bkv);
  return original_flash::hipdnn_original_hip_gqa_flash_decode_configured(nullptr,Q,K,V,O,partial,B,H,G,D,skv,capacity,64,scale,lengths,window,nullptr,0,HIP_KV_DTYPE_FP16,nullptr,nullptr,c->wmma,g.splits,g.bkv,nullptr,0);
}

extern "C" int hipdnn_ut_original_config_valid(int decode,int H,int G,int D,int skv,
    int window,const HipdnnUtOriginalConfig* c) {
  if(!c||G<1||H<1||H%G)return 0;
  const auto& g=c->geometry;
#ifdef HIP_GQA_HAS_STREAM_V2
  if(decode&&c->route==2)return (D==128||D==256)&&!c->wmma&&
      !g.splits&&!g.bkv&&!g.hb&&!g.qw&&!g.mt&&!g.nd;
  if(decode&&c->route==HIP_GQA_DECODE_STREAM)
    return (D==128||D==256)&&c->wmma==0&&g.splits>=1&&g.splits<=64&&
      g.bkv==0&&original_flash::pagedStreamSupported(D,g.hb)&&(H/G)%g.hb==0&&
      !g.qw&&!g.mt&&!g.nd;
#endif
  if(!decode&&c->route==2)return D==256&&!c->wmma&&!g.splits&&!g.bkv&&
      !g.hb&&!g.qw&&!g.mt&&!g.nd;
  if(!decode&&c->route==1) {
    const bool extra=g.nd==2&&g.hb==6&&(g.bkv==16||g.bkv==32)&&(H/G)%6==0;
    const original_flash::PrefillV8xCfg cfg{g.nd,g.hb,g.bkv};
    return D==256&&!c->wmma&&!g.qw&&!g.mt&&
        (g.splits==0||(g.splits==1&&window<=0&&skv>8192))&&
        (extra||original_flash::prefillV8xBuilt(D,H,G,cfg));
  }
  if(c->route)return 0;
  const int n=hipdnn_ut_original_candidates(decode,H,G,D,skv,window,nullptr,0);
  std::vector<HipdnnUtOriginalConfig> configs(n);
  if(hipdnn_ut_original_candidates(decode,H,G,D,skv,window,configs.data(),n)!=n)return 0;
  for(auto x:configs){
    if(decode){if(g.splits<1||g.splits>64)continue;x.geometry.splits=g.splits;}
    const auto& a=x.geometry;
    if(x.route==c->route&&x.wmma==c->wmma&&a.splits==g.splits&&a.bkv==g.bkv&&a.hb==g.hb&&
       a.qw==g.qw&&a.mt==g.mt&&a.nd==g.nd)return 1;
  }
  return 0;
}
