/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include <hip/hip_runtime.h>
#include "paged_attention_autotune.h"
#include "paged_attention_runtime_key.h"
#include "paged_attention_autotune_generated.h"
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include <map>
#include <set>
extern "C" const unsigned char* const kPagedAttentionLutBlobs[];
extern "C" const size_t kPagedAttentionLutBlobSizes[];
extern "C" const size_t kPagedAttentionLutBlobCount;
namespace hipdnn_ep {
namespace {
namespace fbs=hipdnn_ep::paged_attention_autotune::fbs;
struct RuntimePoint {
 detail::PagedRuntimeLookupShape shape;
 GqaPagedConfig config;
 std::string key;
};
struct Loaded {
 std::map<std::string,GqaPagedConfig> configs;
 std::vector<RuntimePoint> runtime_points;
 std::string status="absent";
 size_t points=0;
};
void logResolution(const std::string& query,const char* source,
    const std::string& measured,const GqaPagedConfig& c) {
 static const bool enabled=[] {
  const char* value=std::getenv("HIPDNN_PAGED_ATTENTION_LUT_LOG");
  return value&&std::strcmp(value,"0")&&*value;
 }();
 if(enabled)std::printf("[paged-lut-resolve] source=%s query=%s measured=%s splits=%d bkv=%d hb=%d qw=%d mt=%d nd=%d\n",
     source,query.c_str(),measured.c_str(),c.splits,c.bkv,c.hb,c.qw,c.mt,c.nd);
}
bool equal(const flatbuffers::String* s,const char* value){return s&&s->str()==value;}
Loaded load() {
 Loaded out;int device=0;hipDeviceProp_t props{};
 if(hipGetDevice(&device)!=hipSuccess||hipGetDeviceProperties(&props,device)!=hipSuccess){out.status="device-query-failed";return out;}
 std::string arch=props.gcnArchName;arch=arch.substr(0,arch.find(':'));
 for(size_t i=0;i<kPagedAttentionLutBlobCount;++i){
  flatbuffers::Verifier verifier(kPagedAttentionLutBlobs[i],kPagedAttentionLutBlobSizes[i]);
  if(!fbs::VerifyPagedAttentionLutBuffer(verifier)){out.status="corrupt";continue;}
  const auto* doc=fbs::GetPagedAttentionLut(kPagedAttentionLutBlobs[i]);
  if(doc->schema_version()!=2||!equal(doc->kernel_abi(),"paged_fp16_pshd_v2")||!equal(doc->op(),"paged_attention")||
     !equal(doc->layout(),"PSHD")||!equal(doc->dtype(),"Fp16")||!equal(doc->gpu_arch(),arch.c_str())){out.status="incompatible";continue;}
  std::map<std::string,GqaPagedConfig> configs;
  std::set<std::string> native_shapes;
  bool duplicate=false,invalid_alias=false;
  auto bind=[&](const std::string& key,const GqaPagedConfig& c) {
   auto old=configs.find(key);
   if(old==configs.end()){configs.emplace(key,c);return;}
   const auto& v=old->second;
   if(v.splits!=c.splits||v.bkv!=c.bkv||v.hb!=c.hb||v.qw!=c.qw||v.mt!=c.mt||v.nd!=c.nd)duplicate=true;
  };
  if(doc->points())for(const auto* p:*doc->points()){
   if(!p->shape()||!p->phase()||p->shape()->str().rfind(p->phase()->str()+"_",0)!=0||
      !doc->configs_v2()||p->config()>=doc->configs_v2()->size()){out.status="invalid-point";continue;}
   const auto* c=doc->configs_v2()->Get(p->config());
   const GqaPagedConfig value={c->splits(),c->bkv(),c->hb(),c->qw(),c->mt(),c->nd()};
   if(!native_shapes.insert(p->shape()->str()).second)duplicate=true;
   bind(p->shape()->str(),value);
   if(const auto* alias=p->runtime_shape())if(alias->size()){
    if(alias->str().rfind(p->phase()->str()+"_model_",0)!=0)invalid_alias=true;
    else bind(alias->str(),value);
   }
  }
  if(duplicate){out.status="duplicate-key";continue;}
  if(invalid_alias){out.status="invalid-runtime-key";continue;}
  out.points=native_shapes.size();
  out.configs=std::move(configs);
  for(const auto& item:out.configs) {
   detail::PagedRuntimeLookupShape shape;
   if(detail::pagedParseRuntimeLookupKey(item.first.c_str(),shape))
    out.runtime_points.push_back({shape,item.second,item.first});
  }
  out.status="compatible";break;
 }
 std::printf("[paged-lut] arch=%s status=%s points=%zu keys=%zu schema=2 abi=paged_fp16_pshd_v2 layout=PSHD dtype=Fp16\n",arch.c_str(),out.status.c_str(),out.points,out.configs.size());
 return out;
}
}
PagedAttentionResult resolvePagedAttention(const hip_paged_attention_f16_desc& d,const std::string& shape) {
 static const Loaded table=load();
 const auto it=table.configs.find(shape);
 if(it!=table.configs.end()) {
  if(gqa_paged_config_valid(d,it->second)) {
   logResolution(shape,"lookup:exact",it->first,it->second);
   return {it->second,"lookup:exact"};
  }
  const auto fallback=gqa_paged_default(d);
  logResolution(shape,"fallback:invalid-config",it->first,fallback);
  return {fallback,"fallback:invalid-config"};
 }
 detail::PagedRuntimeLookupShape query;
 if(detail::pagedParseRuntimeLookupKey(shape.c_str(),query)) {
  const RuntimePoint* best=nullptr;
  double best_distance=std::numeric_limits<double>::infinity();
  double best_capacity=std::numeric_limits<double>::infinity();
  for(const auto& point:table.runtime_points) {
   double distance=0,capacity=0;
   if(!detail::pagedRuntimeNearestDistance(query,point.shape,distance,capacity)||
      !gqa_paged_config_valid(d,point.config))continue;
   if(distance<best_distance || (distance==best_distance&&capacity<best_capacity)) {
    best=&point;best_distance=distance;best_capacity=capacity;
   }
  }
  if(best) {
   logResolution(shape,"lookup:nearest",best->key,best->config);
   return {best->config,"lookup:nearest"};
  }
 }
 const auto fallback=gqa_paged_default(d);
 const std::string source="fallback:"+table.status;
 logResolution(shape,source.c_str(),"none",fallback);
 return {fallback,source};
}
int preparePagedAttention(void* stream,const hip_paged_attention_f16_desc& d,
    void* workspace,size_t bytes,const std::string& shape,bool online_only,PagedAttentionResult* result) {
 if(!result)return HIP_PAGED_ATTENTION_INVALID_ARGUMENT;
 auto resolution=online_only?PagedAttentionResult{gqa_paged_default(d),"online"}:resolvePagedAttention(d,shape);
 if(!online_only&&resolution.source.rfind("lookup:",0)==0){*result=resolution;return 0;}
 GqaPagedConfig selected{};
 const int rc=hip_paged_attention_f16_prepare_v2(stream,&d,workspace,bytes,&selected,sizeof(selected));
 if(rc)return rc;
 *result={selected,resolution.source+"->autotune:production-prepare"};return 0;
}

}
