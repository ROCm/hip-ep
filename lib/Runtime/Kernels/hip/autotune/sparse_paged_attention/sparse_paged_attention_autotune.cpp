/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "sparse_paged_attention_autotune.h"
#include "sparse_paged_attention_autotune_generated.h"
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <mutex>

extern "C" {
extern const unsigned char* const kSparsePagedAttentionLutBlobs[];
extern const size_t kSparsePagedAttentionLutBlobSizes[];
extern const size_t kSparsePagedAttentionLutBlobCount;
}
namespace hipdnn_ep {
namespace {
namespace fb=sparse_paged_lut;
struct Point {
  SparsePagedRequest shape;
  SparsePagedConfig config;
  std::string key;
};
struct Table {
  std::map<std::string,SparsePagedConfig> exact;
  std::vector<Point> points;
  std::string status="missing";
};
bool equal(const SparsePagedConfig& a,const SparsePagedConfig& b) {
  return a.waves==b.waves && a.splits==b.splits;
}
bool text(const flatbuffers::String* s,const char* expected) {
  return s && s->str()==expected;
}
Table load(int device) {
  Table out;
  hipDeviceProp_t props{};
  if(hipGetDeviceProperties(&props,device)!=hipSuccess) {
    out.status="device-unavailable";return out;
  }
  std::string arch=props.gcnArchName;
  arch=arch.substr(0,arch.find(':'));
  for(size_t i=0;i<kSparsePagedAttentionLutBlobCount;++i) {
    const auto* bytes=kSparsePagedAttentionLutBlobs[i];
    const size_t size=kSparsePagedAttentionLutBlobSizes[i];
    if(!bytes || size<8) continue;
    flatbuffers::Verifier verifier(bytes,size);
    if(!fb::VerifySparsePagedAttentionLutBuffer(verifier)) {
      out.status="invalid";continue;
    }
    const auto* root=fb::GetSparsePagedAttentionLut(bytes);
    if(!text(root->gpu_arch(),arch.c_str())) continue;
    if(root->schema_version()!=1 ||
       !text(root->kernel_abi(),"sparse_paged_fp16_pshd_v1") ||
       !text(root->op(),"sparse_paged_attention") ||
       !text(root->layout(),"PSHD") || !text(root->dtype(),"Fp16") ||
       !root->points() || !root->configs()) {
      out.status="incompatible";continue;
    }
    Table parsed;parsed.status="compatible";
    bool invalid=false;
    for(const auto* p:*root->points()) {
      if(!p->shape() || p->shape()->size()==0 ||
         !p->runtime_shape() || p->config()>=root->configs()->size()) {
        invalid=true;break;
      }
      SparsePagedRequest request{};
      const auto* c=root->configs()->Get(p->config());
      SparsePagedConfig config{c->waves(),c->splits()};
      if(!sparsePagedParseKey(p->runtime_shape()->c_str(),request) ||
         !sparsePagedConfigValid(request,config)) {
        invalid=true;break;
      }
      for(const std::string key:{p->shape()->str(),p->runtime_shape()->str()}) {
        const auto at=parsed.exact.emplace(key,config);
        if(!at.second && !equal(at.first->second,config)) invalid=true;
      }
      parsed.points.push_back({request,config,p->runtime_shape()->str()});
    }
    if(invalid) {out.status="invalid";continue;}
    out=std::move(parsed);break;
  }
  const char* log=std::getenv("HIPDNN_SPARSE_PAGED_ATTENTION_LUT_LOG");
  if(log && std::strcmp(log,"1")==0)
    std::printf("[sparse-paged-lut] arch=%s status=%s points=%zu keys=%zu\n",
                arch.c_str(),out.status.c_str(),out.points.size(),out.exact.size());
  return out;
}
std::shared_ptr<const Table> tableFor(int device) {
  static std::mutex mutex;
  static std::map<int,std::shared_ptr<const Table>> tables;
  std::lock_guard<std::mutex> guard(mutex);
  auto found=tables.find(device);
  if(found!=tables.end()) return found->second;
  auto table=std::make_shared<const Table>(load(device));
  tables.emplace(device,table);return table;
}
void log(const std::string& key,const char* source,const std::string& point,
         SparsePagedConfig config) {
  static const bool enabled=[] {
    const char* p=std::getenv("HIPDNN_SPARSE_PAGED_ATTENTION_LUT_LOG");
    return p && std::strcmp(p,"1")==0;
  }();
  if(enabled)
    std::printf("[sparse-paged-lut-resolve] source=%s key=%s point=%s "
                "waves=%d splits=%d\n",source,key.c_str(),point.c_str(),
                config.waves,config.splits);
}
} // namespace
SparsePagedResolution resolveSparsePagedAttention(const SparsePagedRequest& r,
                                                  int device) {
  const auto table=tableFor(device);
  const auto key=sparsePagedKey(r);
  const auto exact=table->exact.find(key);
  if(exact!=table->exact.end() && sparsePagedConfigValid(r,exact->second)) {
    log(key,"lookup:exact",exact->first,exact->second);
    return {exact->second,SparsePagedSource::Exact};
  }
  const Point* best=nullptr;
  double distance=std::numeric_limits<double>::infinity();
  for(const auto& p:table->points) {
    const auto& a=p.shape;
    if(a.batch!=r.batch || a.heads!=r.heads || a.kv_heads!=r.kv_heads ||
       a.dim!=r.dim || a.page_size!=r.page_size || a.zero_scale!=r.zero_scale ||
       (a.selected_capacity==0)!=(r.selected_capacity==0) ||
       (a.tokens==0)!=(r.tokens==0) || !sparsePagedConfigValid(r,p.config)) continue;
    const double dq=std::log2(double(std::max(1,r.tokens))/std::max(1,a.tokens));
    const double dk=std::log2(double(std::max(1,r.selected_capacity))/
                             std::max(1,a.selected_capacity));
    const double dc=std::log2(double(r.kv_capacity)/a.kv_capacity);
    const double candidate=dq*dq+dk*dk+dc*dc;
    if(candidate<distance) {distance=candidate;best=&p;}
  }
  if(best) {
    log(key,"lookup:nearest",best->key,best->config);
    return {best->config,SparsePagedSource::Nearest};
  }
  const auto fallback=sparsePagedDefault(r);
  log(key,table->status.c_str(),"none",fallback);
  return {fallback,SparsePagedSource::Missing};
}
} // namespace hipdnn_ep
