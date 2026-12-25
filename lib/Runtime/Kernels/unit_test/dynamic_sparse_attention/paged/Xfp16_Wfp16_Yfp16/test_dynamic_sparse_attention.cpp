/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hip_custom_kernels.h"
#include "sparse_paged_attention_autotune.h"
#include "../../../common/hip_adaptive_timing.h"
#include "../../../common/ut_gpu_execution_scope.h"
#include "../../../common/ut_rank_input.h"
#include "../../../common/ut_case_input.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#ifndef HIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS
// The source TU also contains nonpaged DSA's optional dense-GQA route. These
// fail-fast boundaries satisfy only that unused route's linker references;
// no GQA stub is reachable from SparsePagedAttention and none is a reference.
#include "gqa_autotune.h"
extern "C" int hip_gqa_autotune_mode(const void*) { std::abort(); }
extern "C" void hip_gqa_autotune_resolve_prefill(void*,
    const hipdnn_ep::GqaPrefillRequest*,hipdnn_ep::GqaPrefillResult*) {std::abort();}
extern "C" void hip_gqa_autotune_fallback_prefill(
    const hipdnn_ep::GqaPrefillRequest*,hipdnn_ep::GqaPrefillConfig*) {std::abort();}
extern "C" int hip_gqa_flash_prefill_v2(void*,const void*,const void*,const void*,
    void*,int,int,int,int,int,int,int,int,float) {std::abort();}
extern "C" int hip_gqa_flash_prefill_v3_configured(void*,const void*,const void*,
    const void*,void*,int,int,int,int,int,int,int,int,float,int,const void*,
    int,int,int,int,int,int,int,const void*,int) {std::abort();}
#ifdef HIPDNN_SPARSE_PAGED_LUT_EMBED
#include "lut_fb_path.h"
const unsigned char sparse_lut[]={
#embed HIPDNN_SPARSE_PAGED_LUT_FB
};
extern "C" const unsigned char* const kSparsePagedAttentionLutBlobs[1]={sparse_lut};
extern "C" const size_t kSparsePagedAttentionLutBlobSizes[1]={sizeof(sparse_lut)};
extern "C" const size_t kSparsePagedAttentionLutBlobCount=1;
#else
extern "C" const unsigned char* const kSparsePagedAttentionLutBlobs[1]={nullptr};
extern "C" const size_t kSparsePagedAttentionLutBlobSizes[1]={0};
extern "C" const size_t kSparsePagedAttentionLutBlobCount=0;
#endif
#endif

namespace timing=hipdnn_ep_test::timing;
namespace input=hipdnn_ep_test::input;
using hipdnn_ep::SparsePagedConfig;
using hipdnn_ep::SparsePagedRequest;
static const char* kLeaf="dynamic_sparse_attention/paged/Xfp16_Wfp16_Yfp16";
static void check(hipError_t x) {
  if(x!=hipSuccess)throw std::runtime_error(hipGetErrorString(x));
}
struct Case {
  int B=1,H=16,G=2,D=256,P=0,S=256,M=0,K=2048,alias=1;
  std::vector<int> q{1},past{8191},counts;
  std::string count_pattern="full",indices="random",map="permuted",error="none";
  float scale=0.0625f;
  unsigned seed=1223;
  std::string pin,sync="off";
};
static std::string list(const std::vector<int>& a) {
  std::string s;for(int x:a){if(!s.empty())s+='+';s+=std::to_string(x);}return s;
}
static std::vector<int> array(std::string s,bool signed_values=false) {
  std::replace(s.begin(),s.end(),'+',',');
  std::stringstream in(s);std::string part;std::vector<int> a;
  while(std::getline(in,part,','))a.push_back(int(input::integer(
      part,"array",signed_values?INT32_MIN:0,INT32_MAX)));
  if(a.empty() || s.empty() || s.back()==',')throw std::invalid_argument("empty array");
  return a;
}
static std::string number(float x) {
  char s[40];std::snprintf(s,sizeof(s),"%.9g",x);return s;
}
static void normalize(Case& c) {
  if(c.q.size()!=size_t(c.B)||c.past.size()!=size_t(c.B))
    throw std::invalid_argument("q/past must have B elements");
  if(c.B<1 || c.H<1 || c.G<1 || c.H%c.G || c.H/c.G>16 ||
      (c.D!=128&&c.D!=256) || c.S<1 || c.K<0)
    throw std::invalid_argument("unsupported scalar geometry");
  if(!(c.scale>=0)||!std::isfinite(c.scale))
    throw std::invalid_argument("scale must be finite and nonnegative");
  int64_t total=0,needed=0,max_blocks=1;
  for(int b=0;b<c.B;++b) {
    if(c.q[b]<0||c.past[b]<0)throw std::invalid_argument("negative request length");
    if(int64_t(c.past[b])+c.q[b]>INT32_MAX)
      throw std::invalid_argument("request length overflow");
    total+=c.q[b];const int64_t count=(int64_t(c.past[b])+c.q[b]+c.S-1)/c.S;
    max_blocks=std::max(max_blocks,count);needed+=count;
  }
  if(total>INT32_MAX || needed>INT32_MAX-4 || max_blocks>INT32_MAX ||
      int64_t(c.H)*c.D>INT32_MAX)throw std::invalid_argument("geometry overflow");
  if(!c.P)c.P=int(needed)+4;if(!c.M)c.M=int(max_blocks);
  if(c.P<needed || c.M<max_blocks)throw std::invalid_argument("pool/table too small");
  if(int64_t(c.P)*c.S>INT32_MAX || int64_t(c.M)*c.S>INT32_MAX ||
     uint64_t(c.P)*c.S*c.G*c.D*2>UINT32_MAX)
    throw std::invalid_argument("cache address limit");
  if(c.error!="none"&&c.error!="config"&&c.error!="workspace"&&
      c.error!="scale"&&c.error!="alignment")throw std::invalid_argument("unknown error probe");
  if(c.error=="workspace"&&hipdnn_ep::sparsePagedSplitCapacity(total,c.G,c.K)==1)
    throw std::invalid_argument("workspace probe requires split workspace");
  if(!c.counts.empty() && c.counts.size()!=size_t(total))
    throw std::invalid_argument("counts must have T elements");
  if(c.map!="identity"&&c.map!="permuted"&&c.map!="unmapped")
    throw std::invalid_argument("unknown map");
  if(c.indices!="ordered"&&c.indices!="random"&&c.indices!="duplicates"&&c.indices!="invalid"&&c.indices!="shuffled")
    throw std::invalid_argument("unknown indices");
  if(c.count_pattern!="full"&&c.count_pattern!="half"&&c.count_pattern!="one"&&
     c.count_pattern!="zero"&&c.count_pattern!="ragged"&&c.count_pattern!="causal")
    throw std::invalid_argument("unknown count pattern");
  if(c.sync!="off"&&c.sync!="control"&&c.sync!="readback")
    throw std::invalid_argument("sync diagnostic is off/control/readback");
  if(c.sync!="off" && c.pin.empty())
    throw std::invalid_argument("sync diagnostic requires the same explicit config on both sides");
}
static std::string describe_case(const Case& c) {
  return "B"+std::to_string(c.B)+"_H"+std::to_string(c.H)+"_G"+std::to_string(c.G)+
    "_D"+std::to_string(c.D)+"_P"+std::to_string(c.P)+"_S"+std::to_string(c.S)+
    "_M"+std::to_string(c.M)+"_q"+list(c.q)+"_past"+list(c.past)+
    "_k"+std::to_string(c.K)+"_counts"+(c.counts.empty()?c.count_pattern:list(c.counts))+
    "_indices"+c.indices+"_map"+c.map+"_alias"+std::to_string(c.alias)+
    "_scale"+number(c.scale)+"_seed"+std::to_string(c.seed)+"_error"+c.error+"_sync"+c.sync;
}
static SparsePagedRequest request(const Case& c) {
  return {c.B,std::accumulate(c.q.begin(),c.q.end(),0),c.H,c.G,c.D,c.S,c.K,c.scale==0,c.M*c.S};
}
static Case parse_single(int argc,char** argv,bool& single,int& coverage,bool& listing) {
  Case c;coverage=3;
  if(const char* e=std::getenv("HIPDNN_UT_COVERAGE"))
    coverage=int(input::integer(e,"coverage",1,3));
  for(int i=1;i<argc;++i) {
    const std::string key=argv[i],v=input::value(argc,argv,i);
    if(key=="--coverage"){coverage=int(input::integer(v,"coverage",1,3));continue;}
    if(key=="--list-cases"){listing=input::boolean(v,"list-cases");continue;}
    single=true;
    if(key=="--b")c.B=int(input::integer(v,"B",1));
    else if(key=="--h")c.H=int(input::integer(v,"H",1));
    else if(key=="--g")c.G=int(input::integer(v,"G",1));
    else if(key=="--d")c.D=int(input::integer(v,"D",1));
    else if(key=="--pages")c.P=int(input::integer(v,"pages",0));
    else if(key=="--page-size")c.S=int(input::integer(v,"page-size",1));
    else if(key=="--table-columns")c.M=int(input::integer(v,"columns",0));
    else if(key=="--max-selected")c.K=int(input::integer(v,"max-selected",0));
    else if(key=="--q-lens")c.q=array(v);
    else if(key=="--past")c.past=array(v);
    else if(key=="--counts")c.counts=array(v,true);
    else if(key=="--count-pattern")c.count_pattern=v;
    else if(key=="--indices")c.indices=v;
    else if(key=="--map")c.map=v;
    else if(key=="--alias")c.alias=input::boolean(v,"alias");
    else if(key=="--scale"){size_t used;c.scale=std::stof(v,&used);if(used!=v.size())throw std::invalid_argument("scale");}
    else if(key=="--seed")c.seed=unsigned(input::integer(v,"seed",0,UINT32_MAX));
    else if(key=="--config")c.pin=v;
    else if(key=="--sync-diagnostic")c.sync=v;
    else if(key=="--error")c.error=v;
    else throw std::invalid_argument("unknown option "+key);
  }
  return c;
}
static Case rank_case(const std::string& shape) {
  Case c;std::stringstream in(shape);std::string token;
  while(std::getline(in,token,'_')) {
    auto after=[&](const char* p){return token.substr(std::strlen(p));};
    if(token.rfind("counts",0)==0) {
      auto v=after("counts");
      if(!v.empty()&&(std::isdigit(v[0])||v[0]=='-'))c.counts=array(v,true);
      else c.count_pattern=v;
    } else if(token.rfind("indices",0)==0)c.indices=after("indices");
    else if(token.rfind("alias",0)==0)c.alias=std::stoi(after("alias"));
    else if(token.rfind("scale",0)==0)c.scale=std::stof(after("scale"));
    else if(token.rfind("seed",0)==0)c.seed=unsigned(std::stoul(after("seed")));
    else if(token.rfind("error",0)==0)c.error=after("error");
    else if(token.rfind("sync",0)==0)c.sync=after("sync");
    else if(token.rfind("past",0)==0)c.past=array(after("past"));
    else if(token.rfind("map",0)==0)c.map=after("map");
    else if(token[0]=='q')c.q=array(token.substr(1));
    else {
      const int x=std::stoi(token.substr(1));
      switch(token[0]){case'B':c.B=x;break;case'H':c.H=x;break;
        case'G':c.G=x;break;case'D':c.D=x;break;case'P':c.P=x;break;
        case'S':c.S=x;break;case'M':c.M=x;break;case'k':c.K=x;break;
        default:throw std::invalid_argument("rank shape field");}
    }
  }
  normalize(c);if(describe_case(c)!=shape)throw std::invalid_argument("noncanonical shape");
  return c;
}
static std::vector<Case> build_cases(int coverage) {
  // Fixed semantic profiles; only the typical continuous shapes thin by tier.
  std::vector<Case> cases;
  const int qlens[]={1,3,17,65},pasts[]={63,193,510,2048},caps[]={64,33,128,256};
  const int sizes=coverage==1?1:coverage==2?2:4;
  int profile=0;
  const auto add_profile=[&](int d,int group,int alias) {
    const int id=profile++;
    for(int i=0;i<sizes;++i) {
      Case c;c.D=d;c.G=2;c.H=c.G*group;c.alias=alias;c.B=id%3==0?3:1;
      c.q=c.B==1?std::vector<int>{qlens[i]}:std::vector<int>{qlens[i],0,std::max(1,qlens[i]/2)};
      c.past=c.B==1?std::vector<int>{pasts[i]}:std::vector<int>{pasts[i],7,pasts[i]+3};
      c.S=id%2?31:256;c.K=caps[i];
      c.count_pattern=std::vector<std::string>{"full","ragged","zero","half"}[id%4];
      c.indices=std::vector<std::string>{"ordered","random","duplicates","invalid"}[(id/2)%4];
      c.map=id%5==0?"unmapped":id%2?"identity":"permuted";
      c.scale=id%7==0?0.0f:1/std::sqrt(float(d));normalize(c);cases.push_back(c);
    }
  };
  // Keep the original profiles first, then cover every other supported
  // integer head ratio at every coverage tier.
  for(int d:{128,256})for(int group:{1,2,8,16})for(int alias:{0,1})
    add_profile(d,group,alias);
  for(int d:{128,256})for(int group=1;group<=16;++group) {
    if(group==1 || group==2 || group==8 || group==16)continue;
    for(int alias:{0,1})add_profile(d,group,alias);
  }
  for(int i=0;i<sizes;++i) {
    Case c;c.D=i%2?128:256;c.q={qlens[i]};c.past={pasts[i]};c.K=0;
    normalize(c);cases.push_back(c);
  }

  for(int alias:{0,1}) {
    Case empty;empty.B=3;empty.q={0,0,0};empty.past={31,0,63};
    empty.alias=alias;normalize(empty);cases.push_back(empty);
  }

  for(const char* error:{"config","workspace","scale","alignment"}) {
    Case c;c.q={1};c.past={127};c.K=64;c.error=error;
    normalize(c);cases.push_back(c);
  }
  return cases;
}
struct Host {
  std::vector<__half> q,k,v,kp,vp,expected_k,expected_v;
  std::vector<int> cum,past,table,indices,counts;
  std::vector<float> reference;
  size_t working=1;
};
static size_t offset(const Case& c,const Host& h,int b,int pos,int g,int d) {
  const int page=h.table[size_t(b)*c.M+pos/c.S];
  return ((size_t(page)*c.S+pos%c.S)*c.G+g)*c.D+d;
}
static Host make_host(const Case& c) {
  Host h;const int T=request(c).tokens;
  std::mt19937 rng(c.seed);std::uniform_real_distribution<float> dist(-0.5f,0.5f);
  auto fill=[&](std::vector<__half>& a,size_t n){a.resize(n);for(auto& x:a)x=__float2half(dist(rng));};
  fill(h.q,size_t(T)*c.H*c.D);fill(h.k,size_t(T)*c.G*c.D);
  fill(h.v,h.k.size());fill(h.kp,size_t(c.P)*c.S*c.G*c.D);fill(h.vp,h.kp.size());
  h.cum={0};for(int q:c.q)h.cum.push_back(h.cum.back()+q);h.past=c.past;
  h.table.assign(size_t(c.B)*c.M,-1);std::vector<int> pages(c.P);
  std::iota(pages.begin(),pages.end(),0);
  if(c.map!="identity")std::shuffle(pages.begin(),pages.end(),rng);
  int used=0;
  for(int b=0;b<c.B;++b)for(int j=0;j<(c.past[b]+c.q[b]+c.S-1)/c.S;++j)
    h.table[size_t(b)*c.M+j]=pages.at(used++);
  if(c.map=="unmapped") {
    for(int b=0;b<c.B;++b)if(c.past[b]>=c.S)h.table[size_t(b)*c.M]= -1;
  }
  h.expected_k=h.kp;h.expected_v=h.vp;
  h.indices.assign(size_t(T)*c.K,0);h.counts.resize(T);
  std::set<size_t> reads;
  for(int b=0;b<c.B;++b)for(int s=0;s<c.q[b];++s) {
    const int row=h.cum[b]+s,pos=c.past[b]+s;
    const int page=h.table[size_t(b)*c.M+pos/c.S];
    if(page>=0)reads.insert(size_t(page)*c.S+pos%c.S);
    if(page>=0)for(int g=0;g<c.G;++g)for(int d=0;d<c.D;++d) {
      const auto src=(size_t(row)*c.G+g)*c.D+d,at=offset(c,h,b,pos,g,d);
      h.expected_k[at]=h.k[src];h.expected_v[at]=h.v[src];
    }
    int count=c.K;
    if(c.count_pattern=="half")count=c.K/2;
    else if(c.count_pattern=="one")count=std::min(1,c.K);
    else if(c.count_pattern=="zero")count=0;
    else if(c.count_pattern=="causal")count=std::min(c.K,pos+1);
    else if(c.count_pattern=="ragged")count=std::vector<int>{0,1,c.K/2,c.K,-3,c.K+7}[row%6];
    if(!c.counts.empty())count=c.counts[row];
    h.counts[row]=count;
    std::vector<int> shuffled;
    if(c.indices=="shuffled") {
      const int valid=std::min(c.K,pos+1);
      shuffled.resize(c.K,-1);
      for(int j=0;j<valid;++j)shuffled[j]=int(int64_t(j)*(pos+1)/valid);
      std::shuffle(shuffled.begin(),shuffled.begin()+valid,rng);
    }
    for(int j=0;j<c.K;++j) {
      int idx=c.indices=="ordered"?j: c.indices=="duplicates"?j%7:
          c.indices=="invalid"?-1:c.indices=="shuffled"?shuffled[j]:int(rng()%unsigned(pos+1));
      if(c.indices=="random"&&j%29==0)idx=pos+3;
      if(c.indices=="random"&&j%31==0)idx=-1;
      h.indices[size_t(row)*c.K+j]=idx;
      if(j<std::clamp(count,0,c.K)&&idx>=0&&idx<=pos&&
         h.table[size_t(b)*c.M+idx/c.S]>=0)
        reads.insert(offset(c,h,b,idx,0,0)/(size_t(c.G)*c.D));
    }
  }
  size_t index_bytes=0;
  for(int count:h.counts)index_bytes+=size_t(std::clamp(count,0,c.K))*4;
  const size_t cache_bytes=c.alias?reads.size()*c.G*c.D*4:h.kp.size()*8;
  // Rotate all actual input/output operands, not just the selected KV subset.
  // Scratch remains per-bundle and is included separately in the allocation cap.
  h.working=std::max<size_t>(1,cache_bytes+h.q.size()*4+h.k.size()*4+
      index_bytes+4*(h.cum.size()+h.past.size()+h.table.size()+h.counts.size()));
  h.reference.assign(h.q.size(),0);
  std::atomic<int> next{0};
  auto reference=[&] {
    std::vector<int> selected;std::vector<float> scores,acc(c.D);
    for(int row;(row=next.fetch_add(1))<T;) {
      int b=int(std::upper_bound(h.cum.begin(),h.cum.end(),row)-h.cum.begin())-1;
      const int pos=c.past[b]+row-h.cum[b];
      selected.clear();
      for(int j=0;j<std::clamp(h.counts[row],0,c.K);++j) {
        const int idx=h.indices[size_t(row)*c.K+j];
        if(idx>=0&&idx<=pos&&h.table[size_t(b)*c.M+idx/c.S]>=0)selected.push_back(idx);
      }
      if(selected.empty())continue;
      scores.resize(selected.size());
      for(int head=0;head<c.H;++head) {
        const int g=head/(c.H/c.G);float maximum=-INFINITY;
        for(size_t i=0;i<selected.size();++i) {
          float dot=0;const size_t qi=(size_t(row)*c.H+head)*c.D;
          const size_t ki=offset(c,h,b,selected[i],g,0);
          for(int d=0;d<c.D;++d)dot+=__half2float(h.q[qi+d])*__half2float(h.expected_k[ki+d]);
          scores[i]=dot*c.scale;maximum=std::max(maximum,scores[i]);
        }
        double sum=0;std::fill(acc.begin(),acc.end(),0);
        for(size_t i=0;i<selected.size();++i) {
          const float weight=std::exp(scores[i]-maximum);sum+=weight;
          const size_t vi=offset(c,h,b,selected[i],g,0);
          for(int d=0;d<c.D;++d)acc[d]+=weight*__half2float(h.expected_v[vi+d]);
        }
        for(int d=0;d<c.D;++d)h.reference[(size_t(row)*c.H+head)*c.D+d]=float(acc[d]/sum);
      }
    }
  };
  std::vector<std::thread> workers;
  const unsigned threads=std::min<unsigned>(12,std::max(1,T));
  for(unsigned i=1;i<threads;++i)workers.emplace_back(reference);
  reference();for(auto& worker:workers)worker.join();
  return h;
}
struct Buffer {
  unsigned char* allocation=nullptr;size_t size;
  explicit Buffer(size_t n):size(n) {
    check(hipMalloc(&allocation,n+512));check(hipMemset(allocation,0xa5,n+512));
  }
  ~Buffer(){if(allocation&&hipFree(allocation)!=hipSuccess)std::terminate();}
  void* ptr()const{return allocation+256;}
  void upload(const void* p){if(size)check(hipMemcpy(ptr(),p,size,hipMemcpyHostToDevice));}
  std::vector<unsigned char> download()const {
    std::vector<unsigned char> out(size+512);
    check(hipMemcpy(out.data(),allocation,out.size(),hipMemcpyDeviceToHost));return out;
  }
};
static bool guards(const std::vector<unsigned char>& raw) {
  for(size_t i=0;i<256;++i)if(raw[i]!=0xa5||raw[raw.size()-1-i]!=0xa5)return false;
  return true;
}
template<class T>static bool matches(const Buffer& b,const std::vector<T>& expected) {
  const auto raw=b.download();
  return guards(raw)&&b.size==expected.size()*sizeof(T)&&
      (!b.size||!std::memcmp(raw.data()+256,expected.data(),b.size));
}
struct Bundle {
  Buffer q,k,v,kp,vp,ko,vo,cum,past,table,indices,counts,o,workspace;
  Bundle(const Host& h,size_t bytes,bool alias):q(h.q.size()*2),k(h.k.size()*2),v(h.v.size()*2),
    kp(h.kp.size()*2),vp(h.vp.size()*2),ko(alias?0:h.kp.size()*2),vo(alias?0:h.vp.size()*2),
    cum(h.cum.size()*4),past(h.past.size()*4),table(h.table.size()*4),
    indices(h.indices.size()*4),counts(h.counts.size()*4),o(h.q.size()*2),workspace(bytes) {
    q.upload(h.q.data());k.upload(h.k.data());v.upload(h.v.data());
    kp.upload(h.kp.data());vp.upload(h.vp.data());cum.upload(h.cum.data());
    past.upload(h.past.data());table.upload(h.table.data());
    indices.upload(h.indices.data());counts.upload(h.counts.data());
  }
};
__global__ void hold_stream(const int* flag) {volatile const int* p=flag;while(!*p){}}
struct Copies {int n;size_t working;int count()const{return n;}size_t bytes()const{return working;}};
struct Result {bool passed=false;double rel_l2=0,ms=0;std::string config;};
static int invoke(const Case& c,Bundle& x,const SparsePagedConfig* config) {
  const void* query=c.error=="alignment"?
      static_cast<unsigned char*>(x.q.ptr())+2:x.q.ptr();
  const size_t workspace_bytes=c.error=="workspace"?0:x.workspace.size;
  const float scale=c.error=="scale"?-1.0f:c.scale;
  auto call=[&](auto function) {
    return function(nullptr,query,x.k.ptr(),x.v.ptr(),x.kp.ptr(),x.vp.ptr(),
      static_cast<int32_t*>(x.cum.ptr()),static_cast<int32_t*>(x.past.ptr()),
      static_cast<int32_t*>(x.table.ptr()),static_cast<int32_t*>(x.indices.ptr()),
      static_cast<int32_t*>(x.counts.ptr()),x.o.ptr(),c.alias?x.kp.ptr():x.ko.ptr(),
      c.alias?x.vp.ptr():x.vo.ptr(),x.workspace.ptr(),workspace_bytes,
      request(c).tokens,c.B,c.H,c.G,c.D,c.P,c.S,c.M,c.K,scale);
  };
#ifdef HIPDNN_SPARSE_PAGED_BASELINE
  (void)config;return call(hip_sparse_paged_attention);
#else
  if(!config)return call(hip_sparse_paged_attention);
  return hip_sparse_paged_attention_configured(nullptr,query,x.k.ptr(),
      x.v.ptr(),x.kp.ptr(),x.vp.ptr(),static_cast<int32_t*>(x.cum.ptr()),
      static_cast<int32_t*>(x.past.ptr()),static_cast<int32_t*>(x.table.ptr()),
      static_cast<int32_t*>(x.indices.ptr()),static_cast<int32_t*>(x.counts.ptr()),
      x.o.ptr(),c.alias?x.kp.ptr():x.ko.ptr(),c.alias?x.vp.ptr():x.vo.ptr(),
      x.workspace.ptr(),workspace_bytes,request(c).tokens,c.B,c.H,c.G,c.D,
      c.P,c.S,c.M,c.K,scale,config);
#endif
}
static double validate(const Case& c,const Host& h,const Bundle& x) {
  if(!matches(x.q,h.q)||!matches(x.k,h.k)||!matches(x.v,h.v)||
     !matches(x.cum,h.cum)||!matches(x.past,h.past)||!matches(x.table,h.table)||
     !matches(x.indices,h.indices)||!matches(x.counts,h.counts)||
     !guards(x.workspace.download()))throw std::runtime_error("readonly/guard failure");
  if(c.alias) {
    if(!matches(x.kp,h.expected_k)||!matches(x.vp,h.expected_v))
      throw std::runtime_error("in-place KV append mismatch");
  } else if(!matches(x.kp,h.kp)||!matches(x.vp,h.vp)||
            !matches(x.ko,h.expected_k)||!matches(x.vo,h.expected_v))
    throw std::runtime_error("distinct KV cache mismatch");
  const auto raw=x.o.download();if(!guards(raw))throw std::runtime_error("output guard");
  double squared=0,norm=0,absolute=0;
  for(size_t i=0;i<h.reference.size();++i) {
    __half hv;std::memcpy(&hv,raw.data()+256+2*i,2);
    const float v=__half2float(hv);if(!std::isfinite(v))throw std::runtime_error("nonfinite output");
    const double e=double(v)-h.reference[i];squared+=e*e;
    norm+=double(h.reference[i])*h.reference[i];absolute=std::max(absolute,std::abs(e));
  }
  const double rel=std::sqrt(squared/std::max(1e-30,norm));
  if(rel>0.003||absolute>0.005)throw std::runtime_error("CPU numeric mismatch rel="+std::to_string(rel));
  return rel;
}
static SparsePagedConfig parsed_config(const Case& c,const std::string& text) {
  if(text=="default")return hipdnn_ep::sparsePagedDefault(request(c));
  std::stringstream fields(text);std::string field;std::set<std::string> names;
  while(std::getline(fields,field,';')) {
    const auto name=field.substr(0,field.find('='));
    if((name!="waves"&&name!="splits")||!names.insert(name).second)
      throw std::invalid_argument("unknown or duplicate config field");
  }
  if(names.size()!=2||text.empty()||text.back()==';')
    throw std::invalid_argument("config needs waves and splits");
  SparsePagedConfig x{timing::rankConfigInt(text,"waves"),timing::rankConfigInt(text,"splits")};
  if(!hipdnn_ep::sparsePagedConfigValid(request(c),x))throw std::invalid_argument("illegal configuration");
  return x;
}
// Reuse exactly the same device buffers and CPU-visible key while counts and
// selections change. CPU references are prepared before requesting GPU access.
static void csv(const Case&,const Result&);
static void runtime_reuse(int dim,int alias) {
  Case base;base.D=dim;base.alias=alias;base.q={3};base.past={127};
  base.K=65;base.S=256;base.indices="shuffled";normalize(base);
  timing::CaseScope context(kLeaf,describe_case(base),"hip_sparse_paged_attention_runtime_reuse");
  std::vector<Case> cases;std::vector<Host> hosts;
  const char* patterns[]={"full","one","zero","half","full"};
  const char* selections[]={"shuffled","ordered","invalid","duplicates","shuffled"};
  for(int step=0;step<5;++step) {
    auto c=base;c.count_pattern=patterns[step];c.indices=selections[step];
    cases.push_back(c);hosts.push_back(make_host(c));
    if(hipdnn_ep::sparsePagedKey(request(c))!=hipdnn_ep::sparsePagedKey(request(base)))
      throw std::runtime_error("reuse changed CPU configuration key");
  }
  const auto r=request(base);
  const size_t bytes=hip_sparse_paged_attention_workspace_size(
      r.tokens,base.H,base.G,base.D,base.K);
  Result result;SparsePagedConfig chosen{};
  {
    hipdnn_ep_test::GpuExecutionScope scope([]{check(hipDeviceSynchronize());});
    Bundle buffers(hosts[0],bytes,alias);
    for(size_t i=0;i<cases.size();++i) {
      buffers.counts.upload(hosts[i].counts.data());
      buffers.indices.upload(hosts[i].indices.data());
      check(hipMemset(buffers.o.ptr(),0x7f,buffers.o.size));
      if(invoke(cases[i],buffers,nullptr))throw std::runtime_error("runtime reuse declined");
      check(hipDeviceSynchronize());
      result.rel_l2=std::max(result.rel_l2,validate(cases[i],hosts[i],buffers));
#ifndef HIPDNN_SPARSE_PAGED_BASELINE
      SparsePagedConfig actual{};
      if(hip_sparse_paged_attention_last_config(&actual))throw std::runtime_error("reuse config missing");
      if(i&&(actual.waves!=chosen.waves||actual.splits!=chosen.splits))
        throw std::runtime_error("reuse changed cached capacity configuration");
      chosen=actual;
      result.config=std::string("runtime-reuse:")+hip_sparse_paged_attention_last_source()+":"+
          hipdnn_ep::sparsePagedConfigText(r,actual);
#else
      result.config="runtime-reuse:legacy";
#endif
    }
  }
  result.passed=true;
  std::printf("SPARSE_PAGED_REUSE dim=%d alias=%d steps=%zu "
              "same_buffers=1 same_cpu_key=1 relL2=%.9g config=%s\n",
              dim,alias,cases.size(),result.rel_l2,result.config.c_str());
  csv(base,result);
}
static void print_catalog(const Case& c) {
  auto r=request(c);const auto all=hipdnn_ep::sparsePagedCandidates(r);
  const auto baseline=hipdnn_ep::sparsePagedConfigText(r,all[0]);
  std::printf("UT_CANDIDATES {\"leaf\":%s,\"shape\":%s,\"default\":%s,\"configs\":[",
      timing::jsonString(kLeaf).c_str(),timing::jsonString(describe_case(c)).c_str(),
      timing::jsonString(baseline).c_str());
  for(size_t i=0;i<all.size();++i) {
    const auto text=hipdnn_ep::sparsePagedConfigText(r,all[i]);
    std::printf("%s{\"request\":%s,\"final\":%s}",i?",":"",
       timing::jsonString(text).c_str(),timing::jsonString(text).c_str());
  }
  std::printf("]}\n");
}
static Result run_case(const Case& c,const timing::RankRow* rank=nullptr) {
  const auto r=request(c);
  SparsePagedConfig selected=hipdnn_ep::sparsePagedDefault(r);
  if(!c.pin.empty())selected=parsed_config(c,c.pin);
  const auto h=make_host(c);
  const auto bytes=hip_sparse_paged_attention_workspace_size(r.tokens,c.H,c.G,c.D,c.K);
  std::printf("UT_RUNTIME_KEY {\"native_shape\":%s,\"runtime_shape\":%s}\n",
      timing::jsonString(describe_case(c)).c_str(),
      timing::jsonString(hipdnn_ep::sparsePagedKey(r)).c_str());
  Result result;
  if(!r.tokens) {
    hipdnn_ep_test::GpuExecutionScope scope([]{check(hipDeviceSynchronize());});
    Bundle x(h,bytes,c.alias);if(invoke(c,x,nullptr))throw std::runtime_error("empty entry");
    check(hipDeviceSynchronize());result.rel_l2=validate(c,h,x);
    result.config="empty:no-attention";result.passed=true;return result;
  }
  hipdnn_ep_test::GpuExecutionScope scope([]{check(hipDeviceSynchronize());});
  std::vector<std::unique_ptr<Bundle>> bundles;
  const bool warm=std::getenv("HIPDNN_KERNEL_UT_WARM")&&std::string(std::getenv("HIPDNN_KERNEL_UT_WARM"))=="1";
  const size_t bundle_bytes=h.kp.size()*(c.alias?4:8)+h.q.size()*4+
      h.k.size()*4+4*(h.cum.size()+h.past.size()+h.table.size()+
      h.indices.size()+h.counts.size())+bytes+14*512;
  const int requested=warm?1:int(std::min<size_t>(256,1+((size_t(256)<<20)+h.working-1)/h.working));
  const int copies=std::max(1,std::min(requested,int((size_t(512)<<20)/std::max<size_t>(1,bundle_bytes))));
  if(copies<requested)std::printf("UT_ROTATION_LIMIT requested=%d actual=%d working_bytes=%zu\n",requested,copies,h.working);
  for(int i=0;i<copies;++i)bundles.emplace_back(new Bundle(h,bytes,c.alias));
  const SparsePagedConfig* force=c.pin.empty()?nullptr:&selected;
  if(rank)force=&selected;
  if(c.error!="none") {
    const auto before_k=bundles[0]->kp.download(),before_v=bundles[0]->vp.download();
    const auto before_ko=bundles[0]->ko.download(),before_vo=bundles[0]->vo.download();
    if(c.error=="config"){selected={3,1};force=&selected;}
    if(invoke(c,*bundles[0],force)==0)throw std::runtime_error("expected rejection");
    check(hipDeviceSynchronize());
    if(bundles[0]->kp.download()!=before_k || bundles[0]->vp.download()!=before_v ||
       bundles[0]->ko.download()!=before_ko || bundles[0]->vo.download()!=before_vo)
      throw std::runtime_error("rejected entry changed KV storage");
    result.config="declined:expected-"+c.error;result.passed=true;return result;
  }
  if(invoke(c,*bundles[0],force))throw std::runtime_error("production entry rejected");
  check(hipDeviceSynchronize());result.rel_l2=validate(c,h,*bundles[0]);
#ifndef HIPDNN_SPARSE_PAGED_BASELINE
  SparsePagedConfig actual{};
  if(hip_sparse_paged_attention_last_config(&actual))throw std::runtime_error("missing actual config");
  result.config=std::string(hip_sparse_paged_attention_last_source())+":"+
      hipdnn_ep::sparsePagedConfigText(r,actual);
#else
  result.config="fixed:legacy:"+hipdnn_ep::sparsePagedConfigText(r,selected);
#endif
  int* flag=nullptr;int* host_counts=nullptr;
  check(hipHostMalloc(&flag,4,hipHostMallocMapped|hipHostMallocCoherent));
  check(hipHostMalloc(&host_counts,std::max<size_t>(4,h.counts.size()*4),hipHostMallocCoherent));
  try {
    auto launch=[&](int i) {
      if(c.sync=="readback") {
        check(hipMemcpyAsync(host_counts,bundles[i]->counts.ptr(),h.counts.size()*4,hipMemcpyDeviceToHost,nullptr));
        check(hipStreamSynchronize(nullptr));
      }
      return invoke(c,*bundles[i],force);
    };
    auto verify=[&] {
      if(launch(0))throw std::runtime_error("candidate rejected");
      check(hipDeviceSynchronize());return validate(c,h,*bundles[0]);
    };
    auto measure=[&](const timing::RankOptions* options=nullptr) {
      return timing::adaptiveRotatedMeanMs(nullptr,Copies{copies,h.working},launch,
          flag,[&](const int* p){if(c.sync=="off")hold_stream<<<1,1>>>(p);},
          warm,size_t(128)<<20,"sparse_paged_attention",
          c.sync=="off"?"hip_sparse_paged_attention":"hip_sparse_paged_attention_sync_diagnostic",
          timing::NoPreparation{},options);
    };
    if(rank) {
#ifndef HIPDNN_UT_RANK_SPARSE_ADAPTER
      throw std::invalid_argument("ranking requires RANK=1");
#else
      if(!c.pin.empty()||c.sync!="off")throw std::invalid_argument("rank/pin/diagnostic conflict");
      std::vector<SparsePagedConfig> candidates{hipdnn_ep::sparsePagedDefault(r)};
      std::set<std::string> seen{hipdnn_ep::sparsePagedConfigText(r,candidates[0])};
      bool has_default=false;
      for(const auto& text:rank->configs) {
        if(text=="default"){has_default=true;continue;}
        auto candidate=parsed_config(c,text);
        if(seen.insert(hipdnn_ep::sparsePagedConfigText(r,candidate)).second)candidates.push_back(candidate);
      }
      if(!has_default)throw std::invalid_argument("rank requires default");
      timing::RankOptions options;
      for(auto x:candidates)options.configs.push_back(hipdnn_ep::sparsePagedConfigText(r,x));
      options.priority=rank->priority;
      options.sequential_confirm=std::getenv("HIPDNN_UT_RANK_REFERENCE")&&std::string(std::getenv("HIPDNN_UT_RANK_REFERENCE"))=="1";
      options.select=[&](size_t i){selected=candidates.at(i);force=&selected;};
      options.validate=[&](size_t i){options.select(i);return verify();};
      measure(&options);result.config="rank:UT_RANK";result.ms=0;
#endif
    } else {
      result.ms=measure();result.rel_l2=verify();
      std::printf("SPARSE_PAGED_CONFIG shape=%s config=%s capacity=%d sync=%s\n",
          describe_case(c).c_str(),result.config.c_str(),c.K,c.sync.c_str());
    }
    check(hipDeviceSynchronize());check(hipHostFree(host_counts));host_counts=nullptr;
    check(hipHostFree(flag));flag=nullptr;
  } catch(...) {
    check(hipDeviceSynchronize());
    if(host_counts)hipHostFree(host_counts);if(flag)hipHostFree(flag);throw;
  }
  result.passed=true;return result;
}
static const char* env(const char* key,const char* fallback) {
  const char* value=std::getenv(key);return value&&*value?value:fallback;
}
static void csv(const Case& c,const Result& r) {
  const auto shape=describe_case(c);
  timing::emitCsvBinding(shape,r.config,r.passed?"PASS":"FAIL",r.rel_l2,r.ms);
  const char* path=std::getenv("HIPDNN_RESULTS_CSV");if(!path||!*path)return;
  bool header=true;if(FILE* f=std::fopen(path,"rb")) {
    std::fseek(f,0,SEEK_END);header=std::ftell(f)==0;std::fclose(f);
  }
  FILE* f=std::fopen(path,"a");if(!f)throw std::runtime_error("CSV open");
  if(header)std::fprintf(f,"op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n");
  std::fprintf(f,"%s,%s,%s,%s,%s,%s,%.9g,%.9g,%s\n",
      env("HIPDNN_RESULTS_OP","dynamic_sparse_attention/paged"),
      env("HIPDNN_RESULTS_LEAF","Xfp16_Wfp16_Yfp16"),
      env("HIPDNN_RESULTS_ARCH","unknown"),env("HIPDNN_RESULTS_MODE","lookup"),
      shape.c_str(),r.config.c_str(),r.ms,r.rel_l2,r.passed?"PASS":"FAIL");
  if(std::fclose(f))throw std::runtime_error("CSV close");
}
int main(int argc,char** argv) {
  try {
    bool single=false,listing=false;int coverage=3;
    Case custom=parse_single(argc,argv,single,coverage,listing);
    std::vector<Case> cases=single?std::vector<Case>{custom}:build_cases(coverage);
    for(auto& c:cases)normalize(c);
    if(listing) {for(auto& c:cases)std::printf("UT_CASE %s\n",timing::jsonString(describe_case(c)).c_str());return 0;}
    if(timing::rankRequested()) {
#ifndef HIPDNN_UT_RANK_SPARSE_ADAPTER
      throw std::invalid_argument("rank requires RANK=1");
#else
      for(auto& row:timing::readRankRows(kLeaf)) {
        const auto c=rank_case(row.shape);
        if(std::getenv("HIPDNN_UT_RANK_CATALOG")) {print_catalog(c);continue;}
        timing::CaseScope scope(kLeaf,row.shape,"hip_sparse_paged_attention_configured");
        const auto result=run_case(c,&row);if(!result.passed)return 1;
      }
      std::printf("ALL PASS rank\n");return 0;
#endif
    }
    std::printf("coverage=%d -> running %zu SparsePagedAttention cases; shared ut-adaptive-v3\n",coverage,cases.size());
    int failed=0;
    for(const auto& c:cases) {
      timing::CaseScope scope(kLeaf,describe_case(c),"hip_sparse_paged_attention");
      try {
        auto result=run_case(c);csv(c,result);
        std::printf("PASS %s relL2=%.9g ms=%.9g config=%s\n",describe_case(c).c_str(),result.rel_l2,result.ms,result.config.c_str());
      } catch(const std::exception& e) {
        std::fprintf(stderr,"FAIL %s: %s\n",describe_case(c).c_str(),e.what());
        Result failure;failure.config="declined";csv(c,failure);++failed;
      }
    }
    if(!single)for(int dim:{128,256})for(int alias:{0,1}) {
      try {
        runtime_reuse(dim,alias);
      } catch(const std::exception& error) {
        std::fprintf(stderr,"FAIL runtime reuse D%d alias%d: %s\n",dim,alias,error.what());++failed;
      }
    }
    std::printf("%s (%d failures)\n",failed?"SOME FAIL":"ALL PASS",failed);return failed?1:0;
  } catch(const std::exception& e) {std::fprintf(stderr,"FAIL arguments: %s\n",e.what());return 2;}
}
