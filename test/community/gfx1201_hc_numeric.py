"""Direct GPU ABI tests (no ORT session or CPU fallback). Run on gfx1201 only."""
import argparse, ctypes as C, os, sys
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--bin',required=True); p.add_argument('--quick',action='store_true'); a=p.parse_args()
b=Path(a.bin).resolve(); os.environ['PATH']=str(b)+os.pathsep+os.environ['PATH']
dir_handle=os.add_dll_directory(str(b))
rt=C.WinDLL(str(b/'amdhip64_7.dll')); k=C.WinDLL(str(b/'custom_kernels_gfx1201.dll'))
v=C.c_void_p; i=C.c_int; l=C.c_int64; f=C.c_float; u=C.c_uint64
def fn(lib,name,types):
 x=getattr(lib,name); x.argtypes=types; x.restype=i; return x
malloc=fn(rt,'hipMalloc',[C.POINTER(v),C.c_size_t]); free=fn(rt,'hipFree',[v])
copy=fn(rt,'hipMemcpy',[v,v,C.c_size_t,i]); sync=fn(rt,'hipDeviceSynchronize',[])
setvar=fn(k,'hip_hc_set_variant',[i]); stats=fn(k,'hip_hc_get_stats',[C.POINTER(u),C.POINTER(u)])
plain=fn(k,'hip_hyper_connection_post_mix_norm',[v]*8+[l]*3+[i,i,f,i])
quant=fn(k,'hip_hyper_connection_post_mix_norm_quant',[v]*8+[l]*3+[i,i,f,v,v])
def ok(rc):
 if rc: raise RuntimeError(f'HIP error {rc}')
def run(variant,dtype,rows,h,feature,mixed,activation,do_quant,expect_hit=True):
 rng=np.random.default_rng(42); c=4
 x=rng.uniform(-1,1,(rows,c,h)).astype(dtype); block=rng.uniform(-.5,.5,(rows,h)).astype(dtype)
 gate=rng.uniform(-1,1,(rows,c,h) if feature else (rows,c)).astype(dtype)
 mix=rng.uniform(-.5,.5,(rows,c,c)).astype(dtype) if mixed else None
 scale=rng.uniform(.25,1.5,(c,h)).astype(dtype)
 residual=np.empty_like(x); norm=np.empty_like(x)
 q=np.empty(x.size,np.int8); sc=np.empty(x.size//32,np.float32)
 pointers=[]
 def buf(arr,upload=True):
  if arr is None: return None
  ptr=v(); ok(malloc(C.byref(ptr),arr.nbytes)); pointers.append(ptr)
  if upload: ok(copy(ptr,arr.ctypes.data,arr.nbytes,1))
  return ptr
 def download(ptr,arr): ok(copy(arr.ctypes.data,ptr,arr.nbytes,2))
 try:
  args=[None,buf(x),buf(block),buf(gate),buf(mix),buf(scale),buf(residual,False),buf(norm,False),rows,c,h,int(feature),int(activation),1e-5]
  ok(setvar(variant))
  if do_quant:
   qp,sp=buf(q,False),buf(sc,False); ok(quant(*args,qp,sp))
  else: ok(plain(*args,int(dtype==np.float16)))
  ok(sync()); download(args[6],residual); download(args[7],norm)
  hits,falls=u(),u(); got=stats(C.byref(hits),C.byref(falls))
  assert got==variant and (hits.value>0 if expect_hit else falls.value>0),(got,hits.value,falls.value)
  g=gate.astype(np.float32)
  if activation:
   g=(g/4).astype(dtype).astype(np.float32)
   g=(1/(1+np.exp(-g))).astype(dtype).astype(np.float32)
   g=(g*2).astype(dtype).astype(np.float32)
  if not feature: g=g[...,None]
  base=x.astype(np.float32) if mix is None else np.einsum('rsc,rsh->rch',mix.astype(np.float32),x.astype(np.float32))
  r=(base+g*block[:,None,:].astype(np.float32)).astype(dtype)
  rf=r.astype(np.float32); n=(rf/np.sqrt(np.mean(rf*rf,axis=-1,keepdims=True)+1e-5)*scale).astype(dtype)
  atol,rtol=(2e-3,1e-3) if dtype==np.float16 else (1e-5,1e-4)
  np.testing.assert_allclose(residual,r,atol=atol,rtol=rtol)
  np.testing.assert_allclose(norm,n,atol=atol,rtol=rtol)
  if do_quant:
   download(qp,q); download(sp,sc)
   groups=norm.astype(np.float32).reshape(-1,32); mx=np.max(np.abs(groups),axis=1)
   es=np.where(mx>0,mx/127,1)
   np.testing.assert_allclose(sc,es,atol=1e-7,rtol=1e-5)
   # Decode the documented interleaving: even elements first, then odd, per 8.
   unpacked=np.empty_like(q); z=q.reshape(-1,8); w=unpacked.reshape(-1,8); w[:,::2]=z[:,:4]; w[:,1::2]=z[:,4:]
   err=np.abs(unpacked.reshape(-1,32)*sc[:,None]-groups)
   assert np.all(err<=sc[:,None]*.501+1e-6),float(err.max())
 finally:
  for ptr in reversed(pointers): ok(free(ptr))
variants=list(range(32,1025,32))+[0,2048,4096,4097,4098]
count=0
for variant in variants:
 for dtype in (np.float16,np.float32):
  for feature,mix,act in ([(False,False,False)] if a.quick else [(False,False,False),(True,True,True),(False,True,True)]):
   for h in ([2048] if a.quick else [32,2048,2560,4096]):
    run(variant,dtype,1,h,feature,mix,act,False); count+=1
    if dtype==np.float16:
     run(variant,dtype,1,h,feature,mix,act,True); count+=1
 print('PASS variant',variant,flush=True)
# Force normal prefill fallback and unaligned vector fallback.
run(1024,np.float32,17,64,False,False,False,False,False)
run(4098,np.float32,1,33,False,False,False,False,False)
assert setvar(12345)==-1
ok(setvar(1024)); print('ALL DIRECT HC CASES PASSED:',count+2)
# Alternate phases in one process, with fallback-heavy prefill and decode shapes.
for pre,dec in [(1024,736),(736,1024),(320,800),(0,0)]:
 run(pre,np.float16,17,2048,False,False,False,True,False)
 run(dec,np.float16,1,2048,False,False,False,True)
ok(setvar(1024)); print('PHASE SWITCH NUMERIC CASES PASSED: 8')
