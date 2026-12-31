<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Serving with vLLM (`pytorch-hip` plugin)

> This is a prototype. Read [Prototype status](#prototype-status) first.

The `pytorch-hip` wheel contains a vLLM platform plugin. With it, vLLM compiles
the model's non-attention subgraphs with hip-ep (the same path as
[`torch.compile(backend="hipep")`](pytorch_compile_backend.md)) and runs
attention with hip-ep's paged-attention kernel. Everything else (scheduling,
sampling, the KV-cache manager, the OpenAI server) is vLLM's.

```sh
VLLM_PLUGINS=hipep vllm serve Qwen/Qwen3-0.6B --dtype float16
```

## Requirements

- Linux. vLLM does not support Windows, and the plugin does not work around it.
- A ROCm build of PyTorch, vLLM 0.35 (`pip install "pytorch-hip[vllm]"` states
  the range) and one supported AMD GPU. The plugin uses vLLM internals, so it
  pins the minor release.
- The `pytorch-hip` wheel with torch-mlir, installed as described in
  [Build and install](pytorch_compile_backend.md#build-and-install).
- An FP16 model: pass `--dtype float16`. vLLM picks `bfloat16` for models that
  ship it unless told otherwise, and the plugin refuses it.

The plugin is inert until `VLLM_PLUGINS` names `hipep`. vLLM loads every
installed plugin when the variable is unset, and a platform plugin replaces
vLLM's built-in ROCm platform, so installing the wheel alone changes nothing.

## How it works

vLLM splits the model's graph at the attention operation and compiles each piece
for a range of token counts.

| Part | What hip-ep does |
| --- | --- |
| Platform (`pytorch_hip.vllm.platform`) | Subclasses vLLM's ROCm platform. It sets the compile backend, native (not custom) ops, and no CUDA graphs, and selects the attention backend. |
| Compiler (`pytorch_hip.vllm.compiler`) | vLLM's compiler interface. Each subgraph goes to `compile_region`, which exports it, imports it with torch-mlir and compiles it. |
| Attention (`pytorch_hip.vllm.attention`) | The attention backend. It stores the new keys and values and attends over the paged KV cache in one kernel, `paged_attention`. |

What the platform forces, and why:

| Setting | Value | Reason |
| --- | --- | --- |
| `compilation_config.backend` | the hip-ep compiler | vLLM rejects a user-set backend other than `inductor` and `eager`, so the platform sets it after that check. Do not pass `backend` yourself. |
| `custom_ops` | `["none"]` | hip-ep lowers aten operations, not vLLM's custom kernels. |
| IR op priority | `native` | The same reason, for vLLM's IR ops. |
| `cudagraph_mode` | `NONE` | hip-ep refuses stream capture. |
| Compile cache and AOT compile | off (`VLLM_DISABLE_COMPILE_CACHE=1`, `VLLM_USE_AOT_COMPILE=0`, `VLLM_USE_MEGA_AOT_ARTIFACT=0`, `force_disable_caches`) | The compiler returns no cache handle, so vLLM compiles again on each start. |
| KV-cache layout | `LHBNC`, with `block_size` a multiple of 16 | The keys and the values are each one contiguous `[blocks, block, heads, dim]` cache over all blocks, which is what the kernel addresses. Do not set `VLLM_KV_CACHE_LAYOUT`. |

`--enforce-eager` still works: vLLM then does not compile, and the model runs
eagerly in PyTorch with hip-ep attention.

### Token counts

vLLM compiles one range of token counts, usually `[1, max_num_batched_tokens]`,
as a dynamic-shape graph. Dynamo never makes a dynamic size smaller than 2, so
a decode step of one token could not run it. The compiler therefore also
compiles each size below that bound, which is the single-token graph, as a
static graph, and dispatches on the run-time token count.

### Error reporting

`paged_attention` reports kernel failures (for example, a block-table entry
outside the cache) in a device status word, not by synchronizing after each
layer. The layers of a KV-cache group share one status word that a failing
layer sets and no layer clears. The last layer of the group reads it back and
raises `HipepError`: one readback per model step. If a step stops before its
last layer, the next step's metadata build reads it back instead.

### Sharing compiled code between layers

The weights are inputs of vLLM's graphs, so most layers of a model are the same
subgraph. The compiler shares at two levels, for as long as it lives:

1. A subgraph equal to an earlier one in every operation, argument, input shape
   and dtype reuses its compiled callable without being exported. Only names
   are ignored. A graph that holds tensors of its own is never matched here.
2. Otherwise the subgraph is exported and imported, and an imported module that
   is byte for byte identical (after renaming its shape symbols in order of
   appearance) reuses the native executable.

`compile_stats()` reports `native_compiles` and `reused` separately. Nothing is
kept on disk, so a new start compiles again.

### Unsupported subgraphs

A subgraph hip-ep cannot compile raises `HipepUnsupportedError`, which stops
vLLM at startup, naming the subgraph. `PYTORCH_HIP_VLLM_FALLBACK=1` instead runs
those subgraphs in eager PyTorch with a warning. The fallback is never silent:
it logs each subgraph, and
`pytorch_hip.vllm.compiler.compile_stats()` returns the process's
`native_compiles`, `reused` and `fallbacks`.

Only an unsupported graph can fall back. Compilation and native execution
failures always raise.

## Limits

The attention backend refuses, at engine start with a message naming the
reason, models that use:

- a data type other than FP16, or a quantized KV cache (`--kv-cache-dtype`);
- sliding-window attention, ALiBi, logit soft-capping or attention sinks;
- multi-head latent attention, cross attention or sparse attention;
- LoRA, KV connectors, KV-cache sharing between layers, or more than one GPU.

vLLM's graphs take the model weights as inputs, so hip-ep compiles them as
inputs, not as constants. Quantized models are not supported: their custom ops
do not compile. Other limits are those of the PyTorch frontend; see
[pytorch-frontend.md](design/pytorch-frontend.md).

## Prototype status

The plugin has not been run on Linux yet. One model has run end to end:
Qwen3-0.6B in FP16, three prompts of 16 greedy tokens, equal to Hugging Face
Transformers. Every compiled subgraph ran in hip-ep. That run was on Windows, with
replacements for vLLM's platform, worker and compiled ops that are no longer in
the tree (last in commit `b2ef8bddf`). It covers the compiler and the attention
backend, but not:

- **The platform and vLLM's GPU worker.** `VLLM_PLUGINS=hipep` has not been run
  with a model. The platform's contracts are only unit tested.
- **The C++ changes.** The dynamic `index_select` lowering and
  `hipep_pytorch_paged_attention`, with their LIT and ABI tests, have not been
  compiled. The run replaced both.
- **Speed.** Nothing has been benchmarked.

Known gaps:

- vLLM's warm-up has run only in part; see below.
- BF16 models are refused, and hip-ep does not lower BF16 `aten.mm` either.
- vLLM's `fuse_*` graph passes were off in the run. The platform leaves them
  alone, and their fused ops are not lowered.
- Every start compiles again. The run needed 6 native compilations.

### Warm-up

Before serving, vLLM runs dummy batches to compile the graphs and to warm the
kernels. The attention kernel rejects most of them with status 8
(`HIP_PAGED_ATTENTION_WRITE_CONFLICT`), which the backend ignores for a dummy
batch. In the setup of the run above, both of vLLM's dummy batches hit this and
passed, and the output afterwards was unchanged. The warm-up steps that need
Triton, or vLLM's GPU worker, have not been run.

1. A dummy batch owns no cache blocks. vLLM's `get_dummy_block_tables` returns
   zeros, so every page of every request is block 0, the reserved null block.
2. vLLM marks the batch as "store nothing" in a second tensor: its
   `get_dummy_slot_mappings` fills the slot mapping with -1. vLLM's own backends
   write through that mapping, so they write nothing.
3. hip-ep's backend does not read the slot mapping. Its kernel computes where to
   write from the block table and the past lengths. Two requests, or one request
   longer than a block, then write the same slots of block 0.
4. The kernel checks for overlapping writes before it stores anything, because
   for a real batch they mean a corrupt cache. It is right to refuse.

The memory-profiling pass is not affected: it runs without attention metadata,
and the backend returns zeros.

The first call of a geometry waits for the device and returns the error at once;
later calls only latch it in the status word. `paged_attention` leaves both to the
status check. The backend looks at the slot mapping only after a status 8: if every slot is
-1, nothing was meant to be stored and the status is ignored. Any other status, or
a single real slot, still raises. Testing the slots up front would instead add a
readback to every step. A rejected call writes neither the cache nor the output,
so a dummy batch compiles the subgraphs but does not warm the attention kernel,
and its hidden states are meaningless. vLLM's GPU worker also runs warm-up steps
with real blocks (`warmup_kernels`), which are ordinary batches to the backend.

A status that is read late, when the next step is built (see
[Error reporting](#error-reporting)), is never ignored: vLLM reuses one slot
mapping tensor, which by then describes the next batch.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| Nothing changes, vLLM uses its ROCm platform | `VLLM_PLUGINS` does not list `hipep`, or the wheel is not installed in vLLM's environment (`pip show pytorch-hip`). |
| `supports FP16 only` | Pass `--dtype float16`. |
| `hip-ep cannot compile the subgraph ...` | The message carries the lowering failure. Report it, or set `PYTORCH_HIP_VLLM_FALLBACK=1` to run that subgraph in PyTorch. |
| `needs the KV cache in the LHBNC layout` | `VLLM_KV_CACHE_LAYOUT` is set; unset it. |
| `The hip-ep PyTorch backend library is missing` | The wheel's native library is absent; set `PYTORCH_HIP_LIBRARY` for a build tree. |
| Status 8 | Two tokens of a real batch write the same cache slot, or a warm-up step stopped before its last layer; see [Warm-up](#warm-up). |
| Slow start | Each distinct subgraph is compiled natively on every start, per range; there is no on-disk cache. Check `compile_stats()` for `reused`. |

## Tests

`test/pytorch/python/test_vllm.py` (part of `PyTorchPythonUnit`) runs without a
GPU: plugin gating, how fake and symbolic subgraph inputs become compiler
inputs, the compiler and platform contracts, and the attention-metadata mapping
against a stubbed `paged_attention`. Its vLLM-dependent cases skip when vLLM is
not importable.
