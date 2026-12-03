<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# AMD-export QSA comparison campaign

The next campaign measures performance for every eligible configuration before
running the shared LongBench v2 CoT cases sequentially. Native OGA owns Model,
Generator and cache lifetime in each Original and QSA arm. Existing historical
results remain revision-specific records.

| Requested configuration | AMD Original | Preparation status |
|---|---|---|
| OLMo 3–7B / Four | No matching release found in AMD's public model inventory | Skipped at the user's instruction; AMD OLMo 1B is a different model |
| Qwen 3.8–27B / Four | `amd/Qwen3.8-27B_gpuep_1.0_gpu_128` at `9b37cf56a001720ba7ce98ff80ea651b02e5931b` | CPU derivative verified; native OGA qualification pending |
| Qwen 3.8–27B / Eight | Same immutable AMD Qwen release | Native OGA qualified on the preceding main-derived build; fresh timing required below |
| Llama 3.1–8B Instruct / Eight | `amd/Llama-3.1-8B-Instruct-awq-g128-int4-onnx-directml` at `adcb28bae3b6e517849539595785e1d5d542a2a0` | AMD files and 24 serialized BF16 tensors verified; native cache bridge built; 799 compiler tests passed, GPU qualification pending |

Main was fetched again on 2026-12-01 and resolved to
`87b8738c7abd36a0ea297bf4a7fcb7894f6cfd63`. It includes grouped GEMVs and
producer-side activation quantization changes in PR #1600. These affect the
measured backbone, so the earlier `fb920e3` Qwen results are retained as an
archive rather than reused as this campaign's timing controls. All eligible
arms will use one isolated build derived from the newly fetched main.

The common performance protocol is B1, 16,384/32,768/65,408 input tokens and
128 emitted tokens, one exact-shape warmup per arm/shape and three measured
requests. Preserve independent synchronized CPU-wall prefill, TTFT and decode
timers, allocation scope, raw rows and all-three-request medians. Run one
resident arm at a time, with AC, contention and the unchanged 4-GiB available
RAM guard. Report unsupported shapes explicitly. Original Qwen controls can be
shared by Four and Eight when model/runtime/workload identity is exact.

Frozen selectors come from the existing pinned asset registry: Qwen Four uses
its own step-128 weights at layers 27/31/35/39; Qwen Eight uses all eight
step-640 weights at 3/7/23/27/31/35/39/63; Llama Eight uses its pinned BF16
weights at 12/17/18/19/23/26/28/29. Do not substitute a subset of Eight for Four.
Preserve released learned backbone constants, QKV/O, ordinary attention/RoPE,
quantization and tokenizer. No training, selector updates or requantization.

After the performance pass, use the same sealed 30 IDs, six excluded pilots,
greedy native EOS, 4096 reasoning/128 final caps and fresh document-omitting
final Generator. Preserve actual model-native prompt hashes/counts, generation
lengths, caps, parse state, pruning exposure and all paired outcomes. Share
Qwen Original scores only under exact identity. Keep generations/models local;
export portable scalar evidence. No new quality job has been launched for
this campaign yet.
