<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# KV cache choices on gfx1201

This Linux experiment uses HIP EP with Qwen3.5-9B on the Radeon AI PRO R9700
and RX 9070 XT. The model has eight full-attention layers with 16 query heads
(H16), four KV heads and head dimension 256. Qwen3.8-27B uses 24 query heads
(H24). Both use batch one, FP16 activations, external RoPE and causal GQA.

Standard FP16 remains the default. Ring changes the attention calculation and
retains the FP16 KV layout. Its floating-point results can differ from standard
GQA. KV-Pareto and TurboQuant are lossy. All four modes share the original
weights. The packed modes need separate model metadata. No retraining is required.

| Mode | Physical FP16 slots per K or V row | Bytes per row | Selection |
|---|---:|---:|---|
| Standard FP16 | 256 | 512 | Original dense model |
| [Ring](ring-attention.md) | 256 | 512 | Set `HIPDNN_EP_USE_RING_ATTENTION=1` |
| [KV-Pareto](kv-pareto.md) | 140 | 280 | Prepare `k8v8` and set `HIPDNN_EP_USE_KV_PARETO=1` |
| [TurboQuant](turboquant-kv-cache.md) | 66 | 132 | Prepare `tq4` and supply the matching D256 codec |

The compiler and runtime pass the query head count to the versioned kernel
entry points. The original entry points retain H24 behavior. Ring assigns
four or six query heads per KV head. On gfx12 it uses contiguous half tiles
for WMMA fragments. On gfx11 it retains the interleaved accumulator layout.
TurboQuant uses Ring on a fresh prompt, then attends over packed history and
the new dense rows during append. KV-Pareto works independently of Ring.

## Qwen3.5-9B measurements

Each value is the median of three fresh processes for the same prompt. The
FP16 column is decode tokens per second. Other columns show the change in
decode throughput relative to FP16. An asterisk marks the experimental length.

| GPU | Prompt | FP16 tok/s | Ring | KV-Pareto | TurboQuant |
|---|---:|---:|---:|---:|---:|
| R9700 | 4K | 92.41 | −0.5% | +1.3% | +0.1% |
| R9700 | 16K | 86.95 | −0.2% | +4.6% | +1.1% |
| R9700 | 32K | 79.89 | +1.6% | +9.5% | +6.2% |
| R9700 | 64K | 70.52 | +0.8% | +14.7% | +9.5% |
| R9700 | 128K* | 56.45 | +0.3% | +24.8% | +13.5% |
| RX 9070 XT | 4K | 93.09 | −1.1% | +2.4% | +0.2% |
| RX 9070 XT | 16K | 88.02 | +0.0% | +4.7% | +1.4% |
| RX 9070 XT | 32K | 81.10 | +0.7% | +8.4% | +4.9% |
| RX 9070 XT | 64K | 71.70 | +0.0% | +13.2% | +8.7% |
| RX 9070 XT | 128K* | 56.89 | −1.0% | +23.2% | +14.2% |

**KV-Pareto is the first option to try for long 9B decode on both cards.**
At 64K it kept first-token latency near 15 seconds and reduced sampled peak
VRAM by 0.59 GiB on each card. On the eighth turn with 4K new tokens per
turn it improved decode by 8.4% on the R9700 and 8.0% on the RX 9070 XT.
Small differences at 4K merit retesting on the deployment workload.

| GPU at 128K | FP16 | Ring | KV-Pareto | TurboQuant |
|---|---:|---:|---:|---:|
| R9700 time to first token (s) | 38.08 | 44.51 | 38.44 | 98.20 |
| R9700 sampled peak VRAM (GiB) | 14.73 | 14.73 | 13.63 | 11.76 |
| RX 9070 XT time to first token (s) | 38.11 | 44.32 | 38.17 | 97.03 |
| RX 9070 XT sampled peak VRAM (GiB) | 15.18 | 15.18 | 14.08 | 12.22 |

All modes retrieved all 30 codes per GPU, including follow-ups. On 96
teacher-forced predictions, maximum centered-logit relative L2 was 0.0485
for Ring, 0.0462 for KV-Pareto and 0.1900 for TurboQuant. Only TurboQuant
exceeded the provisional 0.05 limit on 9B. The strict TurboQuant encoder
check also found one differing code byte in the 4,096-token fixture for each
head count. Decode agreed with the reference over the stored bytes. Keep
TurboQuant experimental. A successful retrieval test alone cannot establish
general model quality.

## Qwen3.8-27B measurements on the R9700

The 27B export has 16 full-attention layers. Even the smallest 4K peak
was 18.86 GiB, so the RX 9070 XT was excluded from this full-model test.
The same three-round protocol and 8,192-token chunks were used.

| Prompt | FP16 tok/s | Ring | KV-Pareto | TurboQuant |
|---|---:|---:|---:|---:|
| 4K | 34.09 | −0.1% | +1.9% | +0.2% |
| 16K | 32.61 | −0.1% | +4.0% | +0.3% |
| 32K | 30.78 | +0.3% | +6.9% | +1.3% |
| 64K | 27.82 | +0.1% | +11.8% | +1.3% |
| 128K* | 23.12 | −7.6% | +20.3% | +1.5% |

At experimental 128K, KV-Pareto reached 27.80 tokens/s and reduced sampled
peak VRAM from 29.41 to 26.50 GiB. First-token latency went from 127.67 to
128.04 seconds. All three alternatives exceeded the provisional maximum
centered-logit relative L2 limit on this model. The measured values were
0.1828 for Ring, 0.1236 for KV-Pareto and 0.2290 for TurboQuant. Leave
standard FP16 enabled for 27B pending further evaluation.

## Reproduce on Linux

Build the compiler, runtime and kernels together with `HIP_ARCHITECTURES=gfx1201`.
Keep `HIP_EP_ENABLE_RING_ATTENTION`, `HIP_EP_ENABLE_KV_PARETO` and
`HIP_EP_ENABLE_TURBOQUANT` enabled. Use a fresh compilation cache and
the [matching ORT and GenAI environment](../../tools/kv_pareto/README.md).
Set `LIB` to the directory with the built libraries, `SDK` to the HIP SDK,
`MODEL` to the original export and `OUT` to a fresh directory on the same
filesystem as the model. Select one GPU with `ROCR_VISIBLE_DEVICES`.
Use the same codec on each machine and retain its manifest. Generating it
requires the [codec dependencies](../../tools/turboquant/README.md).

```bash
export HIP_PATH="$SDK" HIP_CUSTOM_KERNELS_DIR="$LIB"
export AMDGPU_EP_PATH="$LIB/libhipgpu.so" HIPEP_EP_LIBRARY="$LIB/libhipgpu.so"
export HIPEP_KERNEL_LIBRARY="$LIB/libcustom_kernels_gfx1201.so"
export LD_LIBRARY_PATH="$LIB:$SDK/lib:${LD_LIBRARY_PATH:-}"
export HIPDNN_EP_STRICT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset HIPDNN_EP_DEBUG HIPDNN_EP_PERF HIPDNN_EP_USE_RING_ATTENTION HIPDNN_EP_USE_KV_PARETO
mkdir -p "$OUT"
export XDG_CACHE_HOME="$OUT/cache"
python tools/turboquant/generate_codec.py --output-dir "$OUT/codec" --seed 42
k=tools/kv_pareto
for h in 16 24; do
  HIPDNN_EP_USE_KV_PARETO=1 python "$k/check_genai.py" --heads "$h" --work "$OUT/k8-$h"
  HIPDNN_EP_USE_RING_ATTENTION=1 python "$k/check_genai.py" --heads "$h" --cases stock --work "$OUT/ring-$h"
done
python tools/turboquant/check_dgpu.py --codec-dir "$OUT/codec" --out "$OUT/tq-check"
python "$k/dgpu_campaign.py" --model "$MODEL" --out "$OUT/timing" \
  --codec "$OUT/codec/codec.bin" --chunk 8192 --multi-turn \
  --prompts 4096 16384 32768 65536 131072
m="$OUT/timing/models"
python "$k/quality.py" --fp16-model "$m/fp16-131328" --ring \
  --k8v8-model "$m/k8v8-131328" --tq4-model "$m/tq4-131328" \
  --out "$OUT/quality" --extra-contexts 32768 65536 131072
```

The measurements used a staged GenAI native extension. For that setup put
the matching extension on `PYTHONPATH`, set `ORT_LIB_PATH` to the matching
ORT shared library and add `--native-genai` to both the timing and quality
commands. The runner records binary hashes. Wheel installs use version checks.

The runner sets the mode flags for each child. It checks initial prefill,
decode and append dispatch, physical cache shapes and retention of the
first 17 rows in every full-attention layer. These checks run separately
from timing. It rotates mode order, warms each process once and times the
last 124 of 128 generated tokens. Single-turn capacity is prompt length plus
256. The eight-turn case shares a cache with 33,920 slots. A fixed seed gives
the same synthetic input tokens in all modes. Generated history can differ.

Read `legs.json` for failures and per-process counters, `summary.json` for
complete medians and the individual JSON files for raw timings and prompt
hashes. VRAM and GTT come from the active device's Linux PCI counters every
50 ms. Peaks cover the whole process including warm-up and other activity on
the GPU. Use `--max-idle-mib` to skip busy starts and review peaks for activity
during a run. The RX 9070 XT 4K and 16K comparisons were repeated in full
after concurrent GPU use was detected.

Quality runs separately. The command writes all summaries and exits nonzero
on a provisional test failure. Check the additional retrieval counts separately.
The original 12 cases at 2K and 8K determine the short retrieval gates.
Six cases at each additional length cover early, middle and late placement
with direct and follow-up requests.
