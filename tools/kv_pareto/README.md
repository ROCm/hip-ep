<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# KV-Pareto reproduction and qualification

For Linux on the R9700 and RX 9070 XT, see the
[gfx1201 campaign](../../docs/design/gfx1201-kv-cache.md).

These Linux tools generate model configurations, test the GenAI cache
lifecycle, and reproduce attention/model measurements. All imports are included
here; a private experiment checkout is unnecessary. Run from the hip-ep root.
Use a package built from the implementation being tested, its matching SDK and
CI-built ORT/GenAI wheels. Rebuild and use fresh model compilation caches after
kernel/runtime changes. The GenAI 0.19 CI fork includes PR 2875; package receipts
identify actual dependency commits. An official wheel is not assumed equivalent.

## Environment

Set `PACKAGE`, `SDK`, `MODEL` and `OUT` to absolute paths. `MODEL` is the original
`amd/Qwen3.8-27B_gpuep_1.0_gpu_128` directory containing its `genai_config.json`,
ONNX files, tokenizer and external weight data. The recorded model revision is
`9b37cf56a001720ba7ce98ff80ea651b02e5931b`. `OUT` must be on the same filesystem
as `MODEL`: preparation hard-links weights rather than copying 16 GB. Use Python
matching the wheels' ABI (the measured CI package uses CPython 3.14). Linux CI
binaries also require a compatible glibc/C++ runtime; any private loader setup
is recorded in the campaign's runtime-isolation manifest.

```bash
python -m pip install -r tools/kv_pareto/requirements.txt
python -m pip install "$PACKAGE"/wheels/*.whl
export HIP_PATH="$SDK"
export HIPEP_V3_PACKAGE="$PACKAGE"
export HIPEP_EP_LIBRARY="$PACKAGE/lib/libhipgpu.so"
export HIPEP_KERNEL_LIBRARY="$PACKAGE/lib/libcustom_kernels_gfx11-generic.so"
export AMDGPU_EP_PATH="$HIPEP_EP_LIBRARY"
export LD_LIBRARY_PATH="$PACKAGE/lib:$SDK/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$PACKAGE/bin:$SDK/bin:$PATH"
export HIPDNN_EP_STRICT=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
unset HIPDNN_EP_DEBUG HIPDNN_EP_PERF HIPDNN_EP_USE_RING_ATTENTION HIPDNN_EP_USE_KV_PARETO
```

The package must contain `hip-ep-revision.txt` with its verified build checkout
SHA. If the CI artifact omits it, obtain the actual checkout SHA from the build
log, add the marker locally, and record that addition in provenance. Never infer
it from an unverified current working tree. Optional `HIPEP_BENCH_PROVENANCE` and
`HIPEP_RUNTIME_ISOLATION` point to JSON manifests copied into the receipts;
`HIPEP_BENCH_PLATFORM` describes the actual SDK/hardware.

## GenAI lifecycle regression

```bash
HIPDNN_EP_USE_KV_PARETO=1 python tools/kv_pareto/check_genai.py \
  --heads 16 --allocation-mode custom-config --work "$OUT/genai-h16"
HIPDNN_EP_USE_KV_PARETO=1 python tools/kv_pareto/check_genai.py \
  --heads 24 --allocation-mode custom-config --work "$OUT/genai-h24"
```

This generates a one-layer decoder with seed 227, vocabulary 16, four KV heads,
D256 and H16/H24. Embedding tables supply FP16 Q/K/V; logits are the first 16
channels of head 0's attention output. The FP64 reference attends to the same
dequantized history plus direct FP16 new K/V. The 5e-3 absolute bound checks
kernel execution, not full-model quality. Results record the reference, seed,
table hashes and NumPy version. Checks include actual width 140, every encoded
row's bytes, six decode steps, two appends, a pending generated token, and
old-row preservation. Unsupported options must fail. `direct8` sends the
bits-only option directly to GenAI and exercises its unsupported width-130
allocation; the supported route declares width 140 in ONNX and places codec
options in HIP-EP custom configuration.

## Prepare a model and run bounded quality checks

```bash
python tools/kv_pareto/prepare_model.py --model-dir "$MODEL" --variant fp16 \
  --max-length 16384 --embedding-amdgpu --out "$OUT/quality-fp16"
python tools/kv_pareto/prepare_model.py --model-dir "$MODEL" --variant k8v8 \
  --max-length 16384 --embedding-amdgpu --out "$OUT/quality-k8v8"
python tools/kv_pareto/quality.py --fp16-model "$OUT/quality-fp16" \
  --k8v8-model "$OUT/quality-k8v8" --out "$OUT/quality"
```

The controller runs stock and K8V8 serially in separate processes, keeping
weights and the authored fixture IDs identical. Three fixed-token probes use
512/4K/8K contexts and 32 scored tokens each (96 total). It records full logits
locally and compares teacher-forced trajectories using NLL, KL and centered
logit relative L2. Contexts repeat the authored passages; targets are their
first 32 tokens. This is not a representative perplexity corpus. Twelve access-code retrieval
cases span 2K/8K with target records early/middle/late; six include append after an eight-token generated
acknowledgement, with its last token pending. A retrieval succeeds when the
first five-digit code returned matches the target. Append acknowledgement
histories can differ between modes and are retained in the receipts.

Provisional diagnostic criteria, chosen by Codex for this campaign, are saved
**before evaluation**: stock must retrieve at
least 10/12; K8V8 may lose at most one correct case; mean NLL increase must be at
most 0.10 nats/token, mean KL at most 0.02 nats, and maximum centered-logit
relative L2 at most 0.05. The script fails if any criterion fails. These are
bounded diagnostic criteria, not requirements from Rajeev, the repository or
the paper. A failed criterion remains visible alongside task and distribution
results; it is not automatically a project merge gate. These are not
a LongBench score, general answer-quality proof, or a measured Pareto optimum.
Quality checks run separately from performance: logits readbacks affect timing.

## Reproduce warmed performance

```bash
python tools/kv_pareto/attention_campaign.py --out "$OUT/attention" --rounds 3
python tools/kv_pareto/model_campaign.py --out "$OUT/model" \
  --model-dir "$MODEL" --rounds 3
```

Run these GPU jobs serially. The default attention campaign covers 128–256K
contexts (108 fresh process legs); the model campaign covers 128–64K prompts
and eight-turn 4K appends (99 processes / 162 request turns). Mode order rotates.
Each request is warmed; four selected tokens are excluded from model decode,
leaving 124 timed steps of 128 generated tokens. Compilation/loading/upload
and correctness readbacks are excluded. Attention checks record kernel error
against the dequantized-history FP64 oracle, total error against original FP16
history, and compression-only error between the two FP64 oracles.

Each output directory must be fresh. Status, raw samples, prompt hashes,
source/binary/driver hashes and summary medians are retained. A separate shader
bandwidth reference brackets model legs; the default minimum is 130 GB/s.
Linux GTT is a sampled whole-device memory counter, including other processes;
it is not a requested-allocation counter. Smaller smoke campaigns are possible
with `--contexts 128 4096 --rounds 1` or `--prompts 128 --skip-eight-turn --rounds 1`.
Do not label smoke results as the full three-round campaign.
