<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Native OGA AMD-export matrix

This campaign adds Qwen Four and Llama Eight to the native OGA comparison and
refreshes Qwen Eight on main `87b8738c7abd36a0ea297bf4a7fcb7894f6cfd63`.
It includes main's grouped GEMV changes. The preceding Qwen-only measurements
at `fb920e3` remain revision-specific evidence, including their Original scores.
OLMo 3–7B is excluded at the user's instruction because a matching AMD export
is unavailable. A different AMD OLMo 1B export is not a valid substitute.

Use [the isolated build procedure](SETUP.md), with a fresh build/install prefix
and unique target name. The pinned LLVM 24, ORT 1.31, GenAI 0.19 fork and
ROCm 7.16 dependency configuration is unchanged between these main revisions.
Never replace a loaded installation or transplant generic kernels from an old
TurboQuant build. Run the complete lit suite before native qualification.

The intended native profiles are:

| Profile | Frozen selector asset | Released AMD backbone |
|---|---|---|
| `qwen-four` | Its own step-128 Four checkpoint | `amd/Qwen3.8-27B_gpuep_1.0_gpu_128` at `9b37cf56a001720ba7ce98ff80ea651b02e5931b` |
| `qwen-eight` | All eight updated step-640 selectors | The same Qwen release |
| `llama-eight` | Eight BF16 selectors, update 640 | `amd/Llama-3.1-8B-Instruct-awq-g128-int4-onnx-directml` at `adcb28bae3b6e517849539595785e1d5d542a2a0` |

Fetch complete immutable model snapshots and their HF `?blobs=true` manifests.
Fetch selectors with `scripts/qsa/selector_assets.py --variant <profile>`;
Llama's private repository requires the user's existing HF access. Selectors
remain BF16. Use a separate CPU export environment and matched native OGA
runtime environment; no Torch or older HIP runtime enters GPU qualification.

```powershell
python scripts/qwen_oga_qsa/prepare.py --release <qwen-snapshot> `
  --selector-asset qwen-four --label release-four-v1
python scripts/llama_oga_qsa/prepare.py --release <llama-snapshot> `
  --manifest <llama-immutable-manifest.json> --output <fresh-llama-derivative>
```

Qwen's existing byte-verified Eight derivative can be reused unchanged.
Both exporters check release files, frozen tensor bytes and unchanged learned
backbone constants/non-selected nodes. Llama adds selector-only FP32 tables by
lossless promotion of the first 65,536 rows of the release's FP16 RoPE tables.
Its ordinary Q/K rotary nodes/tables remain unchanged. Its selectors pool four
raw keys before ordinary RMS and full-width RoPE, with 512 historical blocks
plus the causal current block. This differs from Qwen's normalization and RoPE.

The Llama `LlamaOgaQsaGroupQueryAttention` operator adds native `IndexerCache`
IO and a host past-length scalar to the historical operator's inputs. OGA owns
the BF16 selector cache per Generator. Temporary projection/ranking/attention
scratch belongs to the session workspace and carries no conversation history.
Full ordinary FP16 KV remains resident. No QSA GenAI patch is required.

Create `<work>/matrix.json` with these fields. Use absolute paths. Each profile
has its own immutable export root, protocol and input qualification; all share
the exact same build proof and runtime installation:

```json
{
  "profiles": {
    "qwen-four": {"work": "<work>/qwen-four", "models": "<four-export>"},
    "qwen-eight": {"work": "<work>/qwen-eight", "models": "<eight-export>"},
    "llama-eight": {"work": "<work>/llama-eight", "models": "<llama-export>"}
  },
  "environment": {
    "QSA_OGA_HIP_EP_INSTALL": "<new-install>",
    "QSA_OGA_ROCM_ROOT": "<verified-sdk>/rocm",
    "QSA_OGA_GENAI_PATH": "<matched-runtime>/Lib/site-packages",
    "QSA_OGA_MEMORY_COUNTER": "<new-build>/windows_memory_counter.dll",
    "ORT_DISABLE_TELEMETRY": "1"
  }
}
```

Set `QSA_OGA_PROFILE`, `QSA_OGA_WORK_DIR`, `QSA_OGA_MODEL_ROOT` and the shared
environment paths before running `prepare_prompts.py` for each profile. It
verifies all 36 sealed pilot/test prompt bodies, released templates and native
token IDs without constructing a GPU Model. Preserve native tokenization,
including differences from Transformers; never truncate to fit a cohort bin.
The supported process-local `ORT_DISABLE_TELEMETRY=1` setting is identical
for every arm and avoids an observed native telemetry shutdown hang. It does
not alter model or kernel behavior.
Use each profile's own `protocol.json` and copy the completed shared build
proof into its work directory before launching the runner.

```powershell
$env:QSA_OGA_WORK_DIR = '<work>'
python scripts/qwen_oga_qsa/matrix.py --through performance
# Once every intended performance row is complete and audited:
python scripts/qwen_oga_qsa/matrix.py --through quality
```

The runner performs independent NumPy BF16 feature/ranking and native append
controls, fresh Original/QSA full-support comparisons, interleaved Generators,
pending-token append, reset and EOS controls before timing. Performance is B1,
16,384/32,768/65,408 input tokens, 128 emissions, one exact-shape warmup and
three measured requests per arm/shape. Qwen's Original is executed once and
explicitly shared by Four and Eight. All three Qwen arms rotate trial order;
Llama uses balanced paired order. CPU-wall prefill, TTFT and decode timers are
independent and synchronized. No measured request or slow trial is discarded.

The released Llama graph emits logits for every prompt position; Qwen emits
only its last position. Preserve each graph's output-head work in both arms.
Passive validation selects Llama's last position from `GetOutput`; it never
calls `GetLogits` to advance a pending token. Performance does not add this
validation read to its timed phases.

The 128 emissions contain 127 logical decode forwards. Source-derived native
decoder session calls additionally include Qwen Original's first recurrent
capture fixup. Llama has no recurrent-state fixup. All native overhead remains
in the timers; these counts are not a claim of HIP-EP graph replay. Memory is
requested live/peak allocation through the instrumented EP imports, including
retained pools, rather than physical WDDM residency or total system RAM.

GPU work remains serial with AC, contention preflight, and the unchanged 4-GiB
available-RAM guard. Preserve failed attempts and investigate software failures.
Scored quality follows all performance: the same 30 shared CoT IDs, six
excluded pilots, greedy native EOS, 4096 reasoning and 128 final tokens, and a
fresh document-omitting final Generator using that variant's own reasoning.
Store generations locally and export only scalar evidence. Qwen Original can
also be shared for quality under exact build/model/input identity.

`matrix_report.py` aggregates all three timing rows and writes the portable
packet to `docs/reproducibility/amd-oga-qsa-matrix`. It must not label pending
quality complete. The existing source Llama cached-logit discrepancy remains
a transfer limitation; native destination controls do not establish parity
with the source training runtime.
