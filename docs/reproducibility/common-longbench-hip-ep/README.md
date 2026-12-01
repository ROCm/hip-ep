<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Shared LongBench v2 CoT: direct ORT / custom RTN on HIP-EP

These measurements use direct ORT sessions and custom RTN W4A16 exports, not native OGA or the AMD released quantized backbone. The separate AMD-release/OGA integration is tracked in [its design and status](../../design/qwen-qsa-native-oga.md). Historical results remain valid for this stack.

B1, fresh native Original versus Llama Eight, OLMo Four and Qwen Eight; same 30 scored IDs as the sealed MI355X shared cohort. Greedy/native EOS, 4096 reasoning and 128 final caps, no truncation. Six excluded pilots per variant qualify capacity, tokenization, cache reset, EOS/scorer and prefix replay before scoring. One resident variant at a time; unchanged 4 GiB available-RAM guard and AC requirement.

| Model | State | Original | QSA | Lost / gained |
|---|---|---:|---:|---:|
| llama | complete_audited | 8/30 | 11/30 | 1 / 4 |
| olmo | complete_audited | 8/30 | 8/30 | 4 / 4 |
| qwen | complete_audited | 20/30 | 20/30 | 3 / 3 |

## llama: native reasoning contexts

These bins use actual native reasoning prompts, independently of the shared cohort labels. Scores are descriptive; small bucket counts do not establish a context-dependent effect.

| Native reasoning prompt | Cases | Original | QSA | Lost / gained |
|---|---:|---:|---:|---:|
| ≤16,384 | 11 | 3 | 3 | 1 / 1 |
| 16,385–32,768 | 10 | 3 | 5 | 0 / 2 |
| 32,769–65,536 | 9 | 2 | 3 | 0 / 1 |

Scored worker time: 46.8 min; excluded pilot worker time: 12.4 min. Includes startup, checks and durable writes within workers; excludes earlier driver preparation and between-worker preflights. Natural trajectories differ, so this is not a controlled throughput comparison.

| Variant / stage | Output tokens | Native EOS stops | Token caps | Pruning-active stages |
|---|---:|---:|---:|---:|
| Original / reasoning | 11541 | 30 | 0 | 0 |
| Original / final | 248 | 30 | 0 | 0 |
| Changed / reasoning | 10308 | 30 | 0 | 30 |
| Changed / final | 255 | 30 | 0 | 0 |

Unparseable final answers: Original 0/30; QSA 0/30. These remain scored outcomes.

## olmo: native reasoning contexts

These bins use actual native reasoning prompts, independently of the shared cohort labels. Scores are descriptive; small bucket counts do not establish a context-dependent effect.

| Native reasoning prompt | Cases | Original | QSA | Lost / gained |
|---|---:|---:|---:|---:|
| ≤16,384 | 11 | 2 | 3 | 1 / 2 |
| 16,385–32,768 | 10 | 2 | 3 | 1 / 2 |
| 32,769–65,536 | 9 | 4 | 2 | 2 / 0 |

Scored worker time: 143.0 min; excluded pilot worker time: 32.9 min. Includes startup, checks and durable writes within workers; excludes earlier driver preparation and between-worker preflights. Natural trajectories differ, so this is not a controlled throughput comparison.

| Variant / stage | Output tokens | Native EOS stops | Token caps | Pruning-active stages |
|---|---:|---:|---:|---:|
| Original / reasoning | 60894 | 17 | 13 | 0 |
| Original / final | 1074 | 24 | 6 | 0 |
| Changed / reasoning | 71556 | 15 | 15 | 30 |
| Changed / final | 1368 | 22 | 8 | 28 |

Unparseable final answers: Original 1/30; QSA 2/30. These remain scored outcomes.

## qwen: native reasoning contexts

These bins use actual native reasoning prompts, independently of the shared cohort labels. Scores are descriptive; small bucket counts do not establish a context-dependent effect.

| Native reasoning prompt | Cases | Original | QSA | Lost / gained |
|---|---:|---:|---:|---:|
| ≤16,384 | 10 | 3 | 2 | 1 / 0 |
| 16,385–32,768 | 10 | 8 | 8 | 2 / 2 |
| 32,769–65,536 | 10 | 9 | 10 | 0 / 1 |

Scored worker time: 285.9 min; excluded pilot worker time: 52.0 min. Includes startup, checks and durable writes within workers; excludes earlier driver preparation and between-worker preflights. Natural trajectories differ, so this is not a controlled throughput comparison.

| Variant / stage | Output tokens | Native EOS stops | Token caps | Pruning-active stages |
|---|---:|---:|---:|---:|
| Original / reasoning | 53689 | 25 | 5 | 0 |
| Original / final | 369 | 29 | 1 | 0 |
| Changed / reasoning | 53851 | 27 | 3 | 30 |
| Changed / final | 366 | 29 | 1 | 9 |

Unparseable final answers: Original 1/30; QSA 1/30. These remain scored outcomes.

Only `complete_audited` model exports contain audited paired outcomes. Software/capacity failures remain missing outcomes, never incorrect answers. Capped and unparseable completed answers remain in denominators.

- Per-model exports: `llama-results.json`, `olmo-results.json`, `qwen-results.json`. Exactly 30 question outcomes are emitted only after full variant integrity checks and both 30-case scored runs. Each exports the paper-compatible `model`, `mode`, `layers`, `question_outcomes`, exact reasoning prompt hashes/native lengths and paired correctness.
- `*-stage-scalars.json` retains actual stage input/output counts, EOS/cap state, pruning exposure, output hashes, phase wall time and identities. Raw text/token generations and dataset/tokenizer payloads stay only in `_local/common-longbench/`, outside Git.
- Shared buckets use cross-model maximum native DIRECT lengths (10/10/10). Native reasoning and native DIRECT buckets are reported separately. Do not substitute shared labels for stage-native context lengths.
- `*-pilot-runtime-estimate.json` uses measured native pilot prefills, context-specific decode costs and natural pilot outputs. These are planning estimates, not confidence intervals or a speed benchmark.
- CPU-only preparation/build for the separate AMD-release OGA integration overlapped late Qwen runs. Qwen wall times include that background CPU load; no additional GPU job was scheduled.

The tokenizer configuration version used for the sealed source cohort is pinned separately from backbone weights. Every one of 108 pilot/scored reasoning prompt token sequences was checked against source CPU tokenization; the official Instruct W4A16 Llama weights remain unchanged. Every final prompt uses that variant's reasoning and the upstream document-omitting answer template, with a fresh logical cache at past=0.

Source MI355X Llama cached HIP-versus-training-runtime discrepancy remains unresolved. Destination numerical/control checks and these subset outcomes do not establish accepted general long-context quality. Each backend needs its own Original control; destination native W4A16/FP16 differs from source precision. Exploratory paired bootstrap intervals use 10000 draws, seed42; small native buckets are descriptive and have no multiplicity correction.

```text
python scripts/longbench_hip/prepare.py
python scripts/longbench_hip/run.py
python scripts/longbench_hip/report.py
python scripts/longbench_hip/audit_packet.py
```

`protocol.json` preserves the frozen authorization; `status.json` records current execution. The sealed files named in `protocol.json` and the exact source tokenizer assets must first be mirrored into `_local/common-longbench/data` and `tokenizers/<model>` via authorized read-only access. No training, base-weight change, Qwen Four campaign or direct-answer campaign is part of this run.

`campaign-receipt.json` binds the supervisor and worker sources to the byte-preserved `driver-source/*.py.txt` snapshots. These retain the exact measured bytes independently of Git source-file line-ending conversion. Per-model identities additionally bind native inference code, runtime binaries, graphs, backbone constants and frozen selectors.

The portable packet audit requires only the committed evidence; use `--partial` while a campaign is still running. Full `report.py --reaudit` additionally requires the private raw stages, sealed inputs and tokenizer assets. Completed model exports are otherwise reused without re-tokenizing them during progress refreshes.

`report-source.py.txt` preserves the report generator's exact bytes. Its byte hash and the current entrypoint's normalized LF hash are both recorded, so a clean checkout can verify the generator across Git line-ending conversion.
