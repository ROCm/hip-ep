<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Current-main native OGA progress

HIP-EP main `fb920e3822f7782c630ab45ebf8ff6ca53f528f5` was merged and pushed
in `e61143f2e931620c665d15b74d9d3d4d2a454ffb`. The draft PR and remote head
were verified equal at that publication; `publication-at-main-merge.json` is
that dated snapshot. Later driver and results commits retain that main revision
as an ancestor on the same branch.

The isolated build uses main's LLVM 24 pin, ROCm 7.16.26375, ORT 1.31.0 and
GenAI fork revision `5431cbd3129c60a882a1e19c942159735f10d287`, without extra
patches. The build/install and compiler suite passed: **792 passed, 19 unsupported**.
Nine native-driver CPU tests, three historical-driver CPU tests, eight independent
CPU-oracle fixtures and all 36 native prompt/token checks also passed.
Native OGA qualification passed for both Original and Eight, with exact full-support
logits, lifecycle/cache/EOS checks and active pruning. The independent native HIP
7.16 controls passed 68 append, eight projection and eight causal-ranking cases.
Fresh paired performance is complete and independently audited: 18 measured
requests and six warmups across 16K, 32K and 65,408 inputs. The separate
[native OGA results packet](../qwen-oga-eight-hip-ep/README.md) retains all raw
scalar rows, three-trial medians, phase timers, scoped memory and six additional
FP64-reference attention controls. Native OGA CoT is complete and audited:
**19/30 Original versus 15/30 Eight**, four losses and no gains. All 12 excluded
pilots and 60 scored model-case evaluations completed. Scored client wall time
was 117.30 min Original and 125.93 min Eight, about 4.05 h total. Losses occur
in every native reasoning bin (1/1/2 across 10/9/11 cases). These small-subset
results do not establish accepted general long-context quality; checkpoint 640
still misses its fixed 32K PPL gate.
`status.json` records the dated snapshot.
The four `*-dependency.json` receipts retain the current-main CI artifact IDs,
workflow heads and verified archive SHA256 values, including the pinned SDK.
`build-proof.json`, `qualification.json` and the per-arm control receipts bind
these checks to the actual source/binaries. `attempts.json` preserves the initial
ONNX Python hard-link reader failure and the bounded reader fix; no Model or
timing ran during that failed attempt.

Only Qwen Eight is integrated with the unchanged AMD released model through
native OGA. The [setup instructions](../../../scripts/qwen_oga_qsa/SETUP.md)
and [integration design](../../design/qwen-qsa-native-oga.md) describe the
compiler/runtime/cache ABI, version pins and qualification requirements.
`methodology-reference.json` verifies that the four generic GEMM/recurrent
sources equal main. GQA differs only through the preserved QSA child-cache
adapters, shown in `main-gqa-qsa-adapter.patch`; Original's numeric GQA path
remains main. Clean third-party source caches match main's declared tags.
No matched QSA/TurboQuant performance or semantic accuracy test has run.

The [preceding-build audit](../qwen-oga-integration-audit/README.md) retains its
passed controls, all 14 measured requests, six warmups and clean stop receipt.
Only 16K/32K completed all three pairs there; 65,408 has one measured pair.
None is reused as the current-main Original or pooled into new measurements.
The separate [completed direct-ORT/custom-RTN CoT packet](../common-longbench-hip-ep/README.md)
remains historical evidence for that stack. Raw models, prompts and generations
stay local. Manifest SHA256 values cover every portable file in this packet.
