<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Current-main native OGA progress

HIP-EP main `fb920e3822f7782c630ab45ebf8ff6ca53f528f5` was merged and pushed
in `e61143f2e931620c665d15b74d9d3d4d2a454ffb`. The draft PR and remote head
were verified equal at that publication; `publication-at-main-merge.json` is
that dated snapshot. New driver/setup work follows on the same branch.

The isolated build uses main's LLVM 24 pin, ROCm 7.16.26375, ORT 1.31.0 and
GenAI fork revision `5431cbd3129c60a882a1e19c942159735f10d287`, without extra
patches. Current status is **compiling**. Configuration, five native-driver CPU
tests, three historical-driver CPU tests, eight independent CPU-oracle fixtures
and all 36 native prompt/token checks passed. GPU qualification, fresh paired
performance and native OGA CoT have not started. These CPU checks are not GPU
or quality acceptance. `status.json` records the snapshot and process identity.
The four `*-dependency.json` receipts retain the current-main CI artifact IDs,
workflow heads and verified archive SHA256 values, including the pinned SDK.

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
