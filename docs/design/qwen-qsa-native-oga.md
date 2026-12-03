<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Qwen Eight on the AMD release through OGA

**Current baseline:** HIP-EP main
`fb920e3822f7782c630ab45ebf8ff6ca53f528f5`, fetched on 2026-12-01, is merged in
`e61143f2e931620c665d15b74d9d3d4d2a454ffb` and pushed to draft PR #1650. The
isolated rebuild uses main's LLVM 24 pin, ROCm 7.16, ORT 1.31.0 and GenAI fork
commit `5431cbd3129c60a882a1e19c942159735f10d287`, with no additional patches.
The build/install, 792 compiler tests (19 unsupported), CPU driver/oracle tests
and all 36 native prompt checks passed. Current-main native OGA qualification
passed for Original and Eight, including full-support equality, native lifecycle,
cache/EOS, active pruning and 68 append/eight projection/eight ranking controls.
Fresh paired performance is complete and audited at 16K, 32K and 65,408 input
tokens. The audited shared 30-case CoT scores are **19/30 Original and 15/30
Eight**, with four losses and no gains. Losses occur in all three native context
bins (1/1/2); this small subset does not establish a context-length trend or
accepted long-context accuracy. See the [current-main results](../reproducibility/qwen-oga-eight-hip-ep/README.md),
[setup](../../scripts/qwen_oga_qsa/SETUP.md)
and the [current-main progress/provenance packet](../reproducibility/qwen-oga-current-main/README.md).
TurboQuant is a methodology reference only. Only Qwen Eight has this native OGA
integration; OLMo/Llama retain their historical direct-ORT paths.

The first unscored CoT final stage exposed native EOS readback behavior: the
AMDGPU CPU greedy sampler exposes terminal EOS through `GetNextTokens` but
omits it from `GetSequence`. The driver now accepts only that exact terminal-EOS
omission. Nine CPU regressions, both EOS IDs in both native arms and a replay of
the failed natural final stage passed. An AST audit proves that this changes
only the post-generation assertion, leaving the measured performance path,
shipping model, kernels and native lifecycle unchanged. The failed attempt and
both source snapshots are retained in the results packet. No scored cases had
started; all 12 corrected pilots and all 60 scored model-case evaluations then
completed with one corrected driver identity.

The earlier cross-version diagnostics are preserved in the
[revision-specific audit](../reproducibility/qwen-oga-integration-audit/README.md).
Its queue stopped after the active worker finished cleanly; no quality ran on
that superseded build. No preceding-build timing is a current-main control.
The existing [shared CoT packet](../reproducibility/common-longbench-hip-ep/README.md)
uses direct ORT and custom RTN W4A16 exports. Those results remain valid for that
stack and are separate from this AMD-release comparison.

The fixed starting artifact is `amd/Qwen3.8-27B_gpuep_1.0_gpu_128` at
`9b37cf56a001720ba7ce98ff80ea651b02e5931b`, with GenAI 0.19.0 and ORT 1.31.0.
CPU verification checked all 15 release files against the immutable Hugging Face
manifest, including full external-weight SHA256 values and Git blob identities
for small files. The shipping directory remains unchanged.

The decoder has 16 native GQA nodes and 48 recurrent attention blocks. The eight
replacements are zero-based layers 3, 7, 23, 27, 31, 35, 39 and 63. Their main
queries and keys have already passed through the released normalization and
M-RoPE graph. Those nodes, QKV/O projections, gates, packed learned constants,
embedding, output head, tokenizer and non-selected attention stay unchanged.
The update-640 BF16 selector tensors are copied byte-exactly; there is no new
training, calibration, requantization or BF16 backbone reconstruction.

## Graph and lifecycle work

The CPU derivative replaces only eight attention nodes and adds 32 selector
constants. Its unchanged backbone/node/ordinary-input/output assertions passed.
CPU export is not an OGA execution qualification.

Native OGA must own the selector history for each Generator. GenAI 0.19 includes
an `IndexerCache` manager for rank-three device tensors, with a compression ratio
of four and per-generator allocation/reset/append bookkeeping. Its cache layout
can carry the pooled selector keys plus the four-token tail. The release routes
through `MultiModalLanguageModel` / `DecoderState`, which already attaches this
manager. No companion GenAI patch is required. Original has no indexer inputs and
retains its existing behavior. The existing generic indexer kernel accepts
FP16/FP32; the specialized QSA bridge retains the frozen BF16 rounding contract.

The new `com.amd::QwenOgaQsaGroupQueryAttention` bridge has 17 inputs and four
outputs. It adds an external selector-cache input/output at each of the eight
nodes and the native indexer manager's past-length scalar. The ordinary
KV inputs/outputs remain unchanged. The compiler/runtime must bind the external
selector state, preserve fresh-cache behavior and complete pooled blocks across
multi-token appends. The bridge, build and GPU qualification controls have
passed, and the paired performance and quality campaigns are complete. Existing direct-ORT graphs and measured binaries remain
separate. The three text-position planes must agree with native text positions;
the existing selector kernels already validate all three planes.

The cache is BF16 `[1,C,128]`, owned by native GenAI `IndexerCache`. Completed
pooled keys occupy its leading rows and the four-token tail starts at
`floor(C/4)`. Runtime checks enforce matching native KV capacity, in-place state
and batch one. Large temporary buffers use hip-ep's existing per-session
operator workspace, with stream-ordered reuse across attention nodes. Small
GEMM plans and BLAS workspace remain per node; semantic history lives in the
Generator's cache. Opt-in dispatch counters support pruning qualification
and are disabled during timing. The existing OLMo, Qwen Four/Eight and Llama
direct-ORT paths keep their original state contracts and measured installations.

CPU prompt qualification passed for the six excluded pilots and 30 scored IDs.
Native OGA renders the released Jinja template identically with thinking disabled,
but splits some whitespace runs differently from Transformers. Its token IDs
are deterministic and reconstruct the exact prompt text. Preserve this shipping
behavior: the largest native reasoning prompt is 60,181 tokens, requiring 64,277
including the full 4,096-token reserve. Each native count/hash is retained.

Qualification must exercise actual `onnxruntime_genai.Model`, `GeneratorParams`
and `Generator`: full-support short comparisons, native EOS, fresh Generator
replay/reset, pending-token flush and prompt append, long capacity, active pruning,
full GPU offload and unchanged released backbone bytes. Any unsupported native
operation or shipping numerical discrepancy must be recorded rather than fixed
by changing released weights or non-selected attention.

The 68 BF16 append controls, eight frozen decode projections and eight causal
rank controls passed. Native OGA lifecycle controls passed for the exercised
older binary and both fresh arms, including two interleaved Generators, pending
token flush, rewind zero and EOS. Fresh Original and Eight are bit-exact at all
five full-support lengths through 2,052 tokens. Active pruning and multi-token
append dispatch were observed.

The older exercised binary and this branch have different generic GEMM and
recurrent-kernel versions. Their Original logits differ, so its timings and
scores are not controls for this campaign. The difference is retained as a
cross-version diagnostic; the fresh same-build Original is the paired control.
The released graph and learned constants remain identical. FP16 describes graph
I/O and KV: shipping HIP-EP also has default-on DP4A activation packing to INT8
inside eligible GEMVs. That runtime default is preserved in both arms, rather
than overridden to match the earlier custom-RTN experiments.

Native graph-capture requests are another API constraint. Both arms use the
same default AMDGPU options. GenAI gives Original positive single-token graph
IDs and executes one recurrent-state save/extra decoder Run/restore fixup per
fresh Generator. Eight's host-length IndexerCache forces an eager request and
skips that fixup. HIP-EP has no graph-replay implementation for these requests.
All overhead stays timed. The fixed 128 emissions imply 127 logical advancing
decode forwards, with one additional source-derived decoder session Run for
Original. Raw receipts retain the field name `decode_model_forwards` for logical
steps; the portable packet includes an explicit clarification receipt. This is
an end-to-end native deployment comparison, not identical physical call counts.

## Completed measurement protocol

The isolated direct-ORT common CoT campaign finished first. All GPU work was
serialized, with one resident variant and unchanged loaded installations.

Fresh AMD-release Original versus Eight was measured at B1 with 16,384, 32,768
and 65,408 input tokens and the fixed 128-token decode workload. Use one initial
exact-shape warmup per arm, three balanced paired trials and medians. Record
CPU TTFT, prefill, decode excluding prefill, load/JIT, exact native API step/token
counts, and peak/steady tracked allocation with its scope. Both arms use the
same native options and one resident model at a time.

The subsequent quality pair uses the same 30 shared Qwen CoT IDs and sealed
source documents, native OGA template/tokenizer/EOS, 4,096 reasoning and 128 final
caps, the upstream document-omitting final stage and strict scorer. Preserve
actual prompt/output lengths, hashes, caps, failures and context-bin lost/gained
pairs. Software/capacity failures are missing outcomes. Record wrapper/token-ID
differences from MI355X. No TurboQuant experiment is authorized in this step.

Current local protocol, immutable release verification and run receipts live in
`_local/qwen-oga-current-main/`; `_local/qwen-oga-qsa/` preserves the preceding
build. Raw models and generations stay outside Git. The source
protocol in the sibling sparse-attn project is read-only from this project.
