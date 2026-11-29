# Paged MRoPE prefill

FP32 Q/K and cosine/sine, three-stream int64 positions, FP16 V/pools/output.
The production fused entry performs non-interleaved MRoPE (partial or full D),
FP16 conversion and paged append in one prepare kernel, then shared attention.
Positions select rotation rows independently from past lengths and page tables.
Out-of-cache positions copy the affected pair, matching standalone MRoPE.

`make test COVERAGE=1|2|3 TIMING=screen|standard|confirm MODE=lookup|autotune`
retains both layouts, partial/full dimensions, all position patterns, page maps,
ragged/inactive batches and rejection categories in every tier. Higher tiers
add longer contexts and page sizes. CPU FP32 attention precision thresholds
remain 0.002 prefill / 0.02 decode; pools and actual unfused-chain outputs must
match exactly, inputs and guards remain intact.

`make test_custom MROPE_LAYOUT=1 MROPE_SECTIONS=11,11,10 ROTARY_DIM=64
MROPE_SCALE=1 POSITION_MODE=distinct COMPARE=1` compares complete fused and
two production MRoPE + two Cast + Page calls, using the same selected attention
config and coherent rotating pools. No whole-model execution is involved.
Other geometry, map, window and error arguments follow `ut_interface.json`.
`POSITION_MODE=same|distinct|out-of-cache`; ROTARY and INTERLEAVED stay zero.

`RANK=1` enables existing UT_RANK candidate input/ranking and LUT refresh;
external `LUT_FB` is accepted, missing entries invoke the real production tuner.
Canonical shape keys include FP32 leaf identity, MRoPE layout/sections/scale
and positions. Attention configuration/schema remains Page v2; no fabricated
measurements or automatic copying of old FP16 timings. Release targets use
the existing OFFLOAD selection (`gfx11-generic`, `gfx11-7-generic`).

`--coverage N --list-cases 1` lists the actual suite keys without allocating or
launching GPU work. Every tier retains the explicit RoPE/window categorical
matrix: full context (-1 and 0), window one, a window crossing physical pages,
and a window larger than the context. FP16 covers RoPE off/on; the MRoPE leaf
crosses both layouts and partial/full rotation. D256 positive-window prefill
remains a rejection case; decode D256 positive windows are normal cases.
The native descriptor's reserved SOFTCAP field is a legacy ABI check only;
the HIP op and compiled runtime wrappers have no softcap parameter.

## Production runtime wrapper boundary

Build with `RUNTIME=1` and set `HIPDNN_UT_PAGED_RUNTIME=1` for a custom,
unpinned case. The FP16 leaf calls the actual `wrap_paged_attention` compiler
entry; the FP32 MRoPE leaf calls `wrap_paged_attention_mrope_v3`. The adapter
uses a real HIP stream, sticky session status, mapped scalar metadata summary
and grow-only scratch. It does not construct an EP or execute a graph/model.
Ordinary embedded FP16 RoPE is native-only; the compiled model uses its upstream
MRoPE chain, with the supported single-use chain fused into Page. The optional
ONNX attention hint remains live in IR and does not change the result.

Runtime correctness checks the CPU reference, complete caches and readonly inputs,
then verifies separate cache outputs and both aliased/distinct outputs after a
prior session error. The complete timed callback includes live metadata handling,
lookup/prepared selection, append, attention and explicit consumer stream
completion, plus FP32 MRoPE and FP16 conversion in the MRoPE leaf. Preparation
and first allocation are untimed. Profiling is disabled and no hold kernel is
queued; the owning shared timer, five groups and operand rotation are unchanged.
Native and runtime times are distinct boundaries and report the actual entry.

Use native `COVERAGE=1|2|3` for every native geometry/rotary/window/error category.
Runtime custom rejection cases cover live metadata and supported scalar/storage
failures. Scratch injection, native softcap, forced decode phase and size-overflow
injection are native-only; ordinary position/null-RoPE injections are native-only.
`RANK=1 RUNTIME=1` builds both capabilities; runtime execution with rank rows,
config pins or the original-Flash/unfused timing comparison is rejected.

### Deploying native winners through the model runtime

The `shape` field remains the complete native recipe for exact UT replay, including
ragged arrays, mappings and rotary/position modes. FP32 MRoPE recipes route to
their FP32 leaves; they must not be replayed as FP16 inputs.

For measured points, opt in to production aliases with the existing builder:

```sh
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py rank-build --base private-base.json --rank-log rank.log --out private.json --runtime-aliases
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py compile --out private.json --flatc <matching-flatc>
```

Each eligible point gains an optional `runtime_shape` key. The same FB indexes
both the native recipe and its runtime alias, using the existing configs/embedding
path. This optional field preserves older schema-2 FB compatibility. Scale=0 and
the equivalent explicit scale share a runtime key. Distinct native recipes that
map to one runtime key may share one config; conflicting winners fail explicitly.
Unrelated points, config indices and default lossless refresh remain unchanged.
Embedded FP16 RoPE and a native prefill recipe whose runtime phase is decode are
reported as ineligible aliases; tune the actual supported runtime class instead.

`RUNTIME=1` emits `UT_RUNTIME_KEY` and the actual selection origin. Validate a
deployment with a `RANK=0 MODE=lookup LUT_FB=<private.fb>` build and expect
`lookup:exact`, not only a matching config number. Without a usable table, the
entry retains production online preparation and caches the selected geometry.
Online mode deliberately bypasses the offline table. No default table is installed
by the refresh command.
