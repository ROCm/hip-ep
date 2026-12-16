# Paged MRoPE decode

FP32 Q/K and cosine/sine, three-stream int64 positions, FP16 V/pools/output.
The native HIP fused entry performs non-interleaved MRoPE (partial or full D),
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

## Native HIP boundary

This leaf exercises the retained native HIP MRoPE + Page implementation.
The public descriptor and entry points remain in `hip_custom_kernels.h`:

- `hip_paged_attention_mrope_f16_workspace_size`
- `hip_paged_attention_mrope_f16_prepare_v1`
- `hip_paged_attention_mrope_f16_configured_v1`
- `hip_paged_attention_mrope_f16_runtime_workspace_size`
- `hip_paged_attention_mrope_f16_runtime`

The FP32 Q/K, cosine/sine, positions and FP16 V/pools/output contract is unchanged.
Compiler automatic fusion and the high-level production wrapper are deferred.
`RUNTIME=1` and `HIPDNN_UT_PAGED_RUNTIME=1` are rejected explicitly; they do not
silently run a different timing boundary. The compiled model keeps its existing
separate MRoPE, Cast and ordinary Page calls.

All native coverage tiers, precision checks, custom inputs, external LUT input,
ranking and LUT refresh remain available. Native recipes retain their FP32 leaf
identity and must not be replayed as FP16 inputs. The optional `runtime_shape`
LUT key aliases address the native HIP dispatcher; model-wrapper integration and
its end-to-end validation will be added separately.

## Cooperative validation and streaming coverage

Every coverage tier includes B=256/257. Prefill additionally checks the
1024/1025 written-page boundary using page size one. The fused append path
uses a conservative host bound and retains separate validation/append when
the cooperative validator would otherwise require serial fallback.

For D128/D256 native decode, each unpinned, non-ranking case also checks every
catalogued streaming configuration (`mt=1`) against the same CPU reference,
complete cache contents, readonly inputs and guards. `STREAM_CONFIG_CHECK`
records these correctness-only checks; the chosen configuration is restored
before normal timing. Runtime-wrapper calls retain their own selection.
Streaming tuples may use non-power-of-two splits and nonzero BKV/HB fields;
the production catalog/validator is authoritative. Existing `mt=0` tuples and
LUT/JSON/FB configuration meanings remain valid. No new CLI argument is added.
