# SparsePagedAttention FP16 native UT

This paged leaf exercises hip_sparse_paged_attention in the existing shared
dynamic_sparse_attention_kernel.hip. No attention math is copied. This is not
numeric coverage of the nonpaged DynamicSparseAttention entry: local builds
provide fail-fast boundaries only for that unused entry's dense-GQA references;
packaged builds link the production kernel DLL with no such boundaries.

make build/test/test_custom HIP_SDK=<sdk> FLATBUFFERS_INC=<headers> FLATC=<flatc>
uses the owning Makefile, production TU/resolver and real LUT when present.
MODE=lookup is LUT first with production online preparation/cache on a miss.
MODE=autotune bypasses the LUT. HIPDNN_SPARSE_PAGED_ATTENTION_LUT_LOG=1 logs cold
load/resolution; warm configuration memo reuse does not issue another lookup.
The model-facing wrapper and old native ABI stay unchanged. The key uses
CPU-known shapes, selection width and logical block-table capacity; device
selected_counts and selected_indices remain current inputs on every call.

COVERAGE=1/2/3 selects one/two/four typical query/history/selection widths.
The same64 semantic profiles and empty-selection/error probes remain at each
tier: D128/D256, query-head ratios1..16, packed multi-request rows with an
empty request, alias/distinct caches, power-of-two/non-power-of-two page sizes,
identity/permuted/unmapped maps, positive/zero scale, full/half/zero/ragged
counts, ordered/random/duplicate/invalid selected indices.
TIMING=screen/standard/confirm uses common ut-adaptive-v3; standard is default.
Readonly inputs/history, appended K/V, output/workspace guards and CPU FP32
softmax are checked. Every successful measured row has the executed tuple and
shared timing binding. Operand-copy limits and single-copy fallback remain
visible; they do not certify cold-cache residency.

test_custom exposes B H G D P S M QLENS PAST MAX_SELECTED COUNTS COUNT_PATTERN
INDICES MAP ALIAS SCALE SEED CONFIG SYNC_DIAGNOSTIC ERROR. P/M=0 derives enough
pages/columns. QLENS/PAST contain B comma-separated values. COUNTS overrides
the pattern with T signed per-token counts; the kernel clamps them to[0,K].
COUNT_PATTERN=full/half/one/zero/ragged/causal. INDICES=ordered/random/duplicates/invalid.
MAP=identity/permuted/unmapped. ALIAS=0/1. SCALE=0 means uniform logits, not an
implicit scale; set1/sqrt(D) explicitly for standard attention.
CONFIG is optional waves=<n>;splits=<n>, or default for the original heuristic.
ERROR=none/config/workspace/scale/alignment selects expected-rejection probes;
workspace requires the original geometry to allocate split workspace.

RANK=1 builds the shared UT ranking adapter with a private empty registry.
HIPDNN_UT_RANK=<leaf,shape,priority,config CSV> selects cases;
HIPDNN_UT_RANK_CATALOG=1 emits all normalized legal launch tuples without GPU
work; HIPDNN_UT_RANK_REFERENCE=1 requests the existing sequential reference.
The op-local update_lut.py rank-* commands consume the same native results.
Candidate zero preserves the original waves/split heuristic. Candidate splits
never exceed the original workspace capacity. LUT JSON indices are not native
candidate IDs. Native recipes retain counts/index/map/seed semantics; measured
runtime aliases must not collide with different configurations.

SYNC_DIAGNOSTIC=off is normal gated timing. control/readback are explicitly
diagnostic ungated complete-call modes: readback additionally copies current
counts to pinned host memory and synchronizes before attention. Use the same
explicit CONFIG on both to isolate the additional readback/barrier. These
operator diagnostics do not model an entire upstream indexer or model pipeline.
They never change which indices/counts the kernel actually consumes.

OFFLOAD defaults to --offload-arch=gfx11-generic; concrete gfx1170/gfx1171
builds use the same source and their own LUT_ARCH. Native GPU validation is
recorded per chip, not inferred from successful compilation elsewhere.
BASELINE_SOURCE=<exact original shared TU> is an optional local comparison
build, RANK=0 only; it does not provide the new configured API or tuner.
No full EP build is needed for these native tests.

causal counts use min(K, past+j+1). shuffled indices are unique valid keys
spread across the visible context in a seeded random order; they model sparse
selection without padding/duplicate bias. random retains invalid-index guards.

The suite also checks all-empty requests with distinct and aliased pools, plus
four fixed runtime-reuse probes (D128/D256 x distinct/aliased). Each reuse probe
keeps every device pointer and CPU configuration key unchanged while five
full/one/zero/half/full selections replace the device metadata. Every output,
cache byte and guard is checked against an independently prepared CPU result;
the complete-call config must remain the same. These are untimed safety probes,
reported as SPARSE_PAGED_REUSE and runtime-reuse CSV rows. Custom/perf/rank calls
do not repeat them.

All integer head ratios1..16 run at every tier, crossed with D128/D256 and
distinct/aliased pools. Typical lengths alone thin by tier:71/136/266 suite
cases for COVERAGE1/2/3, plus the four untimed runtime-reuse probes.
