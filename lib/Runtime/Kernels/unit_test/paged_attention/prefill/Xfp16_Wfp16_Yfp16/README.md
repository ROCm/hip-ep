# FP16 paged attention prefill

This native leaf calls `hip_paged_attention_f16` from the public header. It checks
FP32 attention (including split-half full-D RoPE and FP16 cache storage), readonly
inputs/metadata, complete pool contents and allocation guards. CPU references
are computed in process with up to eight threads. Errors return nonzero.

`make test HIP_SDK=<sdk> COVERAGE=1|2|3 TIMING=screen|standard|confirm MODE=lookup|autotune`
uses the owning shared v3 timer; defaults are COVERAGE=3, TIMING=standard,
MODE=lookup and OFFLOAD=--offload-arch=gfx11-generic. Pass OFFLOAD for another
release target registered by Kernels/CMakeLists.txt, as registered by the release build. Build
with `make build`; clean only your private BUILD_DIR with `make clean`.
`ADLX_INCLUDE` enables optional telemetry. Allocations, reference and input uploads
are outside the timer. The timed callback includes validation, Q/new-K RoPE,
append, attention and decode reduce. Each call reuses readonly past; repeated
append writes the same tokens, without accumulating history. Operand rotation
uses separate pool copies with the same immutable Q/K/V/metadata. The actual
working bytes/copies are logged; the 512 MiB allocation cap can limit rotation,
so small cases are not certified cold. HIPDNN_KERNEL_UT_WARM=1 requests one copy.
CPU checking and timing use separate optional GpuExecutionScope phases.

The complete size-checked entry `hip_paged_attention_f16_configured_v2` runs
metadata validation, Q/new-K RoPE, append, attention and reduce. Its final geometry
is `splits=N;bkv=N;hb=N;qw=N;mt=N;nd=N`. Decode accepts explicit power-of-two
splits from 1 through 64, or splits=0 for device-length adaptive selection; its
other fields are zero. Prefill candidates expose the legal HB/QW/MT or HB/ND
layouts of the shared GQA bodies, independently of physical page size. When a
request's logical table capacity exceeds 8192 keys, HB/ND prefill layouts are
also offered with splits=1: blocks walk 8192-key slices of the history and a
reduce merges the slice partials held in the workspace. Native candidate
enumeration and production validation govern the supported tuples.
Workspace queries cover the maximum split stride. The no-config public entry
uses the current geometry heuristic and device-length adaptive decode; the
legacy two-int configured API still rejects explicit decode splits=0.

MODE=lookup resolves an exact full native case key from the compiled Page FB.
Table op=paged_attention, PSHD/Fp16, schema2, ABI `paged_fp16_pshd_v2`, actual
chip arch and legal geometry must agree. Versioned winners use `configs_v2`;
legacy arrays remain preserved for migration and are ignored by the v2 loader.
Absent/miss/incompatible/corrupt table
or invalid config is logged as fallback, then runs complete-entry online selection.
MODE=autotune bypasses the table and selects among actual Page launch candidates
with the owning shared screen timer. Each candidate passes the same CPU reference
and storage checks; the selected complete entry then uses requested TIMING.
Online screen timing is selection evidence, separate from final timing.
`HIPDNN_PAGED_ATTENTION_CFG=default` selects actual no-LUT default; `id=N` or
`splits=N;bkv=N;hb=N;qw=N;mt=N;nd=N` pins final v2 geometry, logs fixed:pin
and conflicts with ranking. Legacy two-field requests are converted and validated.
Exact keys preserve q/past arrays, page geometry/mapping, RoPE/position/options
and seed. There is no nearest matching across incompatible ragged cases.

Production FP16 runtime lookup (RUNTIME=1 with HIPDNN_UT_PAGED_RUNTIME=1)
first checks exact capacity and actual-length aliases. On a miss it may reuse
the nearest measured actual-length alias for one request. Phase, H/G/D,
page size, window and scale must agree; Q/KV lengths use log2 distance,
with physical pool/table capacity only breaking ties. Every candidate still
passes production config validation against the current descriptor. Native
ragged/seed keys remain exact; capacity bounds are not treated as actual
lengths. Multi-request and MRoPE aliases keep the previous exact/online route.
A genuine miss uses the Page tuner, never the ordinary GQA table.
HIPDNN_PAGED_ATTENTION_LUT_LOG=1 prints cold resolution source, current key,
measured key and resolver tuple; it is off by default and warm cached calls
do not print. On a miss the tuple is a default proposal, not the eventual
tuned configuration. Use the UT final binding for the executed tuple. A compatible-table load message alone does not establish a hit.
A capacity pre-probe may miss before an actual-length hit; use the final
source/config binding rather than counting every probe as a call.

Expected rejection and all-empty cases have no timing and retain a CSV row.
The output threshold inherits the dense leaf: decode relL2<2e-2, prefill <2e-3.
All FP16 cache writes and untouched inputs/storage are checked bit-exactly.

Every coverage tier retains HPG/D geometries, all mapping/rotary/window situations,
B=1/multiple/ragged/empty requests, append edges and all error categories. Tiers
thin only the explicit contexts {31,513,2049}; S={17,31,96} independently of BKV.
Prefill query rows include 3,17,33 and chunked history. Decode includes 16 fixed
splits, with empty splits on short/window-one cases.

`make test_custom` runs one case through the same correctness/timer path:

```
make test_custom HIP_SDK=<sdk> B=3 H=8 G=2 D=128 P=64 S=17 M=8 QLENS=3,0,17 PAST=16,17,18
```

Parameters match ut_interface.json: B=3, H=8, G=2, D=128; P=64 physical pages,
S=17 slots per page, M=8 table columns; QLENS=3,0,17,
PAST=16,17,18 (comma-separated arrays of B nonnegative integers); ROTARY=0,
ROTARY_DIM=0 (driver expands 0 to D), INTERLEAVED=0, MAX_POSITION=4096;
SCALE=0 auto or finite positive, WINDOW=-1 (nonpositive full causal), SOFTCAP=0;
MAP=permuted (ordered/permuted/shared), SEED=1119, ERROR=none, PHASE=prefill.
The phase must match this leaf. H is a positive multiple of G. D is
64/96/128/256, decode H/G is 1/2/3/4/5/6/8/16 plus 9 only at D128.
Shared mapping requires at least one readonly prefix page on active requests;
append pages are private. P/M must hold the chosen mappings. No allocator/COW
is implemented. T=sum(QLENS), cum and post lengths are generated in process.

ERROR selects a reproducible invalid descriptor or device metadata, while
keeping input allocation/reference safe: cum_start/cum_end/cum_order,
negative_past/decode_length/post_overflow/table_small/bad_page/position,
workspace/workspace_alignment/alias/pool_alias, softcap/negative_scale/nan_scale/
inf_scale/nan_softcap/interleaved/partial_rotary/geometry/
write_conflict/null_rotary/size_overflow/tensor_alignment.
The public header defines asynchronous status and page ownership; the test
checks host return, stream completion and the workspace device status separately.

The host validator runs before allocation/reference generation. write_conflict
needs two active (q>0) requests, including legal B2; it lowers the larger past
and maps its append-start page to the smaller-past request. The injected post
never increases. Metadata/storage errors require T>0; decode_length requires
T>=2 and valid decode geometry, table_small requires M*S<INT32_MAX, position
requires an active post>1. position/null_rotary normalize the injected RoPE
fields to full-D split-half. Inapplicable inputs return exit2 with the reason.
Host descriptor errors can still test T=0; ordinary B1/B2/empty requests remain
legal. Ordinary D256+window is supported in both phases.

External LUT / native ranking (no installed Page table required):

```sh
make build RANK=1 HIP_SDK=<sdk> FLATC=<matching-flatc> FLATBUFFERS_INC=<include> BUILD_DIR=out_rank
# Write seed.csv: leaf,shape,priority,config; one default row per full native
# shape printed by this driver. Use CSV quoting where necessary.
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py rank-catalog --candidates seed.csv --leaf-root <unit_test> --build-dir out_rank --out catalog.log
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py rank-candidates --candidates seed.csv --catalog catalog.log --out candidates.csv
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py rank-measure --candidates candidates.csv --leaf-root <unit_test> --build-dir out_rank --out rank.log
# A new chip starts from a private schema-2 base without points (the header
# of lut/gfx1151.json with gpu_arch set to the measured chip); a refresh starts
# from the shipped lut/<arch>.json. Only representative points qualify.
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py rank-build --base private-base.json --rank-log rank.log --out private.json
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py rank-report --from-lut private.json --rank-log rank.log --out report.csv --md report.md
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py compile --out private.json --fb-out private.fb --flatc <matching-flatc>
make test_custom MODE=lookup LUT_FB=<absolute-private.fb> LUT_ARCH=<actual-chip> HIP_SDK=<sdk> FLATC=<matching-flatc> FLATBUFFERS_INC=<include> BUILD_DIR=out_lookup <same-shape-args>
# Existing JSON -> default + old final geometry, preserving all unrelated keys:
python ../../../../hip/autotune/paged_attention/scripts/update_lut.py rank-seed --from-lut private.json --out refresh.csv
```

The CSV literal default line for this leaf's default custom case is:

```csv
leaf,shape,priority,config
paged_attention/prefill/Xfp16_Wfp16_Yfp16,prefill_B3_H8_G2_D128_P64_S17_M8_q3+0+17_past16+17+18_rope0_rD0_inter0_pos4096_scale0_win-1_cap0_mappermuted_shared0_seed1119_errnone,0,default
```

RANK=1 emits UT_CANDIDATES for HIPDNN_UT_RANK_CATALOG=1 and executes the existing
ut-rank-v3 screen/standard/conditional-confirm engine for HIPDNN_UT_RANK=<csv>.
Each candidate passes CPU/storage checks before timing; native ID0 is the real
no-table default. HIPDNN_UT_RANK_REFERENCE=1 selects independent sequential
confirm. Shared UT emits config-bound timing and UT_RANK selection records;
ordinary CSV is not used to mislabel multi-candidate rank work. Default is
required, invalid IDs/geometry/CSV fail, duplicate final geometry is removed.
The optional --launcher-json prefix of the common rank tools wraps the real
foreground executable for managed GPU execution; CPU catalog needs no lease.
JSON/FB parsing and embed happen at preparation/build, never in timed launches.
These commands write the selected output table; they do not install it globally.


`SHARED_PREFIX=0` / `--shared-prefix 0` uses one readonly page for MAP=shared;
a positive count shares that many tokens, must be page-aligned and readonly
for every active request. Canonical Q/newKV/history generation is independent
of the physical page mapping. Shared history has identical logical bytes.

Optional original-Flash diagnostic build (single case, not a second leaf):

```sh
make build COMPARE=1 FLASH_SOURCE=<exact-original-gqa.hip> HIP_SDK=<sdk> FLATC=<flatc> FLATBUFFERS_INC=<include> BUILD_DIR=out_compare
out_compare/test_paged_attention.exe --compare 1 <all-custom-shape-arguments>
```

The UT adapter isolates original production symbols and exposes its actual
in-process config cache, without modifying math. The original public Flash
entry performs its maintained no-LUT online tuning in untimed preparation.
The Page comparison's fallback is explicitly the original no-table default;
set HIPDNN_PAGED_ATTENTION_CFG=default for a pinned no-table comparison, or
supply a compatible FB for a real hit. Each side uses the same logical FP16
Q/newKV/history, lengths, FP16 cos/sin and scale. Logical byte identity is
recorded as FNV1a64; source/build evidence uses SHA256. Dense decode compacts
only active requests and stays batched; ragged prefill uses one stream/request
loop. Complete dense includes original RoPE and both append launches.
Original RoPE storage differences versus common FP32-then-FP16 rounding are
counted separately, while append is checked bit-exactly against the original
helper's actual output; readonly history/inputs/guards remain exact. Both
complete outputs use the same independent CPU reference and unchanged limits.
Five native timing entries distinguish complete Page/dense, original bare
Flash, and both cores on common post-RoPE FP16 operands; no subtraction of
noisy timings estimates stages. Same rotation count per pair is bounded by
512MiB per side; logs expose actual working/physical bytes and limitations.
Only named shared presets are used. COMPARE_RESULT/COMPARE_INPUT and native
CSV/UT_TIMING_BINDING provide per-entry identity, accuracy and timings.

`--compare-order 0|1` selects Page-first (0, default) or dense-first (1) complete timing order; alternate this diagnostic across pairs.

The public entry uses its geometry default, with device-length adaptive decode
splits. `MODE=autotune` explicitly calls production `preparePagedAttention` before
complete-call validation/timing. Preparation uses the shared GQA production tuner
on the validated buffers and permits synchronization; configured hot calls do not
tune or read metadata back. `HIPDNN_PAGED_ATTENTION_PRODUCTION_PREPARE=1` also
selects that route for the original Flash comparison (conflicts with public/pin).
The C `hip_paged_attention_f16_prepare_v2` API returns a size-checked config for
caller-owned reuse. V2 decode splits=0 denotes adaptive selection; the original
C two-int configured ABI continues to reject explicit splits=0.

For a complete-entry comparison, set HIPDNN_UT_COMPARE_COMPLETE_ONLY=1 to
skip the bare/core diagnostic timings. Both complete timings, CPU precision
and storage/readonly/guard checks remain; omitted timings are JSON null.

In a COMPARE=1 RANK=1 build, HIPDNN_UT_COMPARE_RANK=page|flash ranks the selected
side's complete callback through the existing native screen/standard/conditional
confirm engine. Page enumerates its own production candidates and default.
Flash enumerates its original production candidates, including supported WMMA
decode and D96 routes; its actual online selection is frozen before timing,
including each active ragged request. UT_RANK contains every candidate and
the measured winner. Ranking conflicts with public/preparation/config pins.

A qualified original Flash winner can be frozen with HIPDNN_UT_FLASH_NATIVE_CFG:
wmma=0|1;splits=N;bkv=N;hb=N;qw=N;mt=N;nd=N. For a per-request prefill selection,
separate each active request's descriptor with a pipe. Native pins must match
the original candidate space and conflict with HIPDNN_UT_FLASH_CFG. Final Page
winners use the existing HIPDNN_PAGED_ATTENTION_CFG. Config queries and search
remain outside complete-call event intervals.

`--coverage N --list-cases 1` lists the actual suite keys without allocating or
launching GPU work. Every tier retains the explicit RoPE/window categorical
matrix: full context (-1 and 0), window one, a window crossing physical pages,
and a window larger than the context. FP16 covers RoPE off/on; the MRoPE leaf
crosses both layouts and partial/full rotation. D256 positive windows are
covered numerically in both prefill and decode.
The native descriptor's reserved SOFTCAP field is a legacy ABI check only;
the HIP op and compiled runtime wrappers have no softcap parameter.

## Production runtime wrapper boundary

For the ordinary FP16 leaf, build with `RUNTIME=1` and set
`HIPDNN_UT_PAGED_RUNTIME=1` for a custom, unpinned case. This calls the actual
`wrap_paged_attention` compiler entry with a real HIP stream, sticky session
status, mapped metadata summary and grow-only scratch. It does not construct an
EP or execute a graph/model. Ordinary embedded FP16 RoPE remains native-only;
the compiled model keeps its separate upstream MRoPE and Cast calls.

The FP32 MRoPE leaves retain native HIP fusion APIs and native tests; their
high-level runtime wrapper and automatic compiler fusion are deferred. They
explicitly reject wrapper mode instead of relabeling native timing.

Runtime correctness checks CPU output, complete caches, readonly inputs,
aliased/distinct cache outputs and prior errors. The timed callback includes
fresh metadata, lookup/prepared selection, append, attention, status handling
and consumer stream completion. First allocation and preparation are untimed;
the owning shared timer, five groups and operand rotation are unchanged.
Use native coverage tiers for the full native contract. Runtime execution with
rank rows, config pins or the original-Flash comparison is rejected.

The runtime keeps scalar config families on the current device, thread and
stream, with at most 256 dispatch descriptors. The dispatch key reports the
host-known `qupper` (total packed tokens) and `kvlimit` (table capacity capped
at the largest legal int32 length). It cannot match legacy `maxq`/`maxkv` or
`kvclass` keys. Cold preparation first tries an explicit capacity alias, then a
compatible legacy exact key built from a completed current summary. Native LUT
keys and legacy runtime aliases keep their original formats and config meaning.

Every call gathers current metadata on the same stream. GPU validation selects
phase from the actual maximum per-request Q before any append or output write.
T=1 guarantees decode; T>B guarantees prefill. For 1<T<=B both legal attention
families are submitted, and only the GPU-selected phase writes. D256 positive
windows are supported in both prefill and decode.

A private coherent mapped snapshot has one completion event. The host reads it
only after a successful event query, copies it, and only then permits a new GPU
writer. An in-flight slot is not overwritten. It is independent of caller
metadata/workspace pointers and RuntimeState's mapped slot. Eviction waits for
that owned event before freeing its allocation. The completed snapshot schedules
performance-family tuning; current GPU metadata governs validation, append,
lengths, reducers and phase on every call. It never supplies stale status or
request data to computation.

On a miss the existing Page tuner measures actual current inputs, then caches
one scalar winner per phase, actual maximum Q and power-of-two longest-KV
class, with a bounded family cache for each descriptor. A newly completed
class triggers current-summary cold preparation. Queued calls can use a previous
safe family while its owned snapshot is pending; a newly observed completed
summary schedules preparation of the current class. Warm calls with an observed
cached class neither synchronize for host readback nor retune. Runtime miss
decode tunes adaptive split caps and head-group layouts; actual
split count comes from GPU lengths and stays within the selected cap. A source
containing `gpu-adaptive-cap` reports that policy; legacy exact-LUT positive
splits remain fixed. Legacy exact-LUT explicit splits retain their
original semantics. Prefill tiling remains legal over all lengths in the known
capacity and reserves slicing partials from that capacity.

`make test_runtime_reuse RUNTIME=1 HIP_SDK=<sdk>` drives a prefill and 300 growing
decode lengths twice, checking class tuning counts, FP64 CPU output, sticky
errors and appended cache bytes. The runtime-only `--runtime-snapshot-check 1`
check queues calls on two streams with ragged phase flips, length jumps, warm
errors, guards and more descriptors than the cache holds. These are untimed
correctness checks inside the owning GPU execution phase.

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
`--capacity-aliases <file>` (with `--runtime-aliases`) lists measured native
recipes whose alias is the capacity key (`qupper`/`kvlimit`) instead of the
exact one. The runtime queries that key first for every length of the table,
so list a recipe only after the same winner was ranked at the first, middle and
last lengths it must serve. Every point of one capacity family must hold that
winner, otherwise rank-build fails; unlisted points keep their exact keys.
Embedded FP16 RoPE and a native prefill recipe whose runtime phase is decode are
reported as ineligible aliases; tune the actual supported runtime class instead.

`RUNTIME=1` emits `UT_RUNTIME_KEY` and the actual selection origin. Validate a
deployment with a `RANK=0 MODE=lookup LUT_FB=<private.fb>` build and expect
`lookup:exact`, not only a matching config number. Without a usable table, the
entry retains production online preparation and caches the selected geometry.
Online mode deliberately bypasses the offline table. No default table is installed
by the refresh command.

The shipped `lut/gfx1151.json`/`.fb` holds measured native recipes for a fixed
set of model-derived Page classes (B1, page size 256, H24/G4/D256 with full
context and H16/G8/D256 with window 1024, three pool/table sizes), with
runtime aliases: exact keys for the measured prefill chunks (including the
first chunk of each KV-length class, where the runtime looks up), and one
capacity key per decode table after the first, middle, last and class-boundary
lengths selected the same winner. Other keys, D512/generic geometry and other
chips keep online selection. Build with `LUT_ARCH=gfx1151` to embed it here.

### Upstream generic compatibility

The ordinary entry retains main's generic fallback for head sizes 1 through
512 and valid head ratios outside the shared GQA fast geometry. These fallback
cases use upstream options: separate FP16 Q/K/V, no embedded rotary, full
history, and power-of-two pages of at least 16 tokens. They have one all-zero
configuration; `default`, `id=0`, and custom input remain available without
inventing an autotune choice. Coverage includes D1/D31/D32/D257/D512 and ragged
multi-batch Hq/Hkv=7/17. Optimized cases retain their existing LUT/tuning path.

## Runtime autotune mode

`HIPDNN_PAGED_ATTENTION_AUTOTUNE_MODE` controls the production Page runtime:

- Unset, empty, `lookup`, and `auto` have the same selection policy: use a
  compatible exact LUT entry; otherwise cold-tune the optimized attention
  geometry and cache the winner by descriptor class on the current device/thread.
- `online` bypasses LUT lookup and cold-tunes unseen descriptor classes. It still
  reuses cached winners; it does not retune every call.
- Other nonempty values return `HIP_PAGED_ATTENTION_INVALID_ARGUMENT`.

An embedded `unmeasured` empty table cannot supply an architecture-compatible
hit. On the optimized runtime route that causes cold tuning, rather than a
permanent default-config selection. The generic compatibility route retains its
upstream kernel and does not use this GQA tuner. Native leaf `MODE=autotune`
selects production preparation explicitly; it is a Makefile option, not an
additional accepted value of the runtime environment variable.

Set mode and diagnostic environment variables before the first call. Dense GQA
logging retains its process-cached semantics; changing its environment during
measurement is not a supported way to suppress diagnostics.

Report cold first-call latency separately from steady-state complete-call UT
latency. First allocation/preparation is excluded by the existing steady-state
UT timer. Record the actual key, source and selected config, and compare the
same runtime boundary and workload against the baseline. Historical online
figures do not qualify the final default mode after runtime changes.

Requests with Q <= 1 are classified as decode by the runtime regardless of the
native leaf name.

## Cooperative validation and streaming coverage

Every coverage tier includes B=256/257. Prefill additionally checks the
1024/1025 written-page boundary using page size one. The fused append path
uses a conservative host bound and retains separate validation/append when
the cooperative validator would otherwise require serial fallback.

When built against a source supporting shared streaming decode, the original
Flash comparison catalog also includes explicit `route=stream;` decode tuples.
The native pin retains that prefix and validates the full geometry. These
complete calls still include original append/RoPE and use BHSD cache capacity
strides. Page uses PSHD strides, so matching math and geometry alone does not
isolate page-table addressing. Prefill streaming pins are rejected.

For two complete entries in one native ranking use
`HIPDNN_UT_COMPARE_RANK=paired` and
`HIPDNN_UT_COMPARE_PAIRED_CONFIGS=<CSV>`. The exact header is `side,config`;
provide exactly two rows with side `page` or `dense` and full native config
strings. Dense streaming uses `route=stream;wmma=0;splits=...;bkv=0;hb=...;qw=0;mt=0;nd=0`.
The current linked streaming kernel is used independently of `FLASH_SOURCE`;
legacy dense arithmetic, append and rotary use the supplied original source.
This mode retains native correctness, rotation, group totals and priority
confirmation. Pins/public preparation conflict with ranking as usual.

A dense paired row `route=online;wmma=0;splits=0;bkv=0;hb=0;qw=0;mt=0;nd=0`
uses the additive production shared online selection. Set
`HIPDNN_GQA_AUTOTUNE_MODE=online`; preparation and cache fill happen during
untimed validation, and the actual selected route is logged by the adapter.
The original source supplies the comparison's legacy paths.

Fixed decode configurations accept legal positive split counts through 64,
including counts outside the autotune ladder. Scalar decode uses bkv=0,
mt=0 and hb=0 (or existing D256 grouped hb=1/2/3); streaming uses mt=1 and
bkv=256/(D/8) with a supported head-group divisor. Candidate enumeration and
old knob meanings remain unchanged. This permits an exact mapped GQA LUT
configuration without silently replacing its split count.

Shared-GQA experiments may put two to four complete entries in the paired
CSV. Dense prefill `route=shared;wmma=0;...` uses the current versioned
configured entry; `splits=1` selects key-range slicing and `splits=0` is
unsliced. Dense decode retains `route=stream;...`. The legacy dense route
still uses the exact `FLASH_SOURCE`. Partial storage is allocated before
timing. Each entry includes the same rotary and KV-append work; attention-only
rank measurements are a separate boundary. Unsupported legacy D256 windowed
prefill has no old fused baseline, and must be reported as N/A.
