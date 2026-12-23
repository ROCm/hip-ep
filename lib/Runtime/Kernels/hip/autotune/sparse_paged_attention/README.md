# SparsePagedAttention lookup and tuning

The existing native FP16 SparsePagedAttention entry keeps its ABI and workspace
bound. Configuration records the unchanged D128/D256 wave count and selects a split count no larger
than the legacy workspace capacity. Attention/reduction math and the nonpaged
DynamicSparseAttention route are shared with the existing production source.

## Selection

The CPU key contains batch, packed tokens, query/KV heads, head dimension,
physical page size, selected-index row capacity, zero-scale class and logical
block-table capacity. The table matches those keys exactly, then uses log2
distance over tokens, selected capacity and logical table capacity within the
same categorical geometry. A neighbor must satisfy the current workspace bound.
Zero/nonzero token and selection classes do not cross-match.

The index tensor width is also its row stride. Current device selected_counts
and selected_indices determine every row's actual work, including clamping,
causal filtering, duplicates and empty selections. They are never cached or
synchronously read by configuration lookup. Fixed capacity does not imply fixed
actual selection, nor universal performance optimality for every distribution.

HIPDNN_SPARSE_PAGED_ATTENTION_AUTOTUNE_MODE defaults to lookup:
- lookup: memo, compatible architecture table, then cold online tuning on a miss.
- online: bypass the table; reuse an in-process tuning result thereafter.
- heuristic: retain the original wave/split heuristic without a search.

Only configurations are memoized. A capture miss uses the original heuristic,
does not tune/synchronize, and does not permanently cache a capture fallback.
Cold tuning runs after one KV append, and samples only attention/reduction;
normal complete-call UT timings still include the entry's append/cache copies.
Invalid successful-status timestamps discard the incomplete ranking and retain
the original legal config, reported as heuristic:invalid-timing. Real HIP errors
still propagate; a timer anomaly never certifies a tuned winner.
HIPDNN_SPARSE_PAGED_ATTENTION_LUT_LOG=1 logs loading and lookup decisions.

## Owning tools

The dynamic_sparse_attention/paged/Xfp16_Wfp16_Yfp16 native leaf supplies custom
inputs, three coverage tiers and the shared ut-adaptive-v3/ut-rank-v3 engine.
RANK=1 uses a private empty registry and forces autotune mode. Use this folder's
scripts/update_lut.py rank-catalog, rank-candidates, rank-seed, rank-measure,
rank-report, rank-build and compile commands. They reuse unit_test/common tools;
there is no second benchmark timer or sweep kernel.

A JSON point preserves the full native input recipe and its CPU-key alias.
Import follows the native insert_nondefault decision, retains existing config
indices and rejects conflicting winners for the same capacity key. Measure one
canonical recipe per alias, then validate the selected config against different
actual counts/index distributions; do not silently overwrite a family's winner.
An empty seed is private development input, not a production placeholder table.
Actual-device JSON/FB data must be measured and verified before installation.

Only the original D128 ND2 and D256 ND4 device instances are retained. Extra
wave-count candidates were explored privately and are not part of this change.
A sole legal configuration returns heuristic:single-candidate without an event
search or stream synchronization. This includes the existing prefill grid regime.
