<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# Memory allocation tracing

Set `HIPDNN_EP_MEMORY_TRACE=1` **before loading the EP** to emit `[MEMORY]`
records to stderr. This opt-in diagnostic complements the initialization
`[RESIDENCY]` snapshot with allocation lifetimes. It does not change allocation
budgets, add device synchronization, or query free memory. Logging can perturb
timing: use separate runs for performance measurements.

## Capture and analyze

Use one process per log and capture stderr from process startup through teardown:

```bash
HIPDNN_EP_MEMORY_TRACE=1 python your_workload.py > run.log 2>&1
python tools/memory/ledger.py run.log --out memory-report
python -m unittest discover -s tools/memory -p 'test_*.py'
```

The report contains `summary.json` and a category-by-time `timeline.csv`.
The summary includes peaks, remaining buffers, failed allocations with the last
QMoE operation on that runtime state, phase snapshots, and accounting issues.
An incomplete log can leave outstanding buffers; this alone does not prove a leak.
Investigate unmatched or duplicate records before interpreting totals.

On Linux, sample whole-device VRAM in a separate process so native inference
holding Python's GIL cannot stall sampling:

```bash
HIPDNN_EP_MEMORY_TRACE=1 python tools/memory/sample_vram.py --out vram.csv -- \
  python your_workload.py > run.log 2>&1
# Optional plotting dependency: matplotlib
python tools/memory/plot.py run.log --out memory.png --vram vram.csv --card card0
```

The sampler and workload must share the same host monotonic clock. The sysfs
counter includes other processes and driver/library allocations. It is sampled,
so very short peaks may be missed. Do not sum it with the tracked reservation
stack. A gap between the two is unattributed memory, not evidence of a leak or
fragmentation by itself. When using Docker, run the sampler on the host and pass
`docker exec ...` as its child command; set the trace variable inside the container.

## Accounting contract

Each record has `time_ns` (steady-clock nanoseconds), `action`, `owner`, `ptr`,
`category`, `backing`, `bytes`, `index`, `device`, and `tokens`.
The consumer sorts timestamps because concurrent threads may print out of order.
Owners and pointers are process-local identities; do not combine logs from
different processes. No tensor contents are recorded.

| Action | Meaning |
| --- | --- |
| `reserve` / `release` | Capacity acquired from / returned to the HIP driver |
| `alloc` / `free` | A buffer checked out / returned for reuse |
| `oom` | An allocation API failure; failed bytes are never added to totals |
| `op` | QMoE graph operation ordinal and token count; not a transformer layer ID |
| `mark` | Caller-provided phase boundary, with optional token count |

`oom` names the failed allocation, including failures other than exhaustion;
consult the surrounding HIP error text to identify the actual error.
An allocator destructor's `release` also closes any outstanding checkout.
Arena suballocations only contribute to **live** device bytes; the arena backing
allocation contributes to **reserved** bytes. Never add live and reserved totals.
The ORT allocator records requested live sizes and rounded reserved capacities,
including cached buffers. Pinned host memory has a separate stack and is excluded
from VRAM totals, even when device-mapped. Live means a retained buffer, not the
bytes a kernel currently accesses.

Runtime categories include constants, transient arenas, graph pools (domain in
`index`), operator scratch/workspaces, expert cache pools, and expert staging.
`owner` joins allocations to `[RESIDENCY] state=...` records when that diagnostic
is also enabled. ORT buffers have allocator ownership and device ID, but no tensor
name: they can include KV/state tensors, inputs and outputs. The trace cannot
label every ORT allocation as KV. Runtime events use `device=-1` (unspecified);
use a single visible GPU when comparing to a device counter.

Coverage is intentionally limited to the instrumented runtime-state allocation
helpers, QMoE expert cache, and HIP EP ORT allocator. It excludes library/driver
internals, other EP allocators, legacy tensor-buffer pools, loop buffers, raw
generated allocations and separate MatMulNBits caches. The whole-device overlay
helps expose these gaps. This instrumentation does not change generated-model ABI.

## Controlled OGA experiments

`run_experiment.py` accepts cases with `name`, `prompt`, `max_length`, and
`max_tokens`; it also accepts CI's `{case, config: {...}}` format.
Pass already rendered prompts, or use `--chat-template` with a model tokenizer
template. `--image` enables the multimodal processor. Retain the original model,
provider configuration, image and prompts for comparisons.

```bash
export HIPDNN_EP_MEMORY_TRACE=1
python tools/memory/run_experiment.py --model /models/model --cases cases.json \
  --image dog.jpg --chat-template --order 19 --repeat 3 --cycles 2 > repeat.log 2>&1
python tools/memory/run_experiment.py --model /models/model --cases cases.json \
  --image dog.jpg --chat-template --order 19 --max-tokens 512 > decode.log 2>&1
python tools/memory/run_experiment.py --model /models/model --cases cases.json \
  --image dog.jpg --chat-template --order 19,128,2048,16384 > growth.log 2>&1
```

Phase markers cover model loading, preprocessing, first token, request completion,
generator destruction, model destruction and completion. The runner exits on
the first native failure without attempting unsafe model teardown; analyze that
partial log and start a fresh process for the next experiment.

Compare request boundaries after warmup: a plateau in reserved bytes with lower
live bytes indicates reuse. Growth tied to a larger prompt or output limit can
be a retained high-water mark. Repeated equal requests growing indefinitely, or
reservations surviving their intended owner, warrant investigation. Model unload
and process exit help distinguish session and environment lifetimes.

## Qwen4 reference measurement

Measured on Conductor, one visible Radeon RX 9070 XT (`gfx1201`, 16 GB),
using the HIP EP build on #1878 (`5932a8bc7`) plus #1834 and this instrumentation.
OGA v0.19 plus its Qwen4 support patch used
`amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32`
(revision `ddd740721c058a6cb261f39b37251c7f224fc874`), the CI image and prompts,
graph capture disabled, and no CPU EP fallback. Counters were sampled every 20 ms;
these are diagnostic memory measurements, not throughput measurements.

| Experiment | Result | Peak tracked reservation | Peak whole-device VRAM |
| --- | --- | ---: | ---: |
| 3 equal requests, model unload/reload, then 3 equal requests | 128 output tokens each; completed | 14.243 GiB | 15.278 GiB |
| Equal prompt, 512-token output cap | EOS after 459 tokens; completed | 14.222 GiB | 15.279 GiB |
| Increasing prompt cases 19, 128, 2048, 16384 | First three completed; long request failed creating KV buffers | 15.026 GiB | 15.907 GiB |
| Cold start with case 16384 | Failed allocating QMoE scratch at 18,367 prefill tokens | 13.945 GiB | 14.983 GiB |

All four traces had zero duplicate/unmatched accounting events. Repeated equal
requests plateaued within each model lifetime; tracked live and reserved bytes,
including pinned host allocations, returned to zero at each completed model
unload. This short run showed no cumulative leak in the instrumented paths.
The failure logs intentionally end before model teardown; their outstanding
allocations are not leak evidence.

In the increasing-prompt run, retained graph-pool reservations grew from
3,887.7 to 3,914.9 to 4,342.9 MiB, while QMoE scratch capacity grew from
114.9 to 172.3 to 258.5 MiB. The first scratch buffer fit inside the transient
arena, so it appears in live bytes without a separate driver reservation.
Constants stayed at 3,200.8 MiB and expert-cache reservations at 6,815.8 MiB.
On the long request, the ORT allocator failed a 33,816,576-byte allocation while
building KV buffers for `max_length=33024`.

On a fresh long request, the expert-cache budget was smaller (4,455.2 MiB),
but the first QMoE operation still failed its 1,193,183,808-byte scratch request
(1.111 GiB). At failure, tracked reservations included 5,406.9 MiB of graph
pools, 3,200.8 MiB of constants, 796.5 MiB of ORT buffers, and 384 MiB of
transient arenas. The last QMoE operation was graph ordinal 0 with 18,367 tokens.
This distinguishes the cold prefill scratch failure from the warmed session's
KV allocation failure, and identifies retained pools and the expert budget as
capacity consumers to investigate next. The trace does not attribute the gap
between tracked reservations and whole-device VRAM to specific libraries.
