<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Linux QMoE disk misses

These optional AMDGPU provider settings control file reads and uploads
through the GPU slot cache's existing four upload chunks (normally 8 MiB
each). Defaults keep `fread` and first-seen slot assignment. Resident tables
and published pinned host tables bypass the reader. To isolate disk misses,
set `qmoe_expert_gpu_budget_mb` to fit a layer but not the whole model, and
`qmoe_expert_ddr_budget_mb=0` to disable pinned expert tables.

Example for a Linux system with sufficient free RAM for 18,954 MiB of
reclaimable file pages. Omit the page target on smaller machines.

```text
qmoe_expert_read_threads=8
qmoe_expert_read_random=1
qmoe_expert_read_direct=1
qmoe_expert_decode_stripe_kb=512
qmoe_expert_batch_decode=1
qmoe_expert_coalesce_prefill=1
qmoe_expert_page_cache_mb=18954
```

`read_threads` (4, 8 or 16) includes the caller. Each segment piece queues
all coalesced runs together. Eight readers split a full contiguous chunk
into eight 1 MiB `pread` jobs; a single job runs inline. Reads write directly
into the fenced chunk and drain before DMA or rollback. No sidecar, additional
staging, or GPU synchronization is needed.

`read_random` requests `POSIX_FADV_RANDOM` on private descriptors. With
helpers, `read_direct` tries `O_DIRECT` for runs of at least 64 KiB with
4 KiB-aligned offset, address and size. Unsupported filesystems or mappings
fall back to buffered reads; short direct reads and I/O errors fail the call.
With eight active readers and both options set, `decode_stripe_kb` (128, 256
or 512) splits single-token pieces of one or two experts more finely, without
padding the final read.

For prompts split across several model passes, set the optional
`qmoe_expert_page_cache_mb` to a positive MiB target. With direct reads
enabled, this selects a whole number of offloaded layers in model order
after the planned pinned tables. Only their file misses use buffered
`pread` in both prefill and decode. Linux can then serve later reads
from reclaimable file pages. Other layers still use direct I/O where
eligible, so a model larger than RAM need not displace every reused page.
The target limits the selected table footprint, not actual RAM use.
It reserves no memory and guarantees no hits. Leave it unset to disable.
`[QMoE pages]` in debug mode reports the selected range and requested
bytes redirected from direct I/O, not actual cache hits. Verify physical
reads and end-to-end latency separately, including the first pass.

With helpers, `qmoe_expert_batch_decode=1` groups all segments of a few
single-token misses in one ring chunk. Each segment starts on a 4 KiB
boundary, but the read and upload cover only the requested bytes. A group
shares one reader dispatch and one upload completion event. No new buffer,
on-disk format or change to slot selection is required. If one padded row
does not fit or segments use different files, the reader uses the original
per-segment schedule. Prefill and pinned-table paths do not use batching.
`[QMoE batch] pieces=…` counts successfully read grouped chunks in debug mode.

`qmoe_expert_coalesce_prefill=1` pairs missing experts in file order with
ascending free slots, then ascending victim slots. LCNU has already chosen
the victims. Hits keep their slots, and the original expert IDs still
determine reduction order. Each consecutive destination run within a segment
and chunk needs only one `hipMemcpyAsync`. This changes neither the bytes
requested nor the ring allocation. This option also works without the
Linux reader. It skips single-token calls, paths without saved expert IDs
and layers planned for pinned tables.

With the Linux reader, `qmoe_expert_io_debug=1` logs `[QMoE IO] threads=…`
at setup. At cache teardown, check
`pieces`, `jobs`, `helper_jobs`, `random_files`, `direct_bytes`,
`buffered_bytes`, `direct_fallbacks` (open or read), and `errors`.
`[QMoE uploads]` counts successful ring weight copy submissions and bytes
for multi-token (`prefill`) and single-token (`decode`) calls separately.
These are HIP API calls, not hardware packets or completion timings.
`[QMoE stripe] bytes=524288 batches=… extra_jobs=…` counts pieces read
successfully with extra decode jobs. Bytes describe API reads, not physical
disk traffic. The Linux CTest `QMoEExpertIOUnitTest` uses mock HIP and
temporary files; it does not need a GPU.
