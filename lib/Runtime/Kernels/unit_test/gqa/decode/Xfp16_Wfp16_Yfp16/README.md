# GQA flash decode test -- fp16 KV cache

Standalone `hipcc`-only test for `hip_gqa_flash_decode()` (fp16 KV cache).
No CMake, no EP build. Entirely self-contained: inputs and the CPU fp32
reference are generated in-process, no Python input generator or data files. Timing and input utilities
come from `unit_test/common/`.

```
make test        OFFLOAD=--offload-arch=%GFX% HIP_SDK=%HIP_SDK% [COVERAGE=1|2|3]
make test_custom OFFLOAD=... HIP_SDK=... B=1 H=32 G=8 D=128 MAX_SEQ=4096 TOTAL=2048
make clean
```

| Target | Meaning |
|---|---|
| `test` | Coverage-tiered sweep -- see "Shape coverage" below. |
| `test_custom` | One shape from `B=`, `H=`, `G=`, `D=`, `MAX_SEQ=`, `TOTAL=` (in-process rng). |
| `clean` | Removes `out/`. |

## Shape coverage (3 tiers)

`test_gqa_decode.cpp`'s `main()` has 31 named categorical situations (real
models -- gpt-oss-20b full/sliding/smooth, llama-3.1-8b, llama-3.2-1b,
qwen2.5-14b, phi-3-mini full/sliding (d=96), Laguna-S full/sliding with
finite and infinite padding biases, Mistral-Small-4 absorbed latent
attention (HpG 32, d=320) with separate and with shared K/V buffers -- plus a
geometry sweep over MHA
(HpG==1) and GQA (HpG in {2,4,5,6,8,9,16,32}) x head_dim in
{64,96,128,256,320}), which
run in full at **every**
`COVERAGE` tier. Crossed with that is `kLens`, a typical context-length list
widened to also cover a short/interactive decode length: tier3 (default) =
`{128, 512, 2048, 8192}`, tier2 = `{128, 2048, 8192}`, tier1 = `{2048}`
alone. `COVERAGE=1|2|3` (`make test COVERAGE=N` or env `HIPDNN_UT_COVERAGE`)
only picks which of those lengths run; it never drops a categorical
situation. Fixed HpG3 and COPY representatives are also included at every
tier: 31 cases per selected length plus six fixed representatives gives
37 cases at tier1, 99 at tier2 and 130 at tier3. Startup reports the total
case count. No human
edits a shape list -- there is no `shapes.csv` or `gen_data.py` in this
leaf. Decode's reference cost scales ~linearly with context length (one
query against `eff` keys), so no threading was needed here.

`MODE=lookup` (default): resolves from `hip/autotune/gqa/lut/<arch>.fb` if it
exists for the arch in `OFFLOAD`, else falls back to `autotune` with a
warning. `MODE=lookup` needs `flatc` + its
`include/` (a build tool, not part of this repo):
`FLATC=<path to flatc(.exe)> FLATBUFFERS_INC=<its include dir>` -- see
`unit_test/README.md`.

`gqa_kernel.hip` never calls the autotune resolver itself (only production
`real/gqa.cpp` does); `MODE=autotune` (the fallback, and the only path when
no `.fb` exists) runs the kernel's own internal runtime autotune + cache,
independent of `MODE`. `MODE=lookup` instead has *this test* call
`hip_gqa_autotune_resolve_decode()` (the same resolver `real/gqa.cpp` calls in
production) and dispatch the resolved config through
`hip_gqa_flash_decode_configured()`. Both modes append to `out/results.csv`.

CI passes `OFFLOAD`/`HIP_SDK` explicitly; there is no personal default.

The optional GPU admission handshake starts after CPU reference preparation.
After the final device work, rotation/input cleanup and synchronization finish
before admission release and CPU comparison/CSV; a lookup phase reacquires it.

`--only-shape <CSV / UT_TIMING shape>` selects exactly one built-in case at
the requested coverage tier; an absent or ambiguous match returns nonzero.

Online configuration logging is disabled by default, including preparation;
its CSV config is `unlogged`. Set `HIPDNN_UT_GQA_DIAGNOSTIC=1` only in a
separate diagnostic run to capture configuration selection. Lookup and rank
still record their explicit configurations; use rank output for LUT refresh.

Regression property support uses the existing shared timer and public APIs.
`test_custom` also accepts `COPY=0`, `SPLITS=0`. The matching executable flags are `--copy`, `--splits`.
`COPY=1` validates original history and new KV, present KV including unused capacity, output and guard regions. It includes history copy/append plus attention; `--fused` remains the older attention-only API. Auto and explicit splits and HpG4/5/6/8 representatives run at every coverage tier.

COPY requires `B=1`, `D=128`, HpG in `{4,5,6,8}`, no sliding window,
`2 <= TOTAL <= MAX_SEQ`, and `SPLITS=0` (automatic) or `1..64`.
Invalid custom COPY inputs fail before device access. COPY cases are not
part of the attention-only rank/LUT catalog.
