# Focused interface and native UT validation

2026-11-16, xco18 / Radeon 8060S / gfx1151, SDK 7p16 flat layout,
runtime/driver 70260201. Built with the owning leaf flags and production sources.
The unchanged MatMulNBits device object was source/ABI/hash checked and reused.
The host wrapper/CPU reference compile as C++; the small stream gate compiles
as HIP, avoiding a Windows HIP/MSVC std::min mangling collision.

- M=1 H=128 I=128 E=4 k=2 gs=32: complete wrap_qmoe decode PASS, relL2=0.
- M=9 same geometry, both biases + packed ZP + external router weights:
  complete grouped-prefill PASS, relL2=0.000283031.
- Both cases use exact agent-aie adapter output, one positive CSV result,
  adaptive-v3 screen timing and CPU-correct UT_TIMING_BINDING.
- Existing agent-aie CSV reader/config parser consumes both actual rows.
- Shared policy/parser checks and eight existing JSON LUT roundtrips PASS.
- MatMulNBits u4 fp16/fp32 route/ZP interface checks PASS (15 bounded cases,
  including expected input rejections and representative timer presets).

The user requested urgent smoke validation. No full 288-case QMoE coverage,
all-device, LUT refresh sweep, model or Op Profiling system run was performed.
The three coverage tiers and shared timing presets are retained. These are
functional interface checks, not a kernel performance qualification.

## Gemma GeGLU single-token decode, 2026-12-10

The complete `wrap_qmoe` call used H2816, I704, 128 experts, top-8,
FP16 activations, INT4 weights, block size 32 and no bias or zero points.
Each of six pairs ran both paths in fresh processes with identical seeded
tensors. The path order alternated between pairs. Each process warmed up,
rotated 32 router-logit sets over resident weights and timed the complete
layer with HIP events using the standard adaptive UT policy. Host submission
time was measured separately over 96 asynchronous calls.

| GPU (Windows driver) | General GPU (us) | Fused GPU (us) | Mean paired latency reduction (95% CI) | General / fused host submission (us) |
| --- | ---: | ---: | ---: | ---: |
| Radeon 890M, gfx1150 (32.0.21030.2001) | 1117.7 | 329.3 | 70.54% [70.34%, 70.74%] | 9.25 / 7.21 |
| Radeon 8060S, gfx1151 (32.0.31036.15) | 263.6 | 129.8 | 50.75% [49.85%, 51.65%] | 7.60 / 5.17 |

The intervals use Student's t with five degrees of freedom over the six
per-pair percentage reductions. The table reports measurements for the
two devices listed above.

On both architectures, the CPU reference checked two routing sets per
case, including nondefault alpha, beta and clipping. The largest absolute
error across 19 invocations on each machine was 0.000733, and the lowest
cosine similarity was 0.99999965. Nine tokens, bias, zero points and a
different shape each exercised the general path. The fused test seeded a
recoverable HIP launch error immediately before FC1. The 32 GB Radeon
890M host ran only the standalone kernel UT.

The latency runs above used default attributes. The later ONNX Runtime
compatibility fix made GeGLU independent of SwiGLU's alpha, beta and limit.
The nondefault-attribute runs reported above used the earlier CPU oracle;
the current tests compare those cases against plain GELU-tanh times up.

## Generalized single-token GeGLU decode, 2026-12-15

Windows Release on Radeon 8060S (gfx1151), Windows driver 32.0.31036.15 and
HIP runtime 70260201. The complete wrapper used FP16, block-32 INT4 weights
and no bias or zero points. Six pairs per shape used identical seeded
tensors, warmup, and rotation through 32 router-logit sets over resident
weights. Fresh processes alternated `--geglu-path general` and
`--geglu-path auto` order. The test verified the actual path and compared two
routing sets per run against an independent GELU-tanh reference. GPU time
comes from the adaptive test timer and host time covers 96 asynchronous
submissions.

| H / I / E / k | Pairs | Baseline GPU µs | Fused GPU µs | GPU reduction [95% CI] | Host µs baseline / fused | Scratch delta bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2816 / 704 / 128 / 8 | 6 | 244.51 | 123.61 | +49.43% [+48.52%, +50.34%] | 5.08 / 4.23 | 56,320 |
| 2816 / 704 / 64 / 8 | 6 | 250.81 | 126.14 | +49.68% [+48.06%, +51.30%] | 5.27 / 4.76 | 56,320 |
| 2816 / 704 / 128 / 4 | 6 | 144.66 | 78.17 | +45.96% [+44.90%, +47.01%] | 5.85 / 4.02 | 28,160 |
| 2816 / 704 / 128 / 16 | 6 | 465.98 | 251.22 | +46.08% [+45.12%, +47.03%] | 5.67 / 4.51 | 112,640 |
| 2048 / 512 / 64 / 4 | 6 | 111.05 | 64.90 | +41.54% [+40.04%, +43.04%] | 5.17 / 3.99 | 20,480 |
| 3072 / 1024 / 128 / 8 | 6 | 307.67 | 201.51 | +34.49% [+33.24%, +35.74%] | 5.21 / 4.25 | 65,536 |
| 4096 / 1024 / 128 / 8 | 6 | 571.61 | 346.88 | +39.29% [+37.27%, +41.30%] | 5.44 / 5.22 | 81,920 |
| 4096 / 2048 / 64 / 8 | 6 | 1054.61 | 699.56 | +33.66% [+32.63%, +34.68%] | 5.28 / 4.00 | 98,304 |
| 1024 / 256 / 32 / 2 | 6 | 34.69 | 14.40 | +58.18% [+51.83%, +64.52%] | 4.61 / 3.50 | 5,120 |
| 256 / 128 / 512 / 10 | 6 | 63.70 | 27.10 | +56.85% [+45.30%, +68.39%] | 5.37 / 3.41 | 7,680 |
| 1024 / 512 / 64 / 32 | 6 | 317.69 | 96.99 | +69.45% [+68.33%, +70.58%] | 5.43 / 3.77 | 98,304 |
| 1056 / 544 / 64 / 1 | 6 | 38.86 | 15.90 | +58.68% [+49.03%, +68.34%] | 5.25 / 3.86 | 3,200 |

Positive percentages indicate lower GPU latency. The intervals are paired
Student's t intervals over the six percentage reductions. The adaptive
timer reported medians for all runs and met its 3% within-run spread
criterion in 79 of 144 runs. Every shape still had a paired interval
entirely above zero. Maximum absolute error was 0.000977 and minimum cosine
similarity was 0.99999960. Scratch delta measures the bytes requested by the
wrapper, including float storage for the two fused intermediate buffers.

The same Gemma shape was also timed against the fused implementation at
`36f40337e` in six additional alternating pairs. Scratch demand for that
shape stays at 147,072 bytes.

| H / I / E / k | Pairs | Baseline GPU µs | Fused GPU µs | GPU reduction [95% CI] | Host µs baseline / fused | Scratch delta bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2816 / 704 / 128 / 8 | 6 | 122.04 | 121.65 | +0.32% [-0.48%, +1.12%] | 3.76 / 4.38 | 0 |

The original Gemma GPU latency difference was within run-to-run variation.
Mean host submission was +0.62 µs per call relative to the old
head (paired 95% CI [-0.16, +1.40] µs).

The generalized predicate is enabled with the existing launch configuration.
The gfx1150 candidate built successfully. Remote execution of the standalone
benchmark was unavailable and the earlier gfx1150 Gemma result above is from
the exact-shape implementation.
