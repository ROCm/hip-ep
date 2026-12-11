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
per-pair percentage reductions. These single-layer measurements support
enabling the existing BS32/TN4 configuration on gfx1150.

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
