# HIP-EP community validation: RDNA 4 acceleration on a 2012 Ivy Bridge host

## Scope

Community measurements, December 2026, on a single legacy Windows workstation. These are not official AMD benchmarks or certification. The tested combined community source is [50df13ee0](https://github.com/darkvalley/hip-ep/commit/50df13ee0336c151d6dfbaae7dea050fb982aff0). Individual upstream patches have not been independently validated.

## Legacy host platform

| Component | Configuration |
| --- | --- |
| CPU | Intel Core i7-3770K, Ivy Bridge (2012), 4 cores / 8 threads, 3.50 GHz base |
| Motherboard | MSI Z77A-GD65 GAMING |
| System memory | 32 GB DDR3-1333 |
| GPU | AMD Radeon AI PRO R9700, 32 GB VRAM, RDNA 4 / gfx1201 |
| OS | Windows 10 Pro x64, build 19045 |
| AMD driver | 32.0.32029.2010 |
| SDK | ROCm 10.0.0rc4 |
| Compiler | MSVC 2022 |
| Python / ONNX Runtime | 3.13.12 / 1.32.0 |

The host platform is approximately 14 years old. No OCuLink connection was used. This configuration demonstrates the potential of GPU-resident inference without replacing an older CPU and DDR3 platform.

## Regression validation

The RC1 native build passed 349/349 CTest entries in 628.01 seconds. The RC3 wheel, repackaged with unchanged native binaries, passed 12/12 FP32 and FP16 numerical checks across three independent Python processes. CPU fallback was disabled and SDK directories were removed from PATH for the wheel checks. The origins of libhipblaslt.dll, origami.dll and custom_kernels_gfx1201.dll were verified as the installed wheel directory. Maximum absolute errors were 0.000205993652 (FP32) and 0.125 (FP16); all checks met their configured tolerances. An independent machine without an installed SDK has not been tested.

## FP16 matrix multiplication and I/O binding (RC1)

Square matrix multiplication; effective throughput calculated as 2N^3 / elapsed seconds. A is ordinary inference, B is CPU-bound input with GPU-bound output, and C uses GPU-resident input and output. Bound inputs are synchronized before timing and outputs synchronized during timed runs. Setup and transfers outside the timed interval are not included in bound measurements.

| N | A (ms) | B (ms) | C (ms) | B (TFLOPS) | C (TFLOPS) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 36.456 | 5.119 | 5.958 | 0.419 | 0.360 |
| 2048 | 81.124 | 4.649 | 4.691 | 3.695 | 3.662 |
| 4096 | 237.302 | 6.952 | 6.652 | 19.768 | 20.662 |
| 8192 | 772.433 | 15.150 | 16.092 | 72.573 | 68.325 |

Bound outputs matched the ordinary GPU output exactly in these checks. At N=8192, B was 50.99 times faster than A in the measured interval. This is not a like-for-like end-to-end speedup including all transfers, nor a measurement of peak hardware throughput. The contribution of PCIe, host overhead and allocation has not been isolated.

## FP32 scaling (RC1)

| N | GPU ordinary inference (ms) | CPU (ms) |
| ---: | ---: | ---: |
| 512 | 25.095 | 1.611 |
| 1024 | 49.255 | 12.649 |
| 2048 | 119.901 | 110.632 |
| 4096 | 333.195 | 937.433 |

Small matrices favor CPU execution in this configuration; at N=4096 GPU inference was approximately 2.81 times faster.

## Five-minute stability test (RC1)

FP16 8192-square matrix multiplication: 11,301 iterations, 114 successful numerical checks, mean timed inference 21.481 ms, P95 32.004 ms, effective throughput 51.185 TFLOPS. This is a short-duration workload-specific stability test, not a long-term reliability qualification.

## DWpose model inference (RC1)

Model: dw-ll_ucoco_384.onnx, FP32 input [batch, 3, 384, 288], synthetic inputs. Batch-one output shapes: [1, 133, 576] and [1, 133, 768].

| Mode | Mean (ms) | P95 (ms) |
| --- | ---: | ---: |
| CPU | 122.945 | 151.927 |
| GPU ordinary inference | 58.885 | 82.205 |
| GPU-resident I/O | 43.705 | 60.262 |

GPU-resident inference was 2.81 times faster than CPU inference. Both outputs passed CPU/GPU allclose checks, with 100% keypoint argmax agreement for the tested inputs. Bound GPU outputs matched ordinary GPU outputs exactly.

| Batch | Mean (ms) | P95 (ms) | Images/s |
| ---: | ---: | ---: | ---: |
| 1 | 54.165 | 71.492 | 18.462 |
| 2 | 63.839 | 78.796 | 31.329 |
| 4 | 79.800 | 95.242 | 50.125 |
| 8 | 107.349 | 129.914 | 74.523 |
| 16 | 134.690 | 155.521 | 118.791 |

All batch checks reported successful validation. Session initialization was approximately 12–14 seconds; a separate first-inference run took 9.71 seconds. These timings exclude image preprocessing, detection, postprocessing and application integration. Real-image pose accuracy was not evaluated.

## Limitations and follow-up

- One host and GPU configuration; no independent reproduction or comparison against a modern host.
- Performance measurements are from RC1, not a new RC3 benchmark run.
- Benchmark scripts, raw inputs and complete timing protocols are not included in this report; results should be treated as observational community evidence.
- Individual upstream changes require isolated testing. Invalid GatherND index safety is not established.
- No claim of official Windows, ROCm or GPU support is made.

AI assistance: ChatGPT.
