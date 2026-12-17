<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->

# PyTorch frontend tests

All hip-ep PyTorch frontend tests and fixtures live in this directory.
They are registered with CTest only when the top-level
`HIPDNN_EP_BUILD_PYTORCH_TESTS` option is enabled.

Configure with the usual hip-ep dependencies:

```sh
cmake -S . -B build -DHIPDNN_EP_BUILD_PYTORCH=ON -DHIPDNN_EP_BUILD_PYTORCH_TESTS=ON
cmake --build build --config Release --target test-pytorch-target-dialects
ctest --test-dir build -C Release -L '^pytorch$' --output-on-failure
```

The frontend builds the pinned upstream Torch dialect against hip-ep's
selected LLVM/MLIR targets. CMake extracts the native dialect sources from
the pinned archive. For offline builds, supply that archive with
`-DHIPDNN_EP_TORCH_MLIR_ARCHIVE=/path/to/torch-mlir.tar.gz`.
The revision and checksum live in
[cmake/deps.txt](../../cmake/deps.txt).

The tests parse and verify Torch dialect Conv2d and single-token decode IR
captured with PyTorch 2.15 and torch-mlir 20261101. The decode fixture preserves
Linear and scaled dot-product attention. The suite also checks the diagnostic
for an invalid Torch graph and parses a tensor-mode HIP Conv2d fixture.
The sort fixtures check that `aten.topk`, `aten.sort`, `aten.argsort`,
`aten.sort.stable` and `aten.argsort.stable` lower to one `hip.top_k` with the
Torch op's k, axis, largest and sorted, `stable=True` included.
It can run with the mock runtime and independently of `BUILD_HIP_UNIT_TESTS`.

The test driver takes a fixture and an optional mode. Without a mode it checks
that the fixture parses; with only a diagnostic it checks that parsing fails with
that diagnostic. `--lower <op>` checks that the lowered module contains an op,
`--expect-ir <text>` checks that the printed module contains the text,
`--reject-ir <text>` checks that lowering succeeds and the printed module does
not contain the text, and `--reject-lowering <diagnostic>` checks that lowering
fails with the diagnostic. A failed check prints the diagnostics and, when
lowering succeeded, the printed module.
