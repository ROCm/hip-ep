#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Reference inputs for the Loom device test from committed GGML decodes.

data/golden-decode/<encoding>.npz holds packed blocks for one N x K weight
(blocks, uint8), the weights GGML decodes from them (weights, float32) and,
where a block has a separate additive term, each weight's term magnitude
(magnitude, float32). make_golden_decode.py writes them from gguf-py or from
GGML's own CPU decoder at the GGML commit lib/Loom/Formats/Recipes/data/
NOTICE.txt names, so this test needs neither at run time. A decoder that
reads a block wrongly fails Loom.DeviceNumericsGolden on every GPU run.
Needs numpy.
"""

from pathlib import Path

from reference_case import write_case

DATA = Path(__file__).resolve().parent / "data" / "golden-decode"


class GoldenReference:
    def __init__(self, directory=DATA):
        import numpy as np

        self.np = np
        self.directory = Path(directory)

    def _load(self, encoding):
        return self.np.load(self.directory / f"{encoding}.npz")

    def serves(self, encoding):
        return (self.directory / f"{encoding}.npz").is_file()

    def shape(self, encoding):
        """The (N, K) of the committed weight."""
        return tuple(self._load(encoding)["weights"].shape)

    def layout(self, encoding):
        """(block elements, block bytes) of the committed blocks."""
        data = self._load(encoding)
        blocks, weights = data["blocks"], data["weights"]
        return weights.size // blocks.shape[0], blocks.shape[1]

    def write(self, encoding, n, k, rows, directory, seed):
        np = self.np
        data = self._load(encoding)
        assert (n, k) == data["weights"].shape, (encoding, n, k)
        weights = data["weights"].astype(np.float64)
        if "magnitude" in data:
            magnitude = data["magnitude"].astype(np.float64)
        else:
            magnitude = np.abs(weights)
        rng = np.random.default_rng(seed)
        write_case(np, data["blocks"], weights, magnitude, rows, directory, rng)
