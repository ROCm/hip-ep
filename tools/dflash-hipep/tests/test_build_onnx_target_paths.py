#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Regression tests for the derived-target builder's output path checks."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HIPEP_STUDY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HIPEP_STUDY_ROOT))

from build_onnx_target import _assert_safe_paths, build  # noqa: E402

SOURCE_FILES = (
    "text.onnx",
    "text.onnx.data",
    "embedding.onnx",
    "embedding.onnx.data",
    "vision.onnx",
    "vision.onnx.data",
)


class OutputPathTests(unittest.TestCase):
    def setUp(self) -> None:
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        self.source = self.root / "models" / "original"
        self.source.mkdir(parents=True)
        for name in SOURCE_FILES:
            (self.source / name).write_bytes(b"source")

    def tearDown(self) -> None:
        self._directory.cleanup()

    def assert_rejected(self, output: Path) -> None:
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            build(self.source, output, force=True)
        for name in SOURCE_FILES:
            self.assertEqual((self.source / name).read_bytes(), b"source")

    def test_force_rejects_output_containing_source(self) -> None:
        self.assert_rejected(self.root / "models")
        self.assert_rejected(self.root)

    def test_force_rejects_output_equal_to_or_inside_source(self) -> None:
        self.assert_rejected(self.source)
        self.assert_rejected(self.source / "derived")

    def test_force_rejects_symlink_to_source_parent(self) -> None:
        link = self.root / "link"
        link.symlink_to(self.root / "models", target_is_directory=True)
        self.assert_rejected(link)

    def test_sibling_output_is_accepted(self) -> None:
        output = self.root / "models" / "derived"
        self.assertEqual(
            _assert_safe_paths(self.source, output),
            (self.source.resolve(), output.resolve()),
        )


if __name__ == "__main__":
    unittest.main()
