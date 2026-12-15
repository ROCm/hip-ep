import os
import pathlib
import subprocess
import sys
import tempfile
import unittest


RUNNER = sys.argv.pop(1)
MODE = sys.argv.pop(1)
if MODE == "onnx":
    EP_LIBRARY = sys.argv.pop(1)
    VERIFIER = sys.argv.pop(1)
    try:
        import onnx
        from onnx import TensorProto, helper
    except ImportError:
        print("ONNX-file export tests require the Python onnx package")
        sys.exit(77)


class RunnerExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = pathlib.Path(self.temporary.name)
        self.output = self.root / "model.xir.mlir"

    def invoke(self, *arguments):
        environment = os.environ.copy()
        if MODE == "onnx":
            environment["MORPHIZEN_EP_LIB"] = EP_LIBRARY
        return subprocess.run(
            [RUNNER, *map(str, arguments)],
            capture_output=True,
            text=True,
            env=environment,
            timeout=120,
        )

    @unittest.skipUnless(MODE == "cli", "CLI-only test")
    def test_conflicting_options(self):
        for arguments in (
            ["--no-ep"],
            ["-L", "left,right"],
            ["--provider-options", "artifact_format=NATIVE"],
        ):
            with self.subTest(arguments=arguments):
                result = self.invoke(
                    "-m",
                    "unused.onnx",
                    "--emit-xir",
                    self.output,
                    *arguments,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Error: --emit-xir", result.stderr)
                self.assertFalse(self.output.exists())

    @unittest.skipUnless(MODE == "cli", "CLI-only test")
    def test_empty_destination(self):
        result = self.invoke("-m", "unused.onnx", "--emit-xir", "")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("nonempty output path", result.stderr)

    @unittest.skipUnless(MODE == "cli", "CLI-only test")
    def test_existing_destination(self):
        self.output.write_text("keep this file")
        result = self.invoke("-m", "unused.onnx", "--emit-xir", self.output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already exists", result.stderr)
        self.assertEqual(self.output.read_text(), "keep this file")

    @unittest.skipUnless(MODE == "cli", "CLI-only test")
    def test_missing_parent(self):
        result = self.invoke(
            "-m",
            "unused.onnx",
            "--emit-xir",
            self.root / "missing/model.mlir",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("directory does not exist", result.stderr)

    def make_model(self, operation="Add", external=False):
        import struct

        left = helper.make_tensor_value_info("left", TensorProto.FLOAT, [2, 3])
        output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 3])
        weights = helper.make_tensor(
            "weights",
            TensorProto.FLOAT,
            [2, 3],
            struct.pack("<6f", 1, 2, 3, 4, 5, 6),
            raw=True,
        )
        inputs = ["left"] if operation in {"Sin", "Erf"} else ["left", "weights"]
        node = helper.make_node(operation, inputs, ["output"])
        graph = helper.make_graph([node], "export", [left], [output], [weights])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        path = self.root / "model.onnx"
        if external:
            onnx.save_model(
                model,
                path,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="weights.bin",
                size_threshold=0,
            )
        else:
            onnx.save_model(model, path)
        return path

    @unittest.skipUnless(MODE == "onnx", "Requires matching EP library")
    def test_native_onnx_export(self):
        for external in (False, True):
            with self.subTest(external=external):
                model = self.make_model(external=external)
                result = self.invoke("-m", model, "--emit-xir", self.output)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                text = self.output.read_text()
                self.assertIn("xir.add", text)
                self.assertIn("xir.const", text)
                for forbidden in (
                    '"hip.',
                    '"onnx.',
                    '"llvm.',
                    "!hip.context",
                    "inference_compute",
                ):
                    self.assertNotIn(forbidden, text)
                verify = subprocess.run(
                    [
                        VERIFIER,
                        str(self.output),
                        "-o",
                        str(self.root / "verified.mlir"),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(verify.returncode, 0, verify.stderr)
                self.assertFalse(list(self.root.glob(".hip-xir-export-*")))
                self.output.unlink()

    @unittest.skipUnless(MODE == "onnx", "Requires matching EP library")
    def test_supported_sin_converts_to_xir(self):
        result = self.invoke(
            "-m", self.make_model(operation="Sin"), "--emit-xir", self.output
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        text = self.output.read_text()
        self.assertIn('"xir.sin"', text)
        self.assertNotIn('"hip.sin"', text)
        verified = subprocess.run(
            [VERIFIER, str(self.output), "-o", str(self.root / "verified.mlir")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(verified.returncode, 0, verified.stderr)

    @unittest.skipUnless(MODE == "onnx", "Requires matching EP library")
    def test_unsupported_model_preserves_hip(self):
        result = self.invoke(
            "-m",
            self.make_model(operation="Erf"),
            "--emit-xir",
            self.output,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('"hip.erf"', self.output.read_text())
        verified = subprocess.run(
            [VERIFIER, str(self.output), "-o", str(self.root / "verified.mlir")],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(verified.returncode, 0, verified.stderr)
        self.assertFalse(list(self.root.glob(".hip-xir-export-*")))


if __name__ == "__main__":
    unittest.main()
