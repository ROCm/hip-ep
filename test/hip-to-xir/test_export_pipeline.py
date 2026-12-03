import pathlib
import subprocess
import sys
import tempfile
import unittest


EXPORTER = sys.argv.pop(1)
VERIFIER = sys.argv.pop(1)

ADD = """module {
  func.func @main_graph(%left: tensor<2x3xf32>, %right: tensor<2x3xf32>)
      -> tensor<2x3xf32> {
    %sum = "onnx.Add"(%left, %right) :
      (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
    return %sum : tensor<2x3xf32>
  }
}
"""


class ExportPipelineTests(unittest.TestCase):
    def run_export(self, source, accepted=True, expected="xir.add", mixed=False):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            model = root / "input.mlir"
            output = root / "output.mlir"
            model.write_text(source)
            result = subprocess.run(
                [EXPORTER, str(model), str(output)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if not accepted:
                self.assertNotEqual(result.returncode, 0, result.stderr)
                self.assertFalse(output.exists())
                return ""
            self.assertEqual(result.returncode, 0, result.stderr)
            text = output.read_text()
            self.assertIn(expected, text)
            forbidden_names = ["onnx.", "llvm.", "memref.", "inference_compute"]
            if not mixed:
                forbidden_names.append("hip.")
            for forbidden in forbidden_names:
                self.assertNotIn(forbidden, text)
            verify = subprocess.run(
                [VERIFIER, str(output), "-o", str(root / "verified.mlir")],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(verify.returncode, 0, verify.stderr)
            return text

    def test_native_add(self):
        self.run_export(ADD)

    def test_inline_constant(self):
        source = ADD.replace(
            "%left: tensor<2x3xf32>, %right: tensor<2x3xf32>",
            "%left: tensor<2x3xf32>",
        ).replace(
            "    %sum =",
            '    %right = "onnx.Constant"() {value = dense<1.0> : tensor<2x3xf32>}'
            " : () -> tensor<2x3xf32>\n    %sum =",
        )
        self.assertIn("xir.const", self.run_export(source))

    def test_unsupported_operation(self):
        output = self.run_export(
            ADD.replace('"onnx.Add"', '"onnx.Sub"'),
            expected='"hip.sub"',
            mixed=True,
        )
        self.assertIn("!hip.context", output)

    def test_dynamic_shape(self):
        output = self.run_export(
            ADD.replace("2x3xf32", "?x3xf32"),
            expected='"hip.add"',
            mixed=True,
        )
        self.assertIn("!hip.context", output)

    def test_multiple_functions(self):
        self.run_export(
            ADD.replace("module {", "module { func.func private @other()"),
            accepted=False,
        )

    def test_empty_module(self):
        self.run_export("module {}", accepted=False)

    def test_memory_reference(self):
        source = """module {
          func.func @main_graph() -> tensor<2xf32> {
            %weight = "onnx.Constant"() {
              location = "*/_ORT_MEM_ADDR_/*", offset = 1 : i64, size = 8 : i64
            } : () -> tensor<2xf32>
            return %weight : tensor<2xf32>
          }
        }"""
        self.run_export(source, accepted=False)


if __name__ == "__main__":
    unittest.main()
