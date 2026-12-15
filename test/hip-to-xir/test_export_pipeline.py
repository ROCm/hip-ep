import pathlib
import json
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
    def run_export(self, source, accepted=True, expected="xir.add", mixed=False, retained_onnx=False, initializers=None, error_contains=None):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            model = root / "input.mlir"
            output = root / "output.mlir"
            model.write_text(source)
            command = [EXPORTER, str(model), str(output)]
            if initializers is not None:
                manifest = root / "initializers.json"
                manifest.write_text(json.dumps(initializers))
                command.append(str(manifest))
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if not accepted:
                self.assertNotEqual(result.returncode, 0, result.stderr)
                if error_contains:
                    self.assertGreater(result.returncode, 0, result.stderr)
                    self.assertIn(error_contains, result.stderr)
                self.assertFalse(output.exists())
                return ""
            self.assertEqual(result.returncode, 0, result.stderr)
            text = output.read_text()
            self.assertIn(expected, text)
            forbidden_names = ["llvm.", "memref.", "inference_compute"]
            if not retained_onnx:
                forbidden_names.append("onnx.")
            if not mixed:
                forbidden_names.append("hip.")
            for forbidden in forbidden_names:
                self.assertNotIn(forbidden, text)
            verify = subprocess.run(
                [VERIFIER, str(output), "-o", str(root / "verified.mlir")]
                + (["--allow-unregistered-dialect"] if retained_onnx else []),
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(verify.returncode, 0, verify.stderr)
            return text

    def test_native_add(self):
        self.run_export(ADD)

    def test_source_division_not_explicit_reciprocal_multiply(self):
        source = '''module {
  func.func @main_graph(%left: tensor<2x3xf32>, %right: tensor<1x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
    %division = "onnx.Div"(%left, %right) {node.outputs = ["division"], onnx_node_name = "not_named_div"} : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
    %reciprocal = "onnx.Reciprocal"(%right) {node.outputs = ["reciprocal"], onnx_node_name = "not_named_div"} : (tensor<1x3xf32>) -> tensor<1x3xf32>
    %multiply = "onnx.Mul"(%left, %reciprocal) {node.outputs = ["multiply"], onnx_node_name = "misleading/Div"} : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32>
    return %division, %multiply : tensor<2x3xf32>, tensor<2x3xf32>
  }
}'''
        output = self.run_export(source, expected='"xir.div"')
        self.assertEqual(output.count('"xir.div"'), 1)
        self.assertEqual(output.count('"xir.reciprocal"'), 1)
        self.assertEqual(output.count('"xir.mul"'), 1)
        self.assertNotIn("hip.xir_export", output)
        self.assertIn('ResultNames = [["division"]]', output)

    def packed_source(self, shape=(4,), unsigned=False, size=2):
        dimensions = "".join(f"{dimension}x" for dimension in shape)
        storage = "ui8" if unsigned else "i8"
        return f'''module {{
  func.func @main_graph() -> tensor<{dimensions}f32> {{
    %data = "onnx.Constant"() {{node.outputs = ["packed"], location = "*/_ORT_MEM_ADDR_/*", offset = 1 : i64, size = {size} : i64}} : () -> tensor<{dimensions}{storage}>
    %scale = "onnx.Constant"() {{value = dense<0.25> : tensor<f32>}} : () -> tensor<f32>
    %zero = "onnx.Constant"() {{value = dense<0> : tensor<{storage}>}} : () -> tensor<{storage}>
    %result = "onnx.DequantizeLinear"(%data, %scale, %zero) {{axis = 0 : si64, node.outputs = ["result"]}} : (tensor<{dimensions}{storage}>, tensor<f32>, tensor<{storage}>) -> tensor<{dimensions}f32>
    return %result : tensor<{dimensions}f32>
  }}
}}'''

    def test_typed_packed_initializers(self):
        for shape, data, signed_values, unsigned_values in [
            ((4,), [248, 112], "[-8, -1, 0, 7]", "[8, 15, 0, 7]"),
            ((3,), [248, 160], "[-8, -1, 0]", "[8, 15, 0]"),
            ((), [248], "-8", "8"),
        ]:
            for unsigned in [False, True]:
                with self.subTest(shape=shape, unsigned=unsigned):
                    output = self.run_export(self.packed_source(shape, unsigned, len(data)),
                        expected='"xir.dequantize_linear"', initializers=[dict(
                            name="packed", shape=list(shape), storage="uint4" if unsigned else "int4", data=data)])
                    values = unsigned_values if unsigned else signed_values
                    self.assertIn(f"dense<{values}>", output)
                    self.assertNotIn("_ORT_MEM_ADDR_", output)

    def test_reject_invalid_packed_snapshot(self):
        valid = dict(name="packed", shape=[4], storage="int4", data=[248, 112])
        for replacement in [dict(name="other"), dict(shape=[5]), dict(data=[248]),
                            dict(storage="uint4"), dict(data=[248, 112, 0])]:
            with self.subTest(replacement=replacement):
                self.run_export(self.packed_source(), accepted=False,
                                initializers=[{**valid, **replacement}])
        self.run_export(self.packed_source(), accepted=False, initializers=[])
        self.run_export(self.packed_source(), accepted=False, initializers=[valid, valid])
        self.run_export(self.packed_source(size=1), accepted=False, initializers=[valid])
        self.run_export(self.packed_source().replace('"*/_ORT_MEM_ADDR_/*"', '"arbitrary.bin"'),
                        accepted=False, initializers=[valid])

    def test_packed_zero_point(self):
        for unsigned in [False, True]:
            with self.subTest(unsigned=unsigned):
                storage = "uint4" if unsigned else "int4"
                element = "ui8" if unsigned else "i8"
                source = self.packed_source(unsigned=unsigned).replace(
                    f'value = dense<0> : tensor<{element}>',
                    'node.outputs = ["zero"], location = "*/_ORT_MEM_ADDR_/*", offset = 1 : i64, size = 1 : i64')
                self.run_export(source, expected='"xir.dequantize_linear"', initializers=[
                    dict(name="packed", shape=[4], storage=storage, data=[248, 112]),
                    dict(name="zero", shape=[], storage=storage, data=[15])])

    def test_reject_packed_non_dequantize_use(self):
        source = self.packed_source().replace(
            '    return %result : tensor<4xf32>',
            '    %extra = "onnx.Identity"(%data) : (tensor<4xi8>) -> tensor<4xi8>\n'
            '    return %result : tensor<4xf32>')
        self.run_export(source, accepted=False, initializers=[
            dict(name="packed", shape=[4], storage="int4", data=[248, 112])])

    def test_last_axis_softmax(self):
        source = """module {
  func.func @main_graph(%input: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
    %result = "onnx.Softmax"(%input) {axis = -1 : si64, node.outputs = ["probabilities"]} : (tensor<2x3x4xf32>) -> tensor<2x3x4xf32>
    return %result : tensor<2x3x4xf32>
  }
}
"""
        output = self.run_export(source, expected='"xir.softmax"')
        self.assertIn('axis = 2 : si64', output)
        self.assertIn('ResultNames = [["probabilities"]]', output)

    def test_spatial_rearrangements(self):
        for operation, input_shape, output_shape, mode, target in (
            ("DepthToSpace", "1x8x3x4", "1x2x6x8", "DCR", "gstiling"),
            ("DepthToSpace", "1x8x3x4", "1x2x6x8", "CRD", "gstiling"),
            ("SpaceToDepth", "1x2x6x8", "1x8x3x4", None, "space_to_depth"),
        ):
            with self.subTest(operation=operation, mode=mode):
                mode_attribute = f', mode = "{mode}"' if mode else ""
                source = f"""module {{
  func.func @main_graph(%input: tensor<{input_shape}xf32>) -> tensor<{output_shape}xf32> {{
    %result = "onnx.{operation}"(%input) {{blocksize = 2 : si64{mode_attribute}, node.outputs = ["rearranged"]}} : (tensor<{input_shape}xf32>) -> tensor<{output_shape}xf32>
    return %result : tensor<{output_shape}xf32>
  }}
}}
"""
                output = self.run_export(source, expected=f'"xir.{target}"')
                self.assertIn("block_size = 2 : i64", output)
                self.assertIn('ResultNames = [["rearranged"]]', output)
                self.assertNotIn('"xir.reshape"', output)
                if mode:
                    self.assertIn(f'mode = "{mode}"', output)

    def test_signed_batchnorm_inference_mode(self):
        source = """module {
  func.func @main_graph(%input: tensor<1x3x2x2xf32>, %param: tensor<3xf32>) -> tensor<1x3x2x2xf32> {
    %result = "onnx.BatchNormalization"(%input, %param, %param, %param, %param) {epsilon = 0.00001 : f32, training_mode = 0 : si64} : (tensor<1x3x2x2xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>) -> tensor<1x3x2x2xf32>
    return %result : tensor<1x3x2x2xf32>
  }
}
"""
        self.run_export(source, expected='"xir.batchnorm"')
        output = self.run_export(source.replace("0 : si64", "1 : si64"),
                                 expected='"onnx.BatchNormalization"',
                                 mixed=True, retained_onnx=True)
        self.assertNotIn('"xir.batchnorm"', output)
        self.assertIn("training_mode = 1 : i64", output)

    def test_signed_reduce_sum_keepdims(self):
        for keepdims, shape in ((0, "2"), (1, "2x1")):
            with self.subTest(keepdims=keepdims):
                source = f"""module {{
  func.func @main_graph(%input: tensor<2x3xf32>) -> tensor<{shape}xf32> {{
    %axes = "onnx.Constant"() {{value = dense<1> : tensor<1xi64>}} : () -> tensor<1xi64>
    %result = "onnx.ReduceSum"(%input, %axes) {{keepdims = {keepdims} : si64, node.outputs = ["sum"]}} : (tensor<2x3xf32>, tensor<1xi64>) -> tensor<{shape}xf32>
    return %result : tensor<{shape}xf32>
  }}
}}
"""
                output = self.run_export(source, expected='"xir.reduction_sum"')
                self.assertIn('ResultNames = [["sum"]]', output)
                self.assertIn(f"tensor<{shape}xf32>", output)

    def test_reduce_sum_constant_axes_forms(self):
        for values, count, noop, shape, operation in (
            ("[-1]", 1, 0, "2x", '"xir.reduction_sum"'),
            ("[0, 1]", 2, 0, "", '"xir.reduction_sum"'),
            ("[]", 0, 0, "", '"hip.reduce_sum"'),
            ("[]", 0, 1, "2x3x", '"hip.reduce_sum"'),
        ):
            with self.subTest(values=values, noop=noop):
                source = f"""module {{
  func.func @main_graph(%input: tensor<2x3xf32>) -> tensor<{shape}f32> {{
    %axes = "onnx.Constant"() {{value = dense<{values}> : tensor<{count}xi64>}} : () -> tensor<{count}xi64>
    %result = "onnx.ReduceSum"(%input, %axes) {{keepdims = 0 : si64, noop_with_empty_axes = {noop} : si64, node.outputs = ["sum"]}} : (tensor<2x3xf32>, tensor<{count}xi64>) -> tensor<{shape}f32>
    return %result : tensor<{shape}f32>
  }}
}}
"""
                output = self.run_export(source, expected=operation,
                                         mixed=count == 0)
                self.assertIn(f"tensor<{shape}f32>", output)
                self.assertIn('ResultNames = [["sum"]]', output)
                if count == 0:
                    self.assertNotIn('"xir.reduction_sum"', output)
                    self.assertIn("keepdims = 0 : i64", output)
                    self.assertIn(f"noop_with_empty_axes = {noop} : i64", output)
                    self.assertIn("reduced_axes = array<i64>" if noop else
                                  "reduced_axes = array<i64: 0, 1>", output)

    def test_shared_reduction_axes_constant(self):
        source = """module {
  func.func @main_graph(%input: tensor<2x3xf32>) -> (tensor<2xf32>, tensor<1xi64>) {
    %axes = "onnx.Constant"() {value = dense<-1> : tensor<1xi64>, node.outputs = ["axes"]} : () -> tensor<1xi64>
    %result = "onnx.ReduceSum"(%input, %axes) {keepdims = 0 : si64, node.outputs = ["sum"]} : (tensor<2x3xf32>, tensor<1xi64>) -> tensor<2xf32>
    return %result, %axes : tensor<2xf32>, tensor<1xi64>
  }
}
"""
        output = self.run_export(source, expected='"xir.reduction_sum"')
        self.assertIn('"xir.const"', output)
        self.assertIn("dense<-1> : tensor<1xi64>", output)
        self.assertIn('ResultNames = [["sum"]]', output)

    def test_dynamic_reduction_axes_keepdims(self):
        source = """module {
  func.func @main_graph(%input: tensor<2x3xf32>, %axes: tensor<1xi64>) -> tensor<2x1xf32> {
    %result = "onnx.ReduceSum"(%input, %axes) {keepdims = 1 : si64, node.outputs = ["sum"]} : (tensor<2x3xf32>, tensor<1xi64>) -> tensor<2x1xf32>
    return %result : tensor<2x1xf32>
  }
}
"""
        output = self.run_export(source, expected='"hip.reduce_sum"', mixed=True)
        self.assertIn("keepdims = 1 : i64", output)
        self.assertIn('ResultNames = [["sum"]]', output)
        reduced = source.replace("keepdims = 1", "keepdims = 0").replace(
            "tensor<2x1xf32>", "tensor<2xf32>"
        )
        self.run_export(reduced, accepted=False,
                        error_contains="requires constant ReduceSum axes")

    def test_log_softmax_reduction_preparation(self):
        source = """module {
  func.func @main_graph(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
    %result = "onnx.LogSoftmax"(%input) {axis = -1 : si64, node.outputs = ["normalized"]} : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %result : tensor<2x3xf32>
  }
}
"""
        output = self.run_export(source, expected='"xir.log_softmax"')
        self.assertIn('ResultNames = [["normalized"]]', output)

    def test_signed_concat_axis(self):
        source = """module {
  func.func @main_graph(%input: tensor<2x3xf32>) -> tensor<2x6xf32> {
    %result = "onnx.Concat"(%input, %input) {axis = 1 : si64} : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x6xf32>
    return %result : tensor<2x6xf32>
  }
}
"""
        output = self.run_export(source, expected='"xir.concat"')
        self.assertIn("tensor<2x6xf32>", output)

    def test_named_add(self):
        source = ADD.replace('%right) :', '%right) {node.outputs = ["sum"]} :')
        output = self.run_export(source)
        self.assertIn('ResultNames = [["sum"]]', output)
        self.assertIn('xmc.result_names_available', output)
        self.assertIn('loc("sum"', output)

    def test_named_unsupported_operation(self):
        source = ADD.replace('"onnx.Add"', '"onnx.Div"').replace(
            '%right) :', '%right) {node.outputs = ["quotient"]} :'
        )
        output = self.run_export(source, expected='"hip.div"', mixed=True)
        self.assertIn('ResultNames = [["quotient"]]', output)

    def test_named_clip_decomposition(self):
        source = '''module {
          func.func @main_graph(%input: tensor<2x3xf32>) -> tensor<2x3xf32> {
            %lower = "onnx.Constant"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
            %upper = "onnx.Constant"() {value = dense<6.0> : tensor<f32>} : () -> tensor<f32>
            %output = "onnx.Clip"(%input, %lower, %upper) {node.outputs = ["clipped"]}
              : (tensor<2x3xf32>, tensor<f32>, tensor<f32>) -> tensor<2x3xf32>
            return %output : tensor<2x3xf32>
          }
        }'''
        output = self.run_export(source, expected='"xir.clamp"')
        named = [line for line in output.splitlines() if 'ResultNames = [["clipped"]]' in line]
        self.assertEqual(len(named), 1)
        self.assertIn('"xir.clamp"', named[0])

    def test_duplicate_source_names_not_guessed(self):
        source = ADD.replace('%right) :', '%right) {node.outputs = ["duplicate"]} :')
        source = source.replace('return %sum', '''%other = "onnx.Mul"(%sum, %right)
              {node.outputs = ["duplicate"]} : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
            return %other''')
        output = self.run_export(source)
        self.assertNotIn('ResultNames = [["duplicate"]]', output)

    def test_synthetic_name_collision(self):
        source = ADD.replace('%right) :', '%right) {node.outputs = ["main_graph.hip_to_xir.0"]} :')
        output = self.run_export(source)
        self.assertEqual(output.count('ResultNames = [["main_graph.hip_to_xir.0"]]'), 1)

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
            ADD.replace('"onnx.Add"', '"onnx.Div"'),
            expected='"hip.div"',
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
