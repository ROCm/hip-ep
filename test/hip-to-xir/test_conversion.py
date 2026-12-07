import pathlib
import subprocess
import sys
import unittest


TOOL = pathlib.Path(sys.argv.pop(1)).resolve()


def module(arguments, result_type, body):
    return f"""module {{
  func.func @main_graph(%ctx: !hip.context, {arguments}) -> {result_type} {{
    {body}
  }}
}}
"""


def binary(
    operation="add",
    element_type="f32",
    left_shape="2x3",
    right_shape="3",
    result_shape="2x3",
):
    left_type = f"tensor<{left_shape}x{element_type}>"
    right_type = f"tensor<{right_shape}x{element_type}>"
    result_type = f"tensor<{result_shape}x{element_type}>"
    result_separator = "->" if operation in ("add", "mul") else ":"
    return module(
        f"%left: {left_type}, %right: {right_type}",
        result_type,
        f"""%init = tensor.empty() : {result_type}
    %result = hip.{operation}(%ctx) ins(%left, %right : {left_type}, {right_type}) outs(%init : {result_type}) {result_separator} {result_type}
    return %result : {result_type}""",
    )


def convolution(
    input_shape="1x2x5x6",
    weight_shape="3x2x2x3",
    result_shape="1x3x3x5",
    group=1,
    kernel="2, 3",
    strides="2, 1",
    pads="1, 2, 0, 1",
    dilations="1, 2",
):
    input_type = f"tensor<{input_shape}xf32>"
    weight_type = f"tensor<{weight_shape}xf32>"
    result_type = f"tensor<{result_shape}xf32>"
    return module(
        f"%input: {input_type}, %weights: {weight_type}",
        result_type,
        f"""%init = tensor.empty() : {result_type}
    %result = hip.conv(%ctx) ins(%input, %weights : {input_type}, {weight_type}) outs(%init : {result_type})
      {{kernel_shape = [{kernel}], strides = [{strides}], pads = [{pads}], dilations = [{dilations}], group = {group} : i64}} : {result_type}
    return %result : {result_type}""",
    )


def quantization(extra="", scale="0.25", precision=0):
    return module(
        "%input: tensor<2x3xf32>",
        "tensor<2x3xf32>",
        f"""%scale = hip.constant {{value = dense<{scale}> : tensor<f32>}} : tensor<f32>
    %zero = hip.constant {{value = dense<128> : tensor<ui8>}} : tensor<ui8>
    %quant_init = tensor.empty() : tensor<2x3xui8>
    %quant = hip.quantize_linear(%ctx) ins(%input, %scale : tensor<2x3xf32>, tensor<f32>)
      zero_point(%zero : tensor<ui8>) outs(%quant_init : tensor<2x3xui8>)
      {{axis = 1 : i64, block_size = 0 : i64, precision = {precision} : i64, saturate = 1 : i64{extra}}} : tensor<2x3xui8>
    %dequant_init = tensor.empty() : tensor<2x3xf32>
    %result = hip.dequantize_linear(%ctx) ins(%quant, %scale : tensor<2x3xui8>, tensor<f32>)
      zero_point(%zero : tensor<ui8>) outs(%dequant_init : tensor<2x3xf32>)
      {{axis = 1 : i64, block_size = 0 : i64}} : tensor<2x3xf32>
    return %result : tensor<2x3xf32>""",
    )


class ConversionTests(unittest.TestCase):
    def convert(self, text):
        result = subprocess.run(
            [str(TOOL), "--convert-hip-to-xir"],
            input=text,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("hip.", result.stdout)
        self.assertNotIn("tensor.empty", result.stdout)
        verified = subprocess.run(
            [str(TOOL)], input=result.stdout, text=True, capture_output=True, timeout=30
        )
        self.assertEqual(verified.returncode, 0, verified.stderr)
        return result.stdout

    def preserve(self, text, expected):
        self.assertIn(expected, self.partial(text))

    def test_broadcast_add(self):
        self.assertIn("xir.add", self.convert(binary()))

    def test_float_types(self):
        for element_type in ("f16", "bf16", "f32"):
            with self.subTest(element_type=element_type):
                self.assertIn("xir.mul", self.convert(binary("mul", element_type)))

    def test_asymmetric_dilated_convolution(self):
        output = self.convert(convolution())
        self.assertIn("xir.conv2d", output)
        self.assertIn("tensor<1x5x6x2xf32>", output)
        self.assertIn("tensor<3x2x3x2xf32>", output)
        self.assertIn("tensor<1x3x5x3xf32>", output)
        self.assertIn("pads = [1, 2, 0, 1]", output)
        self.assertIn("perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]", output)

    def test_depthwise_convolution(self):
        text = convolution(
            "1x2x3x3", "2x1x1x1", "1x2x3x3", 2, "1, 1", "1, 1", "0, 0, 0, 0", "1, 1"
        )
        output = self.convert(text)
        self.assertIn("xir.depthwise_conv2d", output)
        self.assertIn("tensor<1x1x1x2xf32>", output)

    def test_relu_from_max_zero(self):
        text = module(
            "%input: tensor<2x3xf32>",
            "tensor<2x3xf32>",
            """
    %zero = hip.constant {value = dense<0.0> : tensor<f32>} : tensor<f32>
    %init = tensor.empty() : tensor<2x3xf32>
    %result = hip.max(%ctx) ins(%input, %zero : tensor<2x3xf32>, tensor<f32>) outs(%init : tensor<2x3xf32>) : tensor<2x3xf32>
    return %result : tensor<2x3xf32>""",
        )
        self.assertIn("xir.relu", self.convert(text))

    def test_convolution_bias(self):
        text = convolution().replace(
            "%weights: tensor<3x2x2x3xf32>",
            "%weights: tensor<3x2x2x3xf32>, %bias: tensor<3xf32>",
            1,
        )
        text = text.replace(
            "ins(%input, %weights : tensor<1x2x5x6xf32>, tensor<3x2x2x3xf32>)",
            "ins(%input, %weights, %bias : tensor<1x2x5x6xf32>, tensor<3x2x2x3xf32>, tensor<3xf32>)",
        )
        self.assertIn("xir.conv2d", self.convert(text))

    def test_non_relu_max(self):
        self.assertIn("xir.max", self.convert(binary("max")))

    def test_quantize_dequantize(self):
        output = self.convert(quantization())
        self.assertIn("xir.quantize_linear", output)
        self.assertIn("xir.dequantize_linear", output)
        self.assertIn("tensor<ui8>", output)

    def test_singleton_scale_scalar_zero(self):
        text = quantization().replace("tensor<f32>", "tensor<1xf32>")
        self.assertIn("xir.dequantize_linear", self.convert(text))

    def test_per_axis_quantization(self):
        text = quantization().replace("tensor<f32>", "tensor<3xf32>")
        text = text.replace("tensor<ui8>", "tensor<3xui8>")
        text = text.replace("2x3x", "3x2x")
        text = text.replace("axis = 1 : i64", "axis = -2 : i64")
        self.assertIn("axis = 0 : si64", self.convert(text))

    def test_preserve_unsupported_per_axis_scale_length(self):
        text = quantization().replace("tensor<f32>", "tensor<2xf32>")
        text = text.replace("tensor<ui8>", "tensor<2xui8>")
        self.preserve(text, '"hip.quantize_linear"')

    def test_transpose_concat(self):
        text = module(
            "%input: tensor<2x3xf32>",
            "tensor<3x4xf32>",
            """
    %trans_init = tensor.empty() : tensor<3x2xf32>
    %trans = hip.transpose(%ctx) ins(%input : tensor<2x3xf32>) outs(%trans_init : tensor<3x2xf32>) {perm = [1, 0]} : tensor<3x2xf32>
    %concat_init = tensor.empty() : tensor<3x4xf32>
    %result = hip.concat(%ctx) ins(%trans, %trans : tensor<3x2xf32>, tensor<3x2xf32>) outs(%concat_init : tensor<3x4xf32>) {axis = 1 : i64} : tensor<3x4xf32>
    return %result : tensor<3x4xf32>""",
        )
        output = self.convert(text)
        self.assertIn("xir.transpose", output)
        self.assertIn("axis = 1 : si64", output)

    def test_preserve_function_metadata(self):
        text = binary().replace(
            "%left: tensor<2x3xf32>", '%left: tensor<2x3xf32> {onnx.name = "input"}', 1
        )
        self.assertIn('onnx.name = "input"', self.convert(text))

    def test_multiple_functions(self):
        first = binary().removeprefix("module {").removesuffix("}\n")
        second = first.replace("@main_graph", "@second_graph")
        output = self.convert("module {" + first + second + "}")
        self.assertEqual(output.count("xir.add"), 2)
        self.assertIn("@second_graph", output)

    def test_preserve_initialized_destination(self):
        self.preserve(
            binary().replace("outs(%init :", "outs(%left :", 1),
            '"hip.add"',
        )

    def test_insert_slice_concat(self):
        text = module(
            "%left: tensor<1x2x3xf32>, %right: tensor<1x4x3xf32>",
            "tensor<1x6x3xf32>",
            """
    %init = tensor.empty() : tensor<1x6x3xf32>
    %first = tensor.insert_slice %left into %init[0, 0, 0] [1, 2, 3] [1, 1, 1] : tensor<1x2x3xf32> into tensor<1x6x3xf32>
    %result = tensor.insert_slice %right into %first[0, 2, 0] [1, 4, 3] [1, 1, 1] : tensor<1x4x3xf32> into tensor<1x6x3xf32>
    return %result : tensor<1x6x3xf32>""",
        )
        self.assertIn("xir.concat", self.convert(text))
        self.preserve(
            text.replace("%first[0, 2, 0]", "%first[0, 1, 0]"),
            '"tensor.insert_slice"',
        )

    def test_preserve_incomplete_insert_slice(self):
        text = module(
            "%input: tensor<2xf32>",
            "tensor<3xf32>",
            """
    %init = tensor.empty() : tensor<3xf32>
    %result = tensor.insert_slice %input into %init[0] [2] [1] : tensor<2xf32> into tensor<3xf32>
    return %result : tensor<3xf32>""",
        )
        self.preserve(text, '"tensor.insert_slice"')

    def test_full_insert_slice(self):
        text = module(
            "%input: tensor<2xf32>",
            "tensor<2xf32>",
            """
    %init = tensor.empty() : tensor<2xf32>
    %result = tensor.insert_slice %input into %init[0] [2] [1] : tensor<2xf32> into tensor<2xf32>
    return %result : tensor<2xf32>""",
        )
        self.assertNotIn("insert_slice", self.convert(text))

    def test_preserve_grouped_convolution(self):
        text = convolution(
            "1x4x3x3", "4x2x1x1", "1x4x3x3", 2, "1, 1", "1, 1", "0, 0, 0, 0", "1, 1"
        )
        self.preserve(text, '"hip.conv"')

    def test_preserve_unsupported_conv_shape(self):
        self.preserve(convolution(result_shape="1x3x4x5"), '"hip.conv"')

    def test_preserve_zero_stride(self):
        self.preserve(convolution(strides="0, 1"), '"hip.conv"')

    def test_preserve_unsupported_attribute(self):
        text = convolution().replace(
            "group = 1 : i64", 'group = 1 : i64, activation = "tanh"'
        )
        self.preserve(text, '"hip.conv"')

    def test_preserve_dynamic_shape(self):
        text = module(
            "%input: tensor<?x3xf32>",
            "tensor<?x3xf32>",
            "return %input : tensor<?x3xf32>",
        )
        self.preserve(text, "tensor<?x3xf32>")

    def test_preserve_memref(self):
        text = module(
            "%input: memref<2x3xf32>",
            "memref<2x3xf32>",
            "return %input : memref<2x3xf32>",
        )
        self.preserve(text, "memref<2x3xf32>")

    def test_preserve_unsupported_precision(self):
        self.preserve(quantization(precision=1), '"hip.quantize_linear"')

    def test_preserve_packed_quantization(self):
        self.preserve(quantization(extra=", packed_int4"), '"hip.quantize_linear"')

    def test_preserve_zero_scale(self):
        self.preserve(quantization(scale="0.0"), '"hip.quantize_linear"')

    def test_preserve_external_constant(self):
        text = module(
            "%input: tensor<2xf32>",
            "tensor<2xf32>",
            """
    %result = hip.constant {location = "weights.bin", offset = 0 : i64, size = 8 : i64} : tensor<2xf32>
    return %result : tensor<2xf32>""",
        )
        self.preserve(text, '"hip.constant"')

    def test_preserve_uninitialized_return(self):
        text = module(
            "%input: tensor<2xf32>",
            "tensor<2xf32>",
            """
    %result = tensor.empty() : tensor<2xf32>
    return %result : tensor<2xf32>""",
        )
        self.preserve(text, '"tensor.empty"')

    def test_preserve_min(self):
        self.preserve(binary("min"), '"hip.min"')

    def partial(self, text):
        result = subprocess.run(
            [str(TOOL), "--convert-hip-to-xir", "--mlir-print-op-generic"],
            input=text,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        verified = subprocess.run(
            [str(TOOL)],
            input=result.stdout,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertEqual(verified.returncode, 0, verified.stderr)
        return result.stdout

    def test_preserve_unsupported_operation(self):
        output = self.partial(binary("min"))
        self.assertIn('"hip.min"', output)
        self.assertIn("!hip.context", output)
        self.assertIn('"tensor.empty"', output)

    def test_convert_both_sides_of_sigmoid(self):
        text = module(
            "%left: tensor<2x3xf32>, %right: tensor<2x3xf32>",
            "tensor<2x3xf32>",
            """%init = tensor.empty() : tensor<2x3xf32>
    %sum = hip.add(%ctx) ins(%left, %right : tensor<2x3xf32>, tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
    %sigmoid = hip.sigmoid(%ctx) ins(%sum : tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) : tensor<2x3xf32>
    %result = hip.mul(%ctx) ins(%sigmoid, %left : tensor<2x3xf32>, tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
    return %result : tensor<2x3xf32>""",
        )
        output = self.partial(text)
        self.assertIn('"xir.add"', output)
        self.assertIn('"hip.sigmoid"', output)
        self.assertIn('"xir.mul"', output)
        self.assertIn("!hip.context", output)
        self.assertNotIn('"hip.add"', output)
        self.assertNotIn('"hip.mul"', output)

    def test_preserve_unsupported_convolution_variant(self):
        text = convolution(
            "1x4x3x3",
            "4x2x1x1",
            "1x4x3x3",
            2,
            "1, 1",
            "1, 1",
            "0, 0, 0, 0",
            "1, 1",
        )
        output = self.partial(text)
        self.assertIn('"hip.conv"', output)
        self.assertNotIn('"xir.conv2d"', output)
        self.assertNotIn('"xir.transpose"', output)

    def test_preserve_unknown_attributes(self):
        text = convolution().replace(
            "group = 1 : i64", 'group = 1 : i64, activation = "tanh"'
        )
        output = self.partial(text)
        self.assertIn('"hip.conv"', output)
        self.assertIn('activation = "tanh"', output)

    def test_preserve_dynamic_operation(self):
        text = binary(left_shape="?x3", right_shape="?x3", result_shape="?x3")
        text = text.replace(
            "%init = tensor.empty()",
            "%size = arith.constant 2 : index\n    %init = tensor.empty(%size)",
        )
        self.assertIn('"hip.add"', self.partial(text))

    def test_preserve_partial_insert_slice(self):
        text = module(
            "%input: tensor<2xf32>",
            "tensor<3xf32>",
            """%init = tensor.empty() : tensor<3xf32>
    %result = tensor.insert_slice %input into %init[0] [2] [1] : tensor<2xf32> into tensor<3xf32>
    return %result : tensor<3xf32>""",
        )
        self.assertIn('"tensor.insert_slice"', self.partial(text))

    def test_preserve_unsupported_quantization(self):
        output = self.partial(quantization(precision=1))
        self.assertIn('"hip.quantize_linear"', output)
        self.assertIn('"xir.dequantize_linear"', output)
        self.assertIn("!hip.context", output)

    def test_partial_still_rejects_invalid_ir(self):
        text = binary().replace(
            "return %result : tensor<2x3xf32>", "return %right : tensor<3xf32>"
        )
        result = subprocess.run(
            [str(TOOL), "--convert-hip-to-xir"],
            input=text,
            text=True,
            capture_output=True,
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("error:", result.stderr)


if __name__ == "__main__":
    unittest.main()
