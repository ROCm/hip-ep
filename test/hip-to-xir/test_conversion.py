import pathlib
import random
import re
import struct
import subprocess
import sys
import unittest


TOOL = pathlib.Path(sys.argv.pop(1)).absolute()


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


def clipping(lower="0.0", upper="6.0", reverse=False):
    operands = "%upper, %relu" if reverse else "%relu, %upper"
    types = (
        "tensor<f32>, tensor<2x3xf32>"
        if reverse
        else "tensor<2x3xf32>, tensor<f32>"
    )
    return module(
        "%input: tensor<2x3xf32>",
        "tensor<2x3xf32>",
        f"""%zero = hip.constant {{value = dense<{lower}> : tensor<f32>}} : tensor<f32>
    %upper = hip.constant {{value = dense<{upper}> : tensor<f32>}} : tensor<f32>
    %init = tensor.empty() : tensor<2x3xf32>
    %relu = hip.max(%ctx) ins(%input, %zero : tensor<2x3xf32>, tensor<f32>) outs(%init : tensor<2x3xf32>) : tensor<2x3xf32>
    %result = hip.min(%ctx) ins({operands} : {types}) outs(%init : tensor<2x3xf32>) : tensor<2x3xf32>
    return %result : tensor<2x3xf32>""",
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


def pooling(global_pool=False, mode=0, include_pad=0):
    output_type = "tensor<1x2x1x1xf32>" if global_pool else "tensor<1x2x3x4xf32>"
    operation = "hip.global_pool" if global_pool else "hip.pool"
    attributes = (
        f"mode = {mode} : i64, p = 2 : i64"
        if global_pool
        else f"pool_mode = {mode} : i64, kernel_shape = [2, 3], "
        "strides = [2, 2], pads = [1, 2, 0, 1], dilations = [1, 1], "
        f"ceil_mode = 0 : i64, count_include_pad = {include_pad} : i64, "
        "storage_order = 0 : i64, p = 2 : i64"
    )
    return module(
        "%input: tensor<1x2x5x6xf32>",
        output_type,
        f"""%init = tensor.empty() : {output_type}
    %result = {operation}(%ctx) ins(%input : tensor<1x2x5x6xf32>)
      outs(%init : {output_type}) {{{attributes}}} : {output_type}
    return %result : {output_type}""",
    )


def resize(mode=1, coordinate=0, nearest=2, extra=""):
    return module(
        "%input: tensor<1x2x3x4xf32>",
        "tensor<1x2x6x8xf32>",
        f"""%init = tensor.empty() : tensor<1x2x6x8xf32>
    %result = hip.resize(%ctx) ins(%input : tensor<1x2x3x4xf32>)
      outs(%init : tensor<1x2x6x8xf32>)
      {{mode = {mode} : i64, coord_transform = {coordinate} : i64,
       nearest_mode = {nearest} : i64{extra}}} : tensor<1x2x6x8xf32>
    return %result : tensor<1x2x6x8xf32>""",
    )


class ConversionTests(unittest.TestCase):
    def source_division(self, reciprocal_origin=7, multiply_origin=7,
                        kind="onnx.Div", source_type="tensor<2x3xf32>", protected=""):
        def location(origin):
            if origin is None:
                return 'loc("misleading/Div")'
            return ('loc(fused<{hip.xir_export.origin = ' + str(origin) +
                    ' : i64, hip.xir_export.source_operation = "' + kind +
                    '", hip.xir_export.source_type = ' + source_type + '}>'
                    '["same_display_name"])')
        return module("%left: tensor<2x3xf32>, %right: tensor<1x3xf32>",
                      "tensor<2x3xf32>", f'''
    %reciprocal = "xir.reciprocal"(%right) : (tensor<1x3xf32>) -> tensor<1x3xf32> {location(reciprocal_origin)}
    %result = "xir.mul"(%left, %reciprocal) {{ResultNames = [["result"]]{protected}}} : (tensor<2x3xf32>, tensor<1x3xf32>) -> tensor<2x3xf32> {location(multiply_origin)}
    return %result : tensor<2x3xf32>''')

    def test_restore_division_with_source_contract(self):
        result = subprocess.run([str(TOOL), "--convert-hip-to-xir", "--mlir-print-op-generic"],
                                input=self.source_division(), text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('"xir.div"', result.stdout)
        self.assertNotIn('"xir.reciprocal"', result.stdout)
        self.assertNotIn('"xir.mul"', result.stdout)
        self.assertIn('ResultNames = [["result"]]', result.stdout)

    def test_restore_division_rejects_unproven_origin(self):
        for options in [dict(reciprocal_origin=None), dict(multiply_origin=None),
                        dict(reciprocal_origin=8), dict(kind="onnx.Mul"),
                        dict(source_type="tensor<3x2xf32>"), dict(multiply_origin=-1),
                        dict(protected=", xmc.no_fold = true")]:
            with self.subTest(options=options):
                result = subprocess.run([str(TOOL), "--convert-hip-to-xir", "--mlir-print-op-generic"],
                    input=self.source_division(**options), text=True, capture_output=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn('"xir.reciprocal"', result.stdout)
                self.assertIn('"xir.mul"', result.stdout)
                self.assertNotIn('"xir.div"', result.stdout)

    def test_new_canonicalization_rejections_are_quiet(self):
        for text in (self.reciprocal_multiply(protected=", xmc.no_fold = true"),
                     self.reciprocal_multiply(protected=", unsupported = true"),
                     self.quantized_batched_matmul(protected=", xmc.no_fold = true"),
                     self.quantized_spatial_binary(protected=", unsupported = true"),
                     self.quantized_scalar_gather().replace('saturate = 1 : si64,', 'saturate = 1 : si64, xmc.no_fold = true,')):
            result = subprocess.run([str(TOOL), "--convert-hip-to-xir"], input=text,
                                    text=True, capture_output=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("error:", result.stderr)

    def quantized_spatial_binary(self, operation="add", element="ui16", zero=31000,
                                 right_shape="1x4x2x3", shared=False, protected="", through_division=False):
        result_type = f"tensor<1x4x2x3x{element}>"
        returns = "%quantized, %binary" if shared else "%quantized"
        return_types = result_type + (", tensor<1x4x2x3xf32>" if shared else "")
        text = module(f"%left: tensor<1x2x3x4x{element}>, %right: tensor<{right_shape}x{element}>",
            f"({return_types})" if shared else result_type, f'''
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<0.003> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %transposed = "xir.transpose"(%left) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<1x2x3x4x{element}>) -> tensor<1x4x2x3x{element}>
    %xdq = "xir.dequantize_linear"(%transposed, %xs, %zero) {{axis = 1 : si64}} : (tensor<1x4x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3xf32>
    %rdq = "xir.dequantize_linear"(%right, %xs, %zero) {{axis = 1 : si64}} : (tensor<{right_shape}x{element}>, tensor<f32>, tensor<{element}>) -> tensor<{right_shape}xf32>
    %binary = "xir.{operation}"(%xdq, %rdq) {{ResultNames = [["float_binary"]]{protected}}} : (tensor<1x4x2x3xf32>, tensor<{right_shape}xf32>) -> tensor<1x4x2x3xf32>
    %quantized = "xir.quantize_linear"(%binary, %ys, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_binary"]]}} : (tensor<1x4x2x3xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3x{element}>
    return {returns} : {return_types}''')
        if through_division:
            text = text.replace('%binary =', f'''%divisor = "xir.const"() {{value = dense<2.0> : tensor<f32>}} : () -> tensor<f32>
    %divided = "xir.div"(%xdq, %divisor) {{}} : (tensor<1x4x2x3xf32>, tensor<f32>) -> tensor<1x4x2x3xf32>
    %divided_q = "xir.quantize_linear"(%divided, %xs, %zero) {{axis = 1 : si64, saturate = 1 : si64}} : (tensor<1x4x2x3xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3x{element}>
    %divided_dq = "xir.dequantize_linear"(%divided_q, %xs, %zero) {{axis = 1 : si64}} : (tensor<1x4x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3xf32>
    %binary =''', 1)
            text = text.replace(f'"xir.{operation}"(%xdq, %rdq)', f'"xir.{operation}"(%divided_dq, %rdq)')
        return text

    def quantized_sequence_add(self, element="ui16", reverse=False, shared=False):
        zero = {"ui8": 128, "i8": -12, "ui16": 32768, "i16": -1000}[element]
        values = [[zero + offset for offset in range(-3, 0)],
                  [zero + offset for offset in range(0, 3)]]
        result = f"tensor<2x2x3x{element}>"
        return_types = result + (", tensor<2x2x3xf32>" if shared else "")
        returns = "%quantized, %sum" if shared else "%quantized"
        arguments = "%rdq, %ldq" if reverse else "%ldq, %rdq"
        operand_types = "tensor<2x3xf32>, tensor<2x2x3xf32>" if reverse else "tensor<2x2x3xf32>, tensor<2x3xf32>"
        return module(f"%input: {result}", f"({return_types})" if shared else result, f'''
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %ws = "xir.const"() {{value = dense<0.011> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<0.003> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %right = "xir.const"() {{value = dense<{values}> : tensor<2x3x{element}>, ResultNames = [["position_codes"]]}} : () -> tensor<2x3x{element}>
    %ldq = "xir.dequantize_linear"(%input, %xs, %zero) {{axis = 1 : si64}} : ({result}, tensor<f32>, tensor<{element}>) -> tensor<2x2x3xf32>
    %rdq = "xir.dequantize_linear"(%right, %ws, %zero) {{axis = 1 : si64}} : (tensor<2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<2x3xf32>
    %sum = "xir.add"({arguments}) {{ResultNames = [["sequence_add"]]}} : ({operand_types}) -> tensor<2x2x3xf32>
    %quantized = "xir.quantize_linear"(%sum, %ys, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_sequence"]]}} : (tensor<2x2x3xf32>, tensor<f32>, tensor<{element}>) -> {result}
    return {returns} : {return_types}''')

    def test_quantized_sequence_add(self):
        for element in ("ui8", "i8", "ui16", "i16"):
            for reverse in (False, True):
                with self.subTest(element=element, reverse=reverse):
                    output = self.convert(self.quantized_sequence_add(element, reverse), generic=True)
                    self.assertEqual(output.count('"xir.qlinear_eltwise"'), 1)
                    self.assertIn('op_type = "ADD"', output)
                    self.assertIn('ResultNames = [["quantized_sequence"]]', output)
                    self.assertNotIn('"xir.transpose"', output)

    def test_quantized_sequence_add_guards(self):
        text = self.quantized_sequence_add()
        for candidate in (self.quantized_sequence_add(shared=True),
                          text.replace('"xir.add"', '"xir.mul"'),
                          text.replace('"xir.add"', '"xir.sub"'),
                          text.replace('dense<0.007>', 'dense<-0.007>'),
                          text.replace('saturate = 1', 'saturate = 0'),
                          text.replace('axis = 1 : si64}', 'axis = 1 : si64, protected = true}')):
            self.assertNotIn('"xir.qlinear_eltwise"', self.convert(candidate, generic=True))

    def test_quantized_spatial_binary(self):
        for operation in ("add", "mul"):
            for shape in ("1x4x2x3", "1x4x1x1", "1x1x2x3"):
                output = self.convert(self.quantized_spatial_binary(operation, right_shape=shape), generic=True)
                self.assertIn('"xir.qlinear_eltwise"', output)
                self.assertIn(f'op_type = "{operation.upper()}"', output)
                self.assertIn('ResultNames = [["quantized_binary", ["Transpose"', output)
                self.assertIn('ResultNames = [["quantized_binary"]]', output)
                self.assertNotIn('"xir.quantize_linear"', output)

    def quantized_spatial_constant_add(self, element="ui16", reverse=False, shared=False):
        zero = {"ui8": 128, "i8": -12, "ui16": 32768, "i16": -1000}[element]
        text = self.quantized_spatial_binary(element=element, zero=zero, shared=shared)
        text = text.replace(f', %right: tensor<1x4x2x3x{element}>', '', 1)
        values = [[[[zero + channel + row + column - 3 for column in range(3)]
                    for row in range(2)] for channel in range(4)]]
        text = text.replace('%xs =', f'''%right = "xir.const"() {{value = dense<{values}> : tensor<1x4x2x3x{element}>, ResultNames = [["spatial_constant"]]}} : () -> tensor<1x4x2x3x{element}>
    %xs =''', 1)
        if reverse:
            text = text.replace('"xir.add"(%xdq, %rdq)', '"xir.add"(%rdq, %xdq)')
        return text

    def test_quantized_spatial_constant_add(self):
        for element in ("ui8", "i8", "ui16", "i16"):
            for reverse in (False, True):
                output = self.convert(self.quantized_spatial_constant_add(element, reverse), generic=True)
                self.assertEqual(output.count('"xir.qlinear_eltwise"'), 1)
                self.assertIn('op_type = "ADD"', output)
                self.assertNotIn('"xir.add"', output)
        output = self.convert(self.quantized_spatial_constant_add(shared=True), generic=True)
        self.assertNotIn('"xir.qlinear_eltwise"', output)

    def test_quantized_spatial_binary_guards(self):
        for text in (self.quantized_spatial_binary(shared=True),
                     self.quantized_spatial_binary(protected=", xmc.no_fold = true"),
                     self.quantized_spatial_binary().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_spatial_binary().replace('dense<0.007>', 'dense<-0.007>'),
                     self.quantized_spatial_binary().replace('axis = 1 : si64}', 'axis = 1 : si64, xmc.no_fold = true}')):
            self.assertNotIn('"xir.qlinear_eltwise"', self.convert(text, generic=True))
        text = self.quantized_spatial_binary().replace('"xir.add"(%xdq, %rdq)', '"xir.add"(%rdq, %rdq)')
        self.assertNotIn('"xir.qlinear_eltwise"', self.convert(text, generic=True))

    def test_quantized_spatial_binary_division_anchor(self):
        output = self.convert(self.quantized_spatial_binary(through_division=True), generic=True)
        self.assertIn('"xir.qlinear_eltwise"', output)
        self.assertIn('"xir.div"', output)
        self.assertIn('"xir.quantize_linear"', output)

    def quantized_channel_multiply(self, operation="mul", element="ui16", zero=31000,
                                   right_shape="1x4x1x1"):
        text = self.quantized_spatial_binary(operation, element, zero, right_shape)
        text = text.replace(f', %right: tensor<{right_shape}x{element}>', '')
        return text.replace('%xs =', f'''%right = "xir.const"() {{value = dense<{zero + 1}> : tensor<{right_shape}x{element}>}} : () -> tensor<{right_shape}x{element}>
    %xs =''', 1)

    def test_quantized_channel_multiply(self):
        for element, zero in (("ui8", 129), ("i8", -17),
                              ("ui16", 31000), ("i16", -1024)):
            for operation in ("add", "mul"):
                output = self.convert(self.quantized_channel_multiply(operation, element, zero), generic=True)
                self.assertIn('"xir.qlinear_eltwise"', output)
                self.assertIn('ResultNames = [["quantized_binary", ["Transpose"', output)
                self.assertNotIn('"xir.quantize_linear"', output)

    def test_quantized_channel_multiply_guards(self):
        for text in (self.quantized_channel_multiply(right_shape="1x4x2x3"),
                     self.quantized_channel_multiply().replace('saturate = 1', 'saturate = 0')):
            self.assertNotIn('"xir.qlinear_eltwise"', self.convert(text, generic=True))

    def test_quantized_spatial_binary_requantization_anchor(self):
        text = self.quantized_spatial_binary().replace('%binary =', '''
    %requant = "xir.quantize_linear"(%xdq, %ys, %zero) {axis = 1 : si64, saturate = 1 : si64, ResultNames = [["intermediate_q"]]} : (tensor<1x4x2x3xf32>, tensor<f32>, tensor<ui16>) -> tensor<1x4x2x3xui16>
    %decoded = "xir.dequantize_linear"(%requant, %ys, %zero) {axis = 1 : si64} : (tensor<1x4x2x3xui16>, tensor<f32>, tensor<ui16>) -> tensor<1x4x2x3xf32>
    %binary =''', 1).replace('"xir.add"(%xdq, %rdq)', '"xir.add"(%decoded, %rdq)')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.qlinear_eltwise"', output)
        self.assertIn('"xir.quantize_linear"', output)
        self.assertIn('ResultNames = [["intermediate_q"]]', output)

    def test_quantized_spatial_subtract(self):
        for shape in ("1x4x2x3", "1x4x1x1", "1x1x2x3"):
            output = self.convert(self.quantized_spatial_binary("sub", right_shape=shape), generic=True)
            self.assertEqual(output.count('op_type = "SUB"'), 1)
            self.assertNotIn('"xir.quantize_linear"', output)
            self.assertIn('ResultNames = [["quantized_binary"]]', output)

    def test_quantized_spatial_subtract_guards(self):
        for text in (self.quantized_spatial_binary("sub", shared=True),
                     self.quantized_spatial_binary("sub", protected=", protected = true"),
                     self.quantized_spatial_binary("sub").replace('axis = 1 : si64}', 'axis = 1 : si64, protected = true}')):
            output = self.convert(text, generic=True)
            self.assertNotIn('op_type = "SUB"', output)
            self.assertIn('"xir.sub"', output)

    def test_quantized_spatial_channel_rank_promotion(self):
        for operation in ("add", "mul", "sub"):
            text = self.quantized_channel_multiply(operation=operation, right_shape="4x1x1")
            output = self.convert(text, generic=True)
            self.assertIn(f'op_type = "{operation.upper()}"', output)
            self.assertIn('tensor<1x4x1x1xui16>', output)
            self.assertNotIn('"xir.quantize_linear"', output)
        text = self.quantized_spatial_binary("sub", right_shape="4x1x1")
        self.assertNotIn('"xir.qlinear_eltwise"', self.convert(text, generic=True))

    def quantized_constant_division(self, element="ui8", shape="1x3x2x4",
                                    denominator_shape="3x1x1", values="[[[255]], [[249]], [[251]]]",
                                    xs="1.07900012", xz=115, ds="0.229", dz=0,
                                    ys="0.018658448", yz=114, shared=False, protected=""):
        input_type = f"tensor<{shape}x{element}>"
        float_type = f"tensor<{shape}xf32>"
        prefix = denominator_shape + "x" if denominator_shape else ""
        denominator_type = f"tensor<{prefix}{element}>"
        denominator_float = f"tensor<{prefix}f32>"
        result = f"({input_type}, {float_type})" if shared else input_type
        returns = f"%quantized, %product : {input_type}, {float_type}" if shared else f"%quantized : {input_type}"
        return module(f"%input: {input_type}", result, f'''
    %xs = "xir.const"() {{value = dense<{xs}> : tensor<f32>}} : () -> tensor<f32>
    %ds = "xir.const"() {{value = dense<{ds}> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<{ys}> : tensor<f32>}} : () -> tensor<f32>
    %xz = "xir.const"() {{value = dense<{xz}> : tensor<{element}>}} : () -> tensor<{element}>
    %dz = "xir.const"() {{value = dense<{dz}> : tensor<{element}>}} : () -> tensor<{element}>
    %yz = "xir.const"() {{value = dense<{yz}> : tensor<{element}>}} : () -> tensor<{element}>
    %denominator = "xir.const"() {{value = dense<{values}> : {denominator_type}, ResultNames = [["denominator"]]}} : () -> {denominator_type}
    %xdq = "xir.dequantize_linear"(%input, %xs, %xz) {{axis = 1 : si64}} : ({input_type}, tensor<f32>, tensor<{element}>) -> {float_type}
    %ddq = "xir.dequantize_linear"(%denominator, %ds, %dz) {{axis = 0 : si64}} : ({denominator_type}, tensor<f32>, tensor<{element}>) -> {denominator_float}
    %inverse = "xir.reciprocal"(%ddq) {{}} : ({denominator_float}) -> {denominator_float}
    %product = "xir.mul"(%xdq, %inverse) {{ResultNames = [["float_product"]]{protected}}} : ({float_type}, {denominator_float}) -> {float_type}
    %quantized = "xir.quantize_linear"(%product, %ys, %yz) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_product"]]}} : ({float_type}, tensor<f32>, tensor<{element}>) -> {input_type}
    return {returns}''')

    def test_quantized_constant_division(self):
        output = self.convert(self.quantized_constant_division(), generic=True)
        self.assertIn('op_type = "DIV"', output)
        self.assertNotIn('"xir.reciprocal"', output)
        self.assertNotIn('"float_product"', output)
        self.assertIn('ResultNames = [["quantized_product"]]', output)
        self.assertIn('["Reshape", [3, 1, 1], [1, 3, 1, 1]]', output)

    def test_quantized_constant_division_guards(self):
        for options in ({"shared": True}, {"protected": ", xmc.no_fold = true"},
                        {"protected": ", unsupported = true"}, {"xs": "-0.1"},
                        {"ys": "0.0"}, {"ds": "1.0e38"},
                        {"values": "[[[0]], [[249]], [[251]]]"},
                        {"shape": "3x2x4"}):
            with self.subTest(options=options):
                output = self.convert(self.quantized_constant_division(**options), generic=True)
                self.assertNotIn('op_type = "DIV"', output)
                self.assertIn('"xir.reciprocal"', output)
        for text in (
            self.quantized_constant_division().replace('saturate = 1', 'saturate = 0'),
            self.quantized_constant_division().replace('axis = 1 : si64}', 'axis = 1 : si64, xmc.no_fold = true}'),
        ):
            self.assertNotIn('op_type = "DIV"', self.convert(text, generic=True))

    def test_source_division_preserves_exact_quantized_rewrite(self):
        location = (' loc(fused<{hip.xir_export.origin = 7 : i64, '
                    'hip.xir_export.source_operation = "onnx.Div", '
                    'hip.xir_export.source_type = tensor<1x3x2x4xf32>}>'
                    '["original_division"])')
        source = self.quantized_constant_division()
        source = "\n".join(line + location if '"xir.reciprocal"' in line or
                           '"xir.mul"' in line else line for line in source.splitlines())
        output = self.convert(source, generic=True)
        self.assertIn('op_type = "DIV"', output)
        self.assertNotIn('"xir.div"', output)
        self.assertNotIn('"xir.reciprocal"', output)
        self.assertIn('ResultNames = [["quantized_product"]]', output)

    def test_quantized_rank_three_scalar_division(self):
        text = self.quantized_constant_division(
            shape="8x3x2", denominator_shape="", values="3",
            xs="0.0625", xz=17, ds="0.125", dz=0, ys="0.25", yz=19)
        output = self.convert(text, generic=True)
        self.assertIn('op_type = "DIV"', output)
        self.assertNotIn('"xir.reciprocal"', output)
        self.assertNotIn('"xir.transpose"', output)
        self.assertNotIn('"xir.reshape"', output)
        self.assertNotIn('"float_product"', output)
        self.assertIn('ResultNames = [["quantized_product"]]', output)
        self.assertIn('-> tensor<8x3x2xui8>', output)

    def test_quantized_rank_three_scalar_division_guards(self):
        for options in ({"shape": "3x2"}, {"shape": "1x1x3x2x4"},
                        {"shape": "3x2x4", "shared": True},
                        {"shape": "3x2x4", "protected": ", xmc.no_fold = true"}):
            config = dict(denominator_shape="", values="3", xs="0.0625", xz=17,
                          ds="0.125", dz=0, ys="0.25", yz=19)
            config.update(options)
            with self.subTest(options=options):
                output = self.convert(self.quantized_constant_division(**config), generic=True)
                self.assertNotIn('op_type = "DIV"', output)
                self.assertIn('"xir.reciprocal"', output)

    def test_quantized_constant_division_rounding_mismatch(self):
        text = self.quantized_constant_division(element="ui16", denominator_shape="", values="65535",
            xs="0.00389105198", xz=0, ds="0.00778210117", dz=32768,
            ys="1.52590274e-5", yz=0)
        output = self.convert(text, generic=True)
        self.assertNotIn('op_type = "DIV"', output)
        self.assertIn('"xir.qlinear_conv2d"', output)
        self.assertNotIn('"xir.reciprocal"', output)

    def reciprocal_pointwise(self, element="ui16", spatial=False, broadcast=True,
                             shared=False, **parameters):
        zero = {"ui8": 128, "i8": -12, "ui16": 31000, "i16": -1000}[element]
        config = dict(element=element, shape="1x3x2x4" if spatial else "1x5x1" if broadcast else "1x5x3",
                      denominator_shape="1x3x1x1" if spatial else "3",
                      values="[[[[31]], [[47]], [[79]]]]" if spatial else "[31, 47, 79]",
                      xs="0.007", xz=zero, ds="0.017", dz=12, ys="0.003", yz=zero,
                      shared=shared)
        config.update(parameters)
        text = self.quantized_constant_division(**config)
        if not spatial and broadcast:
            input_type = f"tensor<1x5x1x{element}>"
            result_type = f"tensor<1x5x3x{element}>"
            text = text.replace("-> " + input_type + " {", "-> " + result_type + " {", 1)
            text = text.replace(f"-> ({input_type}, tensor<1x5x1xf32>) {{", f"-> ({result_type}, tensor<1x5x3xf32>) {{", 1)
            lines = []
            for line in text.splitlines():
                if line.strip().startswith('%product ='):
                    line = line.replace('-> tensor<1x5x1xf32>', '-> tensor<1x5x3xf32>')
                elif line.strip().startswith(('%quantized =', 'return ')):
                    line = line.replace('tensor<1x5x1xf32>', 'tensor<1x5x3xf32>').replace(input_type, result_type)
                lines.append(line)
            text = '\n'.join(lines)
        return text

    def test_reciprocal_pointwise_channel_broadcast(self):
        for element in ("ui8", "i8", "ui16", "i16"):
            output = self.convert(self.reciprocal_pointwise(element=element), generic=True)
            self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
            self.assertNotIn('"xir.reciprocal"', output)
            self.assertNotIn('op_type = "DIV"', output)
            self.assertIn('ResultNames = [["quantized_product"]]', output)
            self.assertIn('kernel = [1, 1]', output)
            self.assertIn('dense<1> : tensor<3x1x1x1xi8>', output)

    def test_reciprocal_pointwise_singleton_vector(self):
        text = self.quantized_constant_division(shape="3x2x4", denominator_shape="1", values="[3]",
            xs="0.0625", xz=17, ds="0.125", dz=0, ys="0.25", yz=19)
        output = self.convert(text, generic=True)
        self.assertIn('"xir.qlinear_conv2d"', output)
        self.assertNotIn('op_type = "DIV"', output)

    def test_reciprocal_pointwise_guards(self):
        for options in (dict(shared=True), dict(protected=", protected = true"),
                        dict(values="[12, 47, 79]"), dict(values="[0, 47, 79]"),
                        dict(ds="-0.017"), dict(xs="1.0e38"), dict(ys="0.0")):
            with self.subTest(options=options):
                output = self.convert(self.reciprocal_pointwise(**options), generic=True)
                self.assertIn('"xir.reciprocal"', output)
                self.assertNotIn('"xir.qlinear_conv2d"', output)

    def test_quantized_constant_division_reverse_operands(self):
        text = self.quantized_constant_division().replace(
            '"xir.mul"(%xdq, %inverse)', '"xir.mul"(%inverse, %xdq)').replace(
            '(tensor<1x3x2x4xf32>, tensor<3x1x1xf32>) -> tensor<1x3x2x4xf32>',
            '(tensor<3x1x1xf32>, tensor<1x3x2x4xf32>) -> tensor<1x3x2x4xf32>')
        self.assertIn('op_type = "DIV"', self.convert(text, generic=True))

    def test_quantized_constant_division_shared_reciprocal(self):
        text = self.quantized_constant_division().replace(
            '-> tensor<1x3x2x4xui8> {', '-> (tensor<1x3x2x4xui8>, tensor<3x1x1xf32>) {').replace(
            'return %quantized : tensor<1x3x2x4xui8>',
            'return %quantized, %inverse : tensor<1x3x2x4xui8>, tensor<3x1x1xf32>')
        output = self.convert(text, generic=True)
        self.assertIn('op_type = "DIV"', output)
        self.assertIn('"xir.reciprocal"', output)

    def quantized_batched_matmul(self, shared=False, protected=""):
        result_type = "(tensor<2x3x2xui16>, tensor<2x3x2xf32>)" if shared else "tensor<2x3x2xui16>"
        returns = "%quantized, %matrix" if shared else "%quantized"
        return_types = "tensor<2x3x2xui16>, tensor<2x3x2xf32>" if shared else "tensor<2x3x2xui16>"
        return module("%input: tensor<2x3x4xui16>", result_type, f'''
    %weight = "xir.const"() {{value = dense<[[4, 21], [3, 71], [97, 127], [210, 255]]> : tensor<4x2xui8>}} : () -> tensor<4x2xui8>
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %ws = "xir.const"() {{value = dense<0.013> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<0.003> : tensor<f32>}} : () -> tensor<f32>
    %xz = "xir.const"() {{value = dense<31000> : tensor<ui16>}} : () -> tensor<ui16>
    %wz = "xir.const"() {{value = dense<127> : tensor<ui8>}} : () -> tensor<ui8>
    %xdq = "xir.dequantize_linear"(%input, %xs, %xz) {{axis = 1 : si64}} : (tensor<2x3x4xui16>, tensor<f32>, tensor<ui16>) -> tensor<2x3x4xf32>
    %wdq = "xir.dequantize_linear"(%weight, %ws, %wz) {{axis = 1 : si64}} : (tensor<4x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<4x2xf32>
    %matrix = "xir.matmul"(%xdq, %wdq) {{transpose_a = false, transpose_b = false, ResultNames = [["float_matrix"]]{protected}}} : (tensor<2x3x4xf32>, tensor<4x2xf32>) -> tensor<2x3x2xf32>
    %quantized = "xir.quantize_linear"(%matrix, %ys, %xz) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_matrix"]]}} : (tensor<2x3x2xf32>, tensor<f32>, tensor<ui16>) -> tensor<2x3x2xui16>
    return {returns} : {return_types}''')

    def test_quantized_batched_matmul(self):
        output = self.convert(self.quantized_batched_matmul(), generic=True)
        self.assertIn('"xir.qlinear_matmul"', output)
        self.assertIn('ResultNames = [["quantized_matrix"]]', output)
        self.assertIn('w_zero_point = [127 : i32]', output)
        self.assertNotIn('"xir.quantize_linear"', output)

    def test_quantized_batched_matmul_guards(self):
        for text in (self.quantized_batched_matmul(shared=True),
                     self.quantized_batched_matmul(protected=", xmc.no_fold = true"),
                     self.quantized_batched_matmul().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_batched_matmul().replace('dense<0.013>', 'dense<-0.013>'),
                     self.quantized_batched_matmul().replace('axis = 1 : si64}', 'axis = 1 : si64, xmc.no_fold = true}')):
            self.assertNotIn('"xir.qlinear_matmul"', self.convert(text, generic=True))

    def quantized_dynamic_batched_matmul(self, shared=False, protected=""):
        text = self.quantized_batched_matmul(shared=shared, protected=protected)
        text = re.sub(r'^    %weight = "xir.const".*\n', '', text, flags=re.MULTILINE)
        text = text.replace('%input: tensor<2x3x4xui16>',
                            '%input: tensor<2x3x4xui16>, %weight: tensor<2x4x2xui8>')
        return text.replace('tensor<4x2xui8>', 'tensor<2x4x2xui8>').replace(
            'tensor<4x2xf32>', 'tensor<2x4x2xf32>')

    def test_quantized_dynamic_batched_matmul(self):
        output = self.convert(self.quantized_dynamic_batched_matmul(), generic=True)
        self.assertIn('"xir.qlinear_matmul"', output)
        self.assertIn('ResultNames = [["quantized_matrix"]]', output)
        self.assertIn('w_zero_point = [127 : i32]', output)
        self.assertNotIn('"xir.quantize_linear"', output)
        self.assertNotIn('"float_matrix"', output)
        self.assertIn('(tensor<2x3x4xui16>, tensor<2x4x2xui8>) -> tensor<2x3x2xui16>', output)

    def test_quantized_dynamic_batched_matmul_guards(self):
        text = self.quantized_dynamic_batched_matmul()
        for candidate in (self.quantized_dynamic_batched_matmul(shared=True),
                          self.quantized_dynamic_batched_matmul(protected=", xmc.no_fold = true"),
                          text.replace('saturate = 1', 'saturate = 0'),
                          text.replace('dense<0.013>', 'dense<-0.013>'),
                          text.replace('axis = 1 : si64}', 'axis = 1 : si64, xmc.no_fold = true}'),
                          text.replace('tensor<2x4x2x', 'tensor<1x4x2x'),
                          text.replace('tensor<2x4x2x', 'tensor<4x2x')):
            with self.subTest(candidate=candidate):
                self.assertNotIn('"xir.qlinear_matmul"', self.convert(candidate, generic=True))

    def quantized_rank4_matmul(self, shared=False, protected=""):
        text = self.quantized_dynamic_batched_matmul(shared=shared, protected=protected)
        return text.replace("tensor<2x3x4x", "tensor<3x2x3x4x").replace("tensor<2x4x2x", "tensor<3x2x4x2x").replace("tensor<2x3x2x", "tensor<3x2x3x2x")

    def test_quantized_rank4_matmul(self):
        output = self.convert(self.quantized_rank4_matmul(), generic=True)
        self.assertIn('"xir.qlinear_matmul"', output)
        self.assertIn('(tensor<3x2x3x4xui16>, tensor<3x2x4x2xui8>) -> tensor<3x2x3x2xui16>', output)
        self.assertIn('ResultNames = [["quantized_matrix"]]', output)

    def test_quantized_rank4_matmul_guards(self):
        text = self.quantized_rank4_matmul()
        for candidate in (self.quantized_rank4_matmul(shared=True),
                          self.quantized_rank4_matmul(protected=", xmc.no_fold = true"),
                          text.replace('tensor<3x2x4x2x', 'tensor<1x2x4x2x'),
                          text.replace('tensor<3x2x4x2x', 'tensor<3x1x4x2x'),
                          text.replace('tensor<3x2x4x2x', 'tensor<2x4x2x'),
                          text.replace('transpose_a = false', 'transpose_a = true')):
            with self.subTest(candidate=candidate):
                self.assertNotIn('"xir.qlinear_matmul"', self.convert(candidate, generic=True))

    def quantized_rank4_scaled_matmul(self):
        text = self.quantized_rank4_matmul()
        text = text.replace('%matrix = "xir.matmul"(%xdq, %wdq)', '''%factor = "xir.const"() {value = dense<1> : tensor<1xui8>} : () -> tensor<1xui8>
    %factor_dq = "xir.dequantize_linear"(%factor, %ws, %wz) {axis = 1 : si64} : (tensor<1xui8>, tensor<f32>, tensor<ui8>) -> tensor<1xf32>
    %scaled_float = "xir.mul"(%wdq, %factor_dq) : (tensor<3x2x4x2xf32>, tensor<1xf32>) -> tensor<3x2x4x2xf32>
    %scaled_codes = "xir.quantize_linear"(%scaled_float, %ws, %wz) {axis = 1 : si64, saturate = 1 : si64} : (tensor<3x2x4x2xf32>, tensor<f32>, tensor<ui8>) -> tensor<3x2x4x2xui8>
    %scaled = "xir.dequantize_linear"(%scaled_codes, %ws, %wz) {axis = 1 : si64} : (tensor<3x2x4x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<3x2x4x2xf32>
    %matrix = "xir.matmul"(%xdq, %scaled)''')
        return text

    def test_quantized_rank4_scaled_matmul_guard(self):
        output = self.convert(self.quantized_rank4_scaled_matmul(), generic=True)
        self.assertNotIn('"xir.qlinear_matmul"', output)
        self.assertIn('"xir.mul"', output)

    def test_quantized_rank4_unit_scale_matmul(self):
        text = self.quantized_rank4_scaled_matmul().replace('dense<1> : tensor<1xui8>', 'dense<128> : tensor<1xui8>')
        text = text.replace('%factor_dq =', '%unit_scale = "xir.const"() {value = dense<1.0> : tensor<f32>} : () -> tensor<f32>\n    %factor_dq =')
        text = text.replace('"xir.dequantize_linear"(%factor, %ws, %wz)', '"xir.dequantize_linear"(%factor, %unit_scale, %wz)')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.qlinear_matmul"', output)

    def test_quantized_rank4_masked_scaled_matmul_guard(self):
        text = self.quantized_rank4_scaled_matmul().replace('%matrix = "xir.matmul"(%xdq, %scaled)', '''%mask = "xir.const"() {value = dense<0.0> : tensor<f32>} : () -> tensor<f32>
    %masked_float = "xir.add"(%scaled, %mask) : (tensor<3x2x4x2xf32>, tensor<f32>) -> tensor<3x2x4x2xf32>
    %masked_codes = "xir.quantize_linear"(%masked_float, %ws, %wz) {axis = 1 : si64, saturate = 1 : si64} : (tensor<3x2x4x2xf32>, tensor<f32>, tensor<ui8>) -> tensor<3x2x4x2xui8>
    %masked = "xir.dequantize_linear"(%masked_codes, %ws, %wz) {axis = 1 : si64} : (tensor<3x2x4x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<3x2x4x2xf32>
    %matrix = "xir.matmul"(%xdq, %masked)''')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.qlinear_matmul"', output)
        self.assertIn('"xir.mul"', output)

    def reciprocal_multiply(self, denominator="2.0", shared=False, protected=""):
        result_type = "(tensor<2x4xui16>, tensor<2x4xf32>)" if shared else "tensor<2x4xui16>"
        returns = "%quantized, %product" if shared else "%quantized"
        return_types = "tensor<2x4xui16>, tensor<2x4xf32>" if shared else "tensor<2x4xui16>"
        return module("%input: tensor<2x4xui16>", result_type, f'''
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %ds = "xir.const"() {{value = dense<{denominator}> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<0.003> : tensor<f32>}} : () -> tensor<f32>
    %xz = "xir.const"() {{value = dense<31000> : tensor<ui16>}} : () -> tensor<ui16>
    %dz = "xir.const"() {{value = dense<1> : tensor<ui16>}} : () -> tensor<ui16>
    %yz = "xir.const"() {{value = dense<29000> : tensor<ui16>}} : () -> tensor<ui16>
    %denominator = "xir.const"() {{value = dense<2> : tensor<ui16>}} : () -> tensor<ui16>
    %xdq = "xir.dequantize_linear"(%input, %xs, %xz) {{axis = 1 : si64}} : (tensor<2x4xui16>, tensor<f32>, tensor<ui16>) -> tensor<2x4xf32>
    %ddq = "xir.dequantize_linear"(%denominator, %ds, %dz) {{axis = 0 : si64}} : (tensor<ui16>, tensor<f32>, tensor<ui16>) -> tensor<f32>
    %inverse = "xir.reciprocal"(%ddq) {{}} : (tensor<f32>) -> tensor<f32>
    %product = "xir.mul"(%xdq, %inverse) {{ResultNames = [["product"]]{protected}}} : (tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>
    %quantized = "xir.quantize_linear"(%product, %ys, %yz) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_product"]]}} : (tensor<2x4xf32>, tensor<f32>, tensor<ui16>) -> tensor<2x4xui16>
    return {returns} : {return_types}''')

    def test_power_of_two_reciprocal_multiply(self):
        for denominator in ("1.0", "2.0", "0.5", "128.0"):
            for reverse in (False, True):
                text = self.reciprocal_multiply(denominator)
                if reverse:
                    text = text.replace('"xir.mul"(%xdq, %inverse)', '"xir.mul"(%inverse, %xdq)').replace(
                        '(tensor<2x4xf32>, tensor<f32>) -> tensor<2x4xf32>',
                        '(tensor<f32>, tensor<2x4xf32>) -> tensor<2x4xf32>')
                output = self.convert(text, generic=True)
                self.assertIn('"xir.div"', output)
                self.assertIn('ResultNames = [["product"]]', output)
                self.assertNotIn('"xir.mul"', output)

    def test_power_of_two_reciprocal_multiply_guards(self):
        for text in (self.reciprocal_multiply("3.0"),
                     self.reciprocal_multiply("0.0"),
                     self.reciprocal_multiply("-2.0"),
                     self.reciprocal_multiply("1.0e-40"),
                     self.reciprocal_multiply(shared=True),
                     self.reciprocal_multiply(protected=", xmc.no_fold = true"),
                     self.reciprocal_multiply().replace('saturate = 1', 'saturate = 0'),
                     self.reciprocal_multiply().replace('axis = 0 : si64}', 'axis = 0 : si64, xmc.no_fold = true}')):
            self.assertNotIn('"xir.div"', self.convert(text, generic=True))

    def quantized_layer_norm(self, shared=False, protected="", bias_type="i32"):
        result = "(tensor<2x3x4xui16>, tensor<2x3x4xf32>)" if shared else "tensor<2x3x4xui16>"
        return_value = "%quantized, %norm" if shared else "%quantized"
        return_type = "tensor<2x3x4xui16>, tensor<2x3x4xf32>" if shared else "tensor<2x3x4xui16>"
        return module("%input: tensor<2x3x4xui16>", result, f'''
    %weight = "xir.const"() {{value = dense<[8, 17, 29, 31]> : tensor<4xui8>}} : () -> tensor<4xui8>
    %bias = "xir.const"() {{value = dense<[-130, 11, 74, 210]> : tensor<4x{bias_type}>}} : () -> tensor<4x{bias_type}>
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %ws = "xir.const"() {{value = dense<0.125> : tensor<f32>}} : () -> tensor<f32>
    %bs = "xir.const"() {{value = dense<0.001> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<0.003> : tensor<f32>}} : () -> tensor<f32>
    %xz = "xir.const"() {{value = dense<31000> : tensor<ui16>}} : () -> tensor<ui16>
    %wz = "xir.const"() {{value = dense<17> : tensor<ui8>}} : () -> tensor<ui8>
    %bz = "xir.const"() {{value = dense<3> : tensor<{bias_type}>}} : () -> tensor<{bias_type}>
    %yz = "xir.const"() {{value = dense<29000> : tensor<ui16>}} : () -> tensor<ui16>
    %xdq = "xir.dequantize_linear"(%input, %xs, %xz) {{axis = 1 : si64}} : (tensor<2x3x4xui16>, tensor<f32>, tensor<ui16>) -> tensor<2x3x4xf32>
    %wdq = "xir.dequantize_linear"(%weight, %ws, %wz) {{axis = 0 : si64}} : (tensor<4xui8>, tensor<f32>, tensor<ui8>) -> tensor<4xf32>
    %bdq = "xir.dequantize_linear"(%bias, %bs, %bz) {{axis = 0 : si64}} : (tensor<4x{bias_type}>, tensor<f32>, tensor<{bias_type}>) -> tensor<4xf32>
    %norm = "xir.layernorm"(%xdq, %wdq, %bdq) {{axis = 2 : i32, epsilon = 0.00001 : f32, ResultNames = [["float_norm"]]{protected}}} : (tensor<2x3x4xf32>, tensor<4xf32>, tensor<4xf32>) -> tensor<2x3x4xf32>
    %quantized = "xir.quantize_linear"(%norm, %ys, %yz) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_norm"]]}} : (tensor<2x3x4xf32>, tensor<f32>, tensor<ui16>) -> tensor<2x3x4xui16>
    return {return_value} : {return_type}''')

    def test_int32_biased_layer_norm(self):
        output = self.convert(self.quantized_layer_norm(), generic=True)
        self.assertIn('"xir.qlinear_layernorm"', output)
        self.assertIn('b_zero_point = [3 : i32]', output)
        self.assertIn('ResultNames = [["quantized_norm"]]', output)
        self.assertNotIn('"xir.quantize_linear"', output)

    def test_int32_biased_layer_norm_guards(self):
        for text in (self.quantized_layer_norm(shared=True),
                     self.quantized_layer_norm(protected=", xmc.no_fold = true"),
                     self.quantized_layer_norm(bias_type="i16"),
                     self.quantized_layer_norm().replace('tensor<f32>', 'tensor<4xf32>'),
                     self.quantized_layer_norm().replace('tensor<4xf32>', 'tensor<4xbf16>'),
                     self.quantized_layer_norm().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_layer_norm().replace('dense<0.007>', 'dense<-0.007>')):
            with self.subTest(text=text):
                self.assertNotIn('"xir.qlinear_layernorm"', self.convert(text, generic=True))

    def quantized_scalar_gather(self, shared=False, output_scale="0.007"):
        text = self.gather(shape="3x4", index_shape="", result="4", values="-1")
        text = text.replace('%input: tensor<3x4xf32>', '%input: tensor<3x4xui16>')
        text = text.replace('%init = tensor.empty()', '''%scale = "xir.const"() {value = dense<0.007> : tensor<f32>} : () -> tensor<f32>
    %zero = "xir.const"() {value = dense<31000> : tensor<ui16>} : () -> tensor<ui16>
    %dq = "xir.dequantize_linear"(%input, %scale, %zero) {axis = 1 : si64} : (tensor<3x4xui16>, tensor<f32>, tensor<ui16>) -> tensor<3x4xf32>
    %init = tensor.empty()''').replace('ins(%input, %indices', 'ins(%dq, %indices')
        text = text.replace('return %result : tensor<4xf32>', f'''%output_scale = "xir.const"() {{value = dense<{output_scale}> : tensor<f32>}} : () -> tensor<f32>
    %q = "xir.quantize_linear"(%result, %output_scale, %zero) {{axis = 0 : si64, saturate = 1 : si64, ResultNames = [["quantized_gather"]]}} : (tensor<4xf32>, tensor<f32>, tensor<ui16>) -> tensor<4xui16>
    return %q{", %result" if shared else ""} : tensor<4xui16>{", tensor<4xf32>" if shared else ""}''')
        text = text.replace(') -> tensor<4xf32> {', ') -> (tensor<4xui16>, tensor<4xf32>) {' if shared else ') -> tensor<4xui16> {')
        return text

    def test_quantized_scalar_gather(self):
        output = self.convert(self.quantized_scalar_gather(), generic=True)
        self.assertNotIn('"xir.quantize_linear"', output)
        self.assertRegex(output, r'"xir.strided_slice".*-> tensor<1x4xui16>')
        self.assertIn('ResultNames = [["quantized_gather"]]', output)
        self.assertIn('["Reshape", [4], [1, 4]]', output)

    def test_quantized_scalar_gather_guards(self):
        for text in (self.quantized_scalar_gather(shared=True),
                     self.quantized_scalar_gather(output_scale="0.03"),
                     self.quantized_scalar_gather().replace('axis = 1 : si64}', 'axis = 1 : si64, xmc.no_fold = true}'),
                     self.quantized_scalar_gather().replace('saturate = 1 : si64,', 'saturate = 1 : si64, xmc.no_fold = true,')):
            self.assertIn('"xir.quantize_linear"', self.convert(text, generic=True))

    def gather(self, elements=False, shape="3x4", index_shape="2", result="2x4",
               axis=0, index_type="i64", values=None, element="f32", extra=""):
        data_type = f"tensor<{shape}x{element}>"
        indices_type = f"tensor<{index_shape + 'x' if index_shape else ''}{index_type}>"
        result_type = f"tensor<{result + 'x' if result else ''}{element}>"
        arguments = f"%input: {data_type}"
        constant = ""
        if values is None:
            arguments += f", %indices: {indices_type}"
        else:
            constant = f'%indices = hip.constant {{value = dense<{values}> : {indices_type}}} : {indices_type}'
        operation = "gather_elements" if elements else "gather"
        return module(arguments, result_type, f'''
    {constant}
    %init = tensor.empty() : {result_type}
    %result = hip.{operation}(%ctx) ins(%input, %indices : {data_type}, {indices_type}) outs(%init : {result_type}) {{axis = {axis} : i64, ResultNames = [["gather_output"]]{extra}}} : {result_type}
    return %result : {result_type}''')

    def test_gather(self):
        for index_type in ("i32", "i64"):
            for values in (None, "[0, -1]"):
                with self.subTest(index_type=index_type, values=values):
                    output = self.convert(self.gather(index_type=index_type, values=values), generic=True)
                    self.assertIn('"xir.gather"', output)
                    self.assertIn('axis = 0 : i32', output)
                    self.assertNotIn('scalar_index = true', output)
                    self.assertIn('ResultNames = [["gather_output"]]', output)
                    self.assertIn(f'tensor<2x{index_type}>', output)

    def test_gather_scalar(self):
        for shape, axis, result in (("3x4", 0, "4"), ("3x4", -1, "3"), ("4", -1, "")):
            with self.subTest(shape=shape, axis=axis):
                output = self.convert(self.gather(shape=shape, axis=axis, index_shape="", result=result, values="-1"), generic=True)
                self.assertIn('"xir.strided_slice"', output)
                self.assertIn('"xir.reshape"', output)
                self.assertIn('"Reshape"', output)
                self.assertNotIn('"xir.gather"', output)

    def test_gather_dynamic_scalar(self):
        output = self.convert(self.gather(index_shape="", result="4"), generic=True)
        self.assertIn('scalar_index = true', output)
        self.assertIn('"xir.gather"', output)

    def test_gather_multidimensional_indices(self):
        output = self.convert(self.gather(shape="2x3x4", index_shape="2x2", result="2x2x2x4", axis=-2), generic=True)
        self.assertIn('axis = 1 : i32', output)

    def test_gather_elements(self):
        for index_type in ("i32",):
            output = self.convert(self.gather(elements=True, index_shape="2x5", result="2x5", axis=-1, index_type=index_type), generic=True)
            self.assertIn('"xir.gather_elements"', output)
            self.assertIn('axis = 1 : si64', output)

    def test_gather_invalid_preserved(self):
        for arguments in (dict(axis=2), dict(axis=-3), dict(result="2x3"),
                          dict(index_type="ui32"), dict(index_type="i16"),
                          dict(values="[0, 3]"), dict(values="[-4, 0]"),
                          dict(extra=", xmc.no_fold = true"),
                          dict(elements=True, index_shape="2x5", result="2x5", axis=-1, index_type="i64"),
                          dict(elements=True),
                          dict(elements=True, index_shape="4x2", result="4x2", axis=1)):
            with self.subTest(arguments=arguments):
                name = '"hip.gather_elements"' if arguments.get('elements') else '"hip.gather"'
                self.preserve(self.gather(**arguments), name)

    def quantized_zero_pad(self, element="ui8", zero=129, scale="0.0815773606",
                           output_scale=None, output_zero=None, fill="0.0",
                           mode="constant", shared="", protected="",
                           protected_owner="pad"):
        output_scale = scale if output_scale is None else output_scale
        output_zero = zero if output_zero is None else output_zero
        result_type = f"tensor<1x4x2x4x{element}>"
        returns = "%quantized"
        return_types = result_type
        if shared:
            returns += ", %dq" if shared == "input" else ", %pad"
            return_types += ", tensor<1x4x2x3xf32>" if shared == "input" else ", tensor<1x4x2x4xf32>"
            result_type = f"({return_types})"
        attrs = {owner: protected if owner == protected_owner else ""
                 for owner in ("pad", "quantize", "dequantize")}
        return module(f"%input: tensor<1x4x2x3x{element}>", result_type, f'''
    %scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %output_scale = "xir.const"() {{value = dense<{output_scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %output_zero = "xir.const"() {{value = dense<{output_zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %dq = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64, ResultNames = [["pad_input"]]{attrs["dequantize"]}}} : (tensor<1x4x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3xf32>
    %pad = "xir.pad"(%dq) {{mode = "{mode}", constant_values = [{fill} : f32], paddings = [0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 1 : i32], ResultNames = [["float_pad"]]{attrs["pad"]}}} : (tensor<1x4x2x3xf32>) -> tensor<1x4x2x4xf32>
    %quantized = "xir.quantize_linear"(%pad, %output_scale, %output_zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_pad"]]{attrs["quantize"]}}} : (tensor<1x4x2x4xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x4x{element}>
    return {returns} : {return_types}''')

    def test_quantized_zero_pad(self):
        for element, zero in (("ui8", 129), ("i8", -17)):
            with self.subTest(element=element):
                output = self.convert(self.quantized_zero_pad(element=element, zero=zero), generic=True)
                self.assertIn('"xir.qlinear_pad"', output)
                self.assertIn(f'constant_values_quantized = [{zero} : i32]', output)
                self.assertIn('paddings = [0 : i32, 0 : i32, 0 : i32, 0 : i32, 0 : i32, 1 : i32, 0 : i32, 0 : i32]', output)
                self.assertRegex(output, rf'"xir.qlinear_pad".*-> tensor<1x2x4x4x{element}>')
                self.assertIn('ResultNames = [["quantized_pad"]]', output)
                self.assertIn('["Transpose", [1, 4, 2, 4], [0, 2, 3, 1], [1, 2, 4, 4]]', output)
                self.assertNotIn('"xir.quantize_linear"', output)

    def test_quantized_zero_pad_shared_input(self):
        output = self.convert(self.quantized_zero_pad(shared="input"), generic=True)
        self.assertIn('"xir.qlinear_pad"', output)
        self.assertIn('"xir.dequantize_linear"', output)

    def test_quantized_zero_pad_shared_output(self):
        output = self.convert(self.quantized_zero_pad(shared="output"), generic=True)
        self.assertNotIn('"xir.qlinear_pad"', output)

    def test_quantized_zero_pad_protected(self):
        for owner in ("pad", "quantize", "dequantize"):
            for attribute in (", xmc.no_fold = true", ", tiling_ifm_shape = [1, 4, 2, 3]",
                              ", tiling_ofm_shape = [1, 4, 2, 4]"):
                with self.subTest(owner=owner, attribute=attribute):
                    output = self.convert(self.quantized_zero_pad(protected=attribute, protected_owner=owner), generic=True)
                    self.assertNotIn('"xir.qlinear_pad"', output)

    def test_quantized_zero_pad_unsupported(self):
        for arguments in (dict(fill="0.5"), dict(mode="reflect"), dict(mode="edge"),
                          dict(output_scale="0.25"), dict(output_zero=128),
                          dict(element="ui16"), dict(scale="0.0"),
                          dict(scale="-0.25"), dict(scale="3.0e38")):
            with self.subTest(arguments=arguments):
                output = self.convert(self.quantized_zero_pad(**arguments), generic=True)
                self.assertNotIn('"xir.qlinear_pad"', output)

    def test_quantized_zero_pad_parameter_guards(self):
        text = self.quantized_zero_pad()
        for candidate in (text.replace('tensor<f32>', 'tensor<4xf32>'),
                          text.replace('saturate = 1', 'saturate = 0'),
                          text.replace('func.func @main_graph(%ctx: !hip.context,',
                                       'func.func @main_graph(%ctx: !hip.context, %runtime_scale: tensor<f32>,').replace(
                                           '(%input, %scale, %zero)', '(%input, %runtime_scale, %zero)')):
            with self.subTest(candidate=candidate):
                self.assertNotIn('"xir.qlinear_pad"', self.convert(candidate, generic=True))

    def layer_norm(self, shape="2x3x4", axis=-1, epsilon="0.00001", stash=1,
                   element="f32", bias=True, width=4, extra=""):
        result_type = f"tensor<{shape}x{element}>"
        parameter_type = f"tensor<{width}x{element}>"
        arguments = f"%input: {result_type}, %scale: {parameter_type}"
        operands = "%input, %scale"
        types = f"{result_type}, {parameter_type}"
        if bias:
            arguments += f", %bias: {parameter_type}"
            operands += ", %bias"
            types += f", {parameter_type}"
        return module(arguments, result_type, f'''
    %init = tensor.empty() : {result_type}
    %result = hip.layer_norm(%ctx) ins({operands} : {types}) outs(%init : {result_type}) {{axis = {axis} : i64, epsilon = {epsilon} : f32, stash_type = {stash} : i64, ResultNames = [["layer_norm_output"]]{extra}}} : {result_type}
    return %result : {result_type}''')

    def test_layer_norm(self):
        for shape in ("4", "2x4", "2x3x4"):
            for bias in (True, False):
                for axis in (-1, len(shape.split("x")) - 1):
                    with self.subTest(shape=shape, bias=bias, axis=axis):
                        output = self.convert(self.layer_norm(shape=shape, bias=bias, axis=axis), generic=True)
                        self.assertIn('"xir.layernorm"', output)
                        self.assertIn(f'axis = {len(shape.split("x")) - 1} : i32', output)
                        self.assertIn('ResultNames = [["layer_norm_output"]]', output)

    def test_layer_norm_unsupported(self):
        for arguments in (dict(axis=1), dict(axis=-4), dict(axis=3), dict(stash=10),
                          dict(epsilon="-0.01"), dict(epsilon="0x7F800000"),
                          dict(element="f16"), dict(width=3),
                          dict(extra=", xmc.no_fold = true")):
            with self.subTest(arguments=arguments):
                self.preserve(self.layer_norm(**arguments), '"hip.layer_norm"')

    def test_layer_norm_training_outputs_preserved(self):
        text = self.layer_norm().replace('%init = tensor.empty()',
            '%mean_init = tensor.empty() : tensor<2x3x1xf32>\n    %init = tensor.empty()')
        text = text.replace('%result = hip.layer_norm', '%result:2 = hip.layer_norm').replace(
            'outs(%init : tensor<2x3x4xf32>)',
            'outs(%init, %mean_init : tensor<2x3x4xf32>, tensor<2x3x1xf32>)').replace(
            '} : tensor<2x3x4xf32>', '} : tensor<2x3x4xf32>, tensor<2x3x1xf32>').replace(
            'return %result :', 'return %result#0 :')
        self.preserve(text, '"hip.layer_norm"')

    def quantized_mixed_concat(self, element="ui8", left_scale="0.0225762129",
                               right_scale="0.031", output_scale="0.022803409",
                               zero=0, output_zero=0, branches="mixed",
                               constant_data="17", shared="", protected="",
                               protected_owner="concat"):
        value_type = f"tensor<2x128x{element}>"
        result_type = f"tensor<4x128x{element}>"
        arguments = f"%right: {value_type}"
        constant = f'%left = "xir.const"() {{value = dense<{constant_data}> : {value_type}}} : () -> {value_type}'
        if branches == "dynamic":
            arguments += f", %left: {value_type}"
            constant = ""
        elif branches == "constant":
            constant += f'\n    %fixed = "xir.const"() {{value = dense<23> : {value_type}}} : () -> {value_type}'
        returns = "%quantized"
        return_types = result_type
        if shared:
            returns += ", %left_dq" if shared == "input" else ", %concat"
            return_types += ", tensor<2x128xf32>" if shared == "input" else ", tensor<4x128xf32>"
            result_type = f"({return_types})"
        attributes = {owner: protected if owner == protected_owner else ""
                      for owner in ("concat", "quantize", "dequantize")}
        return module(arguments, result_type, f'''
    {constant}
    %left_scale = "xir.const"() {{value = dense<{left_scale}> : tensor<f32>}} : () -> tensor<f32>
    %right_scale = "xir.const"() {{value = dense<{right_scale}> : tensor<f32>}} : () -> tensor<f32>
    %output_scale = "xir.const"() {{value = dense<{output_scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %output_zero = "xir.const"() {{value = dense<{output_zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %left_dq = "xir.dequantize_linear"(%left, %left_scale, %zero) {{axis = 1 : si64, ResultNames = [["left_dq"]]{attributes["dequantize"]}}} : ({value_type}, tensor<f32>, tensor<{element}>) -> tensor<2x128xf32>
    %right_dq = "xir.dequantize_linear"({"%fixed" if branches == "constant" else "%right"}, %right_scale, %zero) {{axis = 1 : si64, ResultNames = [["right_dq"]]}} : ({value_type}, tensor<f32>, tensor<{element}>) -> tensor<2x128xf32>
    %concat = "xir.concat"(%left_dq, %right_dq) {{axis = 0 : si64, ResultNames = [["float_concat"]]{attributes["concat"]}}} : (tensor<2x128xf32>, tensor<2x128xf32>) -> tensor<4x128xf32>
    %quantized = "xir.quantize_linear"(%concat, %output_scale, %output_zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_concat"]]{attributes["quantize"]}}} : (tensor<4x128xf32>, tensor<f32>, tensor<{element}>) -> tensor<4x128x{element}>
    return {returns} : {return_types}''')

    def test_quantized_mixed_concat(self):
        for element, zero in (("ui8", 0), ("ui8", 128), ("i8", -17)):
            with self.subTest(element=element, zero=zero):
                output = self.convert(self.quantized_mixed_concat(element=element, zero=zero), generic=True)
                self.assertEqual(output.count('"xir.quantize_linear"'), 2)
                self.assertRegex(output, rf'"xir.concat".*-> tensor<4x128x{element}>')
                self.assertIn('ResultNames = [["quantized_concat"]]', output)

    def test_quantized_mixed_concat_shared_input(self):
        output = self.convert(self.quantized_mixed_concat(shared="input"), generic=True)
        self.assertEqual(output.count('"xir.quantize_linear"'), 2)
        self.assertIn('ResultNames = [["left_dq"]]', output)

    def test_quantized_mixed_concat_shared_float_output(self):
        output = self.convert(self.quantized_mixed_concat(shared="concat"), generic=True)
        self.assertEqual(output.count('"xir.quantize_linear"'), 1)
        self.assertIn('ResultNames = [["float_concat"]]', output)

    def test_quantized_mixed_concat_branch_guard(self):
        for branches in ("dynamic", "constant"):
            with self.subTest(branches=branches):
                output = self.convert(self.quantized_mixed_concat(branches=branches), generic=True)
                self.assertEqual(output.count('"xir.quantize_linear"'), 1)

    def test_quantized_mixed_concat_protected(self):
        for attribute in (", xmc.no_fold", ", tiling_ifm_shape = [2, 128]",
                          ", tiling_ofm_shape = [4, 128]"):
            for owner in ("concat", "quantize", "dequantize"):
                with self.subTest(attribute=attribute, owner=owner):
                    output = self.convert(self.quantized_mixed_concat(
                        protected=attribute, protected_owner=owner), generic=True)
                    self.assertEqual(output.count('"xir.quantize_linear"'), 1)

    def test_quantized_mixed_concat_unsafe_scale(self):
        for scale in ("0.0", "-0.13", "1.0e-40", "0x7F800000", "0x7FC00000"):
            with self.subTest(scale=scale):
                output = self.convert(self.quantized_mixed_concat(output_scale=scale), generic=True)
                self.assertEqual(output.count('"xir.quantize_linear"'), 1)

    def test_quantized_mixed_concat_unsupported_type(self):
        output = self.convert(self.quantized_mixed_concat(element="ui16"), generic=True)
        self.assertEqual(output.count('"xir.quantize_linear"'), 1)

    def test_quantized_mixed_concat_per_axis(self):
        text = self.quantized_mixed_concat().replace('tensor<f32>', 'tensor<128xf32>')
        text = text.replace('tensor<ui8>', 'tensor<128xui8>')
        self.assertEqual(self.convert(text, generic=True).count('"xir.quantize_linear"'), 1)

    def test_quantized_mixed_concat_dynamic_scale(self):
        text = self.quantized_mixed_concat().replace('%right: tensor<2x128xui8>',
            '%right: tensor<2x128xui8>, %output_scale: tensor<f32>')
        text = re.sub(r'    %output_scale = "xir.const".*\n', '', text)
        self.assertEqual(self.convert(text, generic=True).count('"xir.quantize_linear"'), 1)

    def nonnegative_dequantize_relu(self, element="ui8", scale="0.0225762129",
                                    zero=0, relu_attribute="", dq_attribute="",
                                    shared=False):
        result_type = "tensor<2x128xf32>"
        returns = "%relu"
        if shared:
            result_type = "(tensor<2x128xf32>, tensor<2x128xf32>)"
            returns = "%relu, %dequant"
        return module(f"%input: tensor<2x128x{element}>", result_type, f'''
    %scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %dequant = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64, ResultNames = [["input_dq"]]{dq_attribute}}} : (tensor<2x128x{element}>, tensor<f32>, tensor<{element}>) -> tensor<2x128xf32>
    %relu = "xir.relu"(%dequant) {{ResultNames = [["relu_output"]]{relu_attribute}}} : (tensor<2x128xf32>) -> tensor<2x128xf32>
    return {returns} : {"tensor<2x128xf32>, tensor<2x128xf32>" if shared else "tensor<2x128xf32>"}''')

    def test_nonnegative_dequantize_relu(self):
        for scale in ("0.0225762129", "0.13", "1.0e-30", "1.0e30"):
            with self.subTest(scale=scale):
                output = self.convert(self.nonnegative_dequantize_relu(scale=scale), generic=True)
                self.assertNotIn('"xir.relu"', output)
                self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
                self.assertIn('ResultNames = [["relu_output"]]', output)

    def test_nonnegative_dequantize_relu_shared(self):
        output = self.convert(self.nonnegative_dequantize_relu(shared=True), generic=True)
        self.assertNotIn('"xir.relu"', output)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('ResultNames = [["input_dq", "relu_output"]]', output)
        returns = next(line for line in output.splitlines() if '"func.return"' in line)
        values = re.findall(r'%\w+', returns.split(')')[0])
        self.assertEqual(len(values), 2)
        self.assertEqual(len(set(values)), 1)

    def test_nonnegative_dequantize_relu_signed_or_nonzero(self):
        for options in ({"zero": 1}, {"zero": 128}, {"element": "i8"},
                        {"element": "i8", "zero": -17}, {"element": "ui16"}):
            with self.subTest(options=options):
                output = self.convert(self.nonnegative_dequantize_relu(**options), generic=True)
                self.assertIn('"xir.relu"', output)

    def test_nonnegative_dequantize_relu_unsafe_scale(self):
        for scale in ("0.0", "-0.0", "-0.13", "1.0e-40", "1.0e38",
                      "0x7F800000", "0x7FC00000"):
            with self.subTest(scale=scale):
                output = self.convert(self.nonnegative_dequantize_relu(scale=scale), generic=True)
                self.assertIn('"xir.relu"', output)

    def test_nonnegative_dequantize_relu_protected(self):
        for attribute in (", xmc.no_fold", ", tiling_ifm_shape = [2, 128]",
                          ", tiling_ofm_shape = [2, 128]"):
            for owner in ("relu_attribute", "dq_attribute"):
                with self.subTest(attribute=attribute, owner=owner):
                    output = self.convert(self.nonnegative_dequantize_relu(
                        **{owner: attribute}), generic=True)
                    self.assertIn('"xir.relu"', output)

    def test_nonnegative_dequantize_relu_per_axis(self):
        text = self.nonnegative_dequantize_relu().replace('tensor<f32>', 'tensor<128xf32>')
        text = text.replace('tensor<ui8>', 'tensor<128xui8>')
        self.assertIn('"xir.relu"', self.convert(text, generic=True))

    def test_nonnegative_dequantize_relu_dynamic_scale(self):
        text = self.nonnegative_dequantize_relu()
        text = text.replace('%input: tensor<2x128xui8>', '%input: tensor<2x128xui8>, %scale: tensor<f32>')
        text = re.sub(r'    %scale = "xir.const".*\n', '', text)
        self.assertIn('"xir.relu"', self.convert(text, generic=True))

    def exact_quantized_reshape(self, element="ui8", scale="0.13", zero=129,
                                output_scale=None, output_zero=None, protected=""):
        output_scale = scale if output_scale is None else output_scale
        output_zero = zero if output_zero is None else output_zero
        return module(f"%input: tensor<2x128x{element}>", f"tensor<1x256x{element}>", f'''
    %scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %output_scale = "xir.const"() {{value = dense<{output_scale}> : tensor<f32>}} : () -> tensor<f32>
    %output_zero = "xir.const"() {{value = dense<{output_zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %dequant = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64, ResultNames = [["input_dq"]]}} : (tensor<2x128x{element}>, tensor<f32>, tensor<{element}>) -> tensor<2x128xf32>
    %reshape = "xir.reshape"(%dequant) {{shape = [1 : i32, 256 : i32], ResultNames = [["reshape"]]{protected}}} : (tensor<2x128xf32>) -> tensor<1x256xf32>
    %quantized = "xir.quantize_linear"(%reshape, %output_scale, %output_zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["output_q"]]}} : (tensor<1x256xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x256x{element}>
    return %quantized : tensor<1x256x{element}>''')

    def exact_quantized_transpose(self, **options):
        return self.exact_quantized_reshape(**options).replace(
            '1x256x', '128x2x').replace(
            '"xir.reshape"', '"xir.transpose"').replace(
            'shape = [1 : i32, 256 : i32]', 'perms = [1 : i32, 0 : i32]')

    def test_exact_quantized_transpose(self):
        for element, zero in (("ui8", 129), ("i8", -17),
                              ("ui16", 31000), ("i16", -1024)):
            for scale in ("0.13", "0.25", "1.0e-30", "1.0e30"):
                with self.subTest(element=element, scale=scale):
                    output = self.convert(self.exact_quantized_transpose(
                        element=element, zero=zero, scale=scale), generic=True)
                    self.assertNotIn('"xir.quantize_linear"', output)
                    self.assertNotIn('"xir.dequantize_linear"', output)
                    self.assertRegex(output, rf'"xir.transpose".*\(tensor<2x128x{element}>\) -> tensor<128x2x{element}>')
                    self.assertIn('ResultNames = [["output_q"]]', output)

    def test_exact_quantized_transpose_guards(self):
        for options in ({"output_scale": "0.14"}, {"output_zero": 128},
                        {"scale": "1.0e38"}, {"scale": "1.0e-45"},
                        {"scale": "-0.13"}, {"scale": "0.0"},
                        {"protected": ", xmc.no_fold = true"},
                        {"protected": ", unsupported = true"}):
            with self.subTest(options=options):
                output = self.convert(self.exact_quantized_transpose(**options), generic=True)
                self.assertIn('"xir.quantize_linear"', output)
                self.assertIn('"xir.dequantize_linear"', output)
        for text in (
            self.exact_quantized_transpose().replace('saturate = 1', 'saturate = 0'),
            self.exact_quantized_transpose().replace(
                'axis = 1 : si64, ResultNames', 'axis = 1 : si64, xmc.no_fold = true, ResultNames'),
            self.exact_quantized_transpose().replace(
                'tensor<f32>', 'tensor<128xf32>').replace('tensor<ui8>', 'tensor<128xui8>'),
        ):
            self.assertIn('"xir.quantize_linear"', self.convert(text, generic=True))

    def test_exact_quantized_transpose_shared_values(self):
        text = self.exact_quantized_transpose().replace(
            '-> tensor<128x2xui8> {', '-> (tensor<128x2xui8>, tensor<2x128xf32>) {').replace(
            'return %quantized : tensor<128x2xui8>',
            'return %quantized, %dequant : tensor<128x2xui8>, tensor<2x128xf32>')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.quantize_linear"', output)
        self.assertIn('"xir.dequantize_linear"', output)
        text = text.replace('tensor<2x128xf32>) {', 'tensor<128x2xf32>) {').replace(
            'return %quantized, %dequant : tensor<128x2xui8>, tensor<2x128xf32>',
            'return %quantized, %reshape : tensor<128x2xui8>, tensor<128x2xf32>')
        self.assertIn('"xir.quantize_linear"', self.convert(text, generic=True))

    def test_exact_quantized_reshape(self):
        for element, zero in (("ui8", 129), ("i8", -17)):
            for scale in ("0.13", "0.25", "1.0e-30", "1.0e30"):
                with self.subTest(element=element, scale=scale):
                    output = self.convert(self.exact_quantized_reshape(element, scale, zero), generic=True)
                    self.assertNotIn('"xir.quantize_linear"', output)
                    self.assertNotIn('"xir.dequantize_linear"', output)
                    self.assertRegex(output, rf'"xir.reshape".*\(tensor<2x128x{element}>\) -> tensor<1x256x{element}>')
                    self.assertIn('ResultNames = [["output_q"]]', output)

    def exact_quantized_reshape_chain(self, intermediate_attribute="", **options):
        text = self.exact_quantized_reshape(**options)
        intermediate = f'''%flat = "xir.reshape"(%dequant) {{shape = [256 : i32], ResultNames = [["flattened"]]{intermediate_attribute}}} : (tensor<2x128xf32>) -> tensor<256xf32>
    %intermediate = "xir.reshape"(%flat) {{shape = [4 : i32, 64 : i32], ResultNames = [["intermediate"]]}} : (tensor<256xf32>) -> tensor<4x64xf32>
    %reshape = "xir.reshape"(%intermediate)'''
        text = text.replace('%reshape = "xir.reshape"(%dequant)', intermediate)
        return text.replace('(tensor<2x128xf32>) -> tensor<1x256xf32>',
                            '(tensor<4x64xf32>) -> tensor<1x256xf32>')

    def test_exact_quantized_reshape_chain(self):
        for element, zero in (("ui8", 129), ("i8", -17)):
            with self.subTest(element=element):
                output = self.convert(self.exact_quantized_reshape_chain(
                    element=element, zero=zero), generic=True)
                self.assertNotIn('"xir.quantize_linear"', output)
                self.assertNotIn('"xir.dequantize_linear"', output)
                self.assertEqual(output.count('"xir.reshape"'), 1)
                self.assertRegex(output, rf'"xir.reshape".*\(tensor<2x128x{element}>\) -> tensor<1x256x{element}>')
                self.assertIn('ResultNames = [["output_q"]]', output)

    def test_exact_quantized_reshape_chain_shared_intermediate(self):
        text = self.exact_quantized_reshape_chain()
        text = text.replace('-> tensor<1x256xui8> {',
                            '-> (tensor<1x256xui8>, tensor<256xf32>) {')
        text = text.replace('return %quantized : tensor<1x256xui8>',
                            'return %quantized, %flat : tensor<1x256xui8>, tensor<256xf32>')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.quantize_linear"', output)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('ResultNames = [["flattened"]]', output)

    def test_exact_quantized_reshape_chain_protected(self):
        for attribute in (", xmc.no_fold", ", tiling_ifm_shape = [2, 128]",
                          ", tiling_ofm_shape = [256]"):
            with self.subTest(attribute=attribute):
                output = self.convert(self.exact_quantized_reshape_chain(
                    intermediate_attribute=attribute), generic=True)
                self.assertIn('"xir.quantize_linear"', output)
                self.assertIn('"xir.dequantize_linear"', output)

    def test_exact_quantized_reshape_chain_unequal_parameters(self):
        for options in ({"output_scale": "0.14"}, {"output_zero": 128}):
            with self.subTest(options=options):
                output = self.convert(self.exact_quantized_reshape_chain(**options), generic=True)
                self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_chain_unsafe_scale(self):
        for scale in ("1.0e-40", "1.0e38", "-1.0"):
            with self.subTest(scale=scale):
                output = self.convert(self.exact_quantized_reshape_chain(scale=scale), generic=True)
                self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_distinct_equivalent_scales(self):
        for element, zero in (("ui8", 0), ("ui8", 129), ("i8", -17)):
            with self.subTest(element=element, zero=zero):
                output = self.convert(self.exact_quantized_reshape_chain(
                    element=element, zero=zero, scale="0.00391965359",
                    output_scale="0.00392156886"), generic=True)
                self.assertNotIn('"xir.quantize_linear"', output)
                self.assertNotIn('"xir.dequantize_linear"', output)
                self.assertIn('ResultNames = [["output_q"]]', output)

    def test_exact_quantized_reshape_output_scale_rejected(self):
        for scale in ("0.0", "-1.0", "1.0e-40", "0x7FC00000", "0x7F800000"):
            with self.subTest(scale=scale):
                output = self.convert(self.exact_quantized_reshape_chain(
                    output_scale=scale), generic=True)
                self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_different_parameters_preserved(self):
        for options in ({"output_scale": "0.14"}, {"output_zero": 128}):
            with self.subTest(options=options):
                output = self.convert(self.exact_quantized_reshape(**options), generic=True)
                self.assertIn('"xir.quantize_linear"', output)
                self.assertIn('"xir.dequantize_linear"', output)

    def test_exact_quantized_reshape_unsafe_scale_preserved(self):
        for scale in ("1.0e-40", "1.0e38", "0.0", "-1.0"):
            with self.subTest(scale=scale):
                output = self.convert(self.exact_quantized_reshape(scale=scale), generic=True)
                self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_protected_preserved(self):
        for attribute in (", xmc.no_fold", ", tiling_ifm_shape = [2, 128]", ", tiling_ofm_shape = [1, 256]"):
            with self.subTest(attribute=attribute):
                output = self.convert(self.exact_quantized_reshape(protected=attribute), generic=True)
                self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_shared_input(self):
        text = self.exact_quantized_reshape().replace('-> tensor<1x256xui8> {', '-> (tensor<1x256xui8>, tensor<2x128xf32>) {')
        text = text.replace('return %quantized : tensor<1x256xui8>', 'return %quantized, %dequant : tensor<1x256xui8>, tensor<2x128xf32>')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.quantize_linear"', output)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('ResultNames = [["input_dq"]]', output)

    def test_exact_quantized_reshape_shared_float_output_preserved(self):
        text = self.exact_quantized_reshape().replace('-> tensor<1x256xui8> {', '-> (tensor<1x256xui8>, tensor<1x256xf32>) {')
        text = text.replace('return %quantized : tensor<1x256xui8>', 'return %quantized, %reshape : tensor<1x256xui8>, tensor<1x256xf32>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_16bit_per_axis_preserved(self):
        text = self.exact_quantized_reshape(element="ui16")
        text = text.replace('tensor<f32>', 'tensor<128xf32>')
        text = text.replace('tensor<ui16>', 'tensor<128xui16>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_16bit(self):
        for element, zero in (("ui16", 32769), ("i16", -12345)):
            for scale in ("0.13", "0.25", "1.0e-30", "1.0e30"):
                with self.subTest(element=element, scale=scale):
                    output = self.convert(self.exact_quantized_reshape_chain(
                        element=element, zero=zero, scale=scale), generic=True)
                    self.assertNotIn('"xir.quantize_linear"', output)
                    self.assertNotIn('"xir.dequantize_linear"', output)
                    self.assertRegex(output, rf'"xir.reshape".*-> tensor<1x256x{element}>')
                    self.assertIn('ResultNames = [["output_q"]]', output)

    def test_exact_quantized_reshape_16bit_nonidentity(self):
        for element, zero in (("ui16", 32769), ("i16", -12345)):
            for options in ({"scale": "0.00391965359", "output_scale": "0.00392156886"},
                            {"output_zero": zero + 1}, {"scale": "1.0e38"}):
                with self.subTest(element=element, options=options):
                    output = self.convert(self.exact_quantized_reshape_chain(
                        element=element, zero=zero, **options), generic=True)
                    self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_per_axis_preserved(self):
        text = self.exact_quantized_reshape().replace('tensor<f32>', 'tensor<128xf32>').replace('tensor<ui8>', 'tensor<128xui8>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.quantize_linear"', output)

    def test_exact_quantized_reshape_non_saturating_preserved(self):
        text = self.exact_quantized_reshape().replace('saturate = 1', 'saturate = 0')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.quantize_linear"', output)

    def quantized_conv_layout(self, element="i8", axis=0):
        return module("%input: tensor<1x2x2x3xui8>", "tensor<1x2x2x2xui8>", f'''
    %scale = "xir.const"() {{value = dense<0.25> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<128> : tensor<ui8>}} : () -> tensor<ui8>
    %weights = "xir.const"() {{value = dense<[[[[1, 2]], [[3, 4]]], [[[5, 6]], [[7, 8]]]]> : tensor<2x2x1x2x{element}>, ResultNames = [["weights"]]}} : () -> tensor<2x2x1x2x{element}>
    %ws = "xir.const"() {{value = dense<[0.5, 0.25]> : tensor<2xf32>}} : () -> tensor<2xf32>
    %wz = "xir.const"() {{value = dense<[1, 2]> : tensor<2x{element}>}} : () -> tensor<2x{element}>
    %idq = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64, ResultNames = [["input_dq"]]}} : (tensor<1x2x2x3xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x2x2x3xf32>
    %wdq = "xir.dequantize_linear"(%weights, %ws, %wz) {{axis = {axis} : si64, ResultNames = [["weight_dq"]]}} : (tensor<2x2x1x2x{element}>, tensor<2xf32>, tensor<2x{element}>) -> tensor<2x2x1x2xf32>
    %it = "xir.transpose"(%idq) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}} : (tensor<1x2x2x3xf32>) -> tensor<1x2x3x2xf32>
    %wt = "xir.transpose"(%wdq) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}} : (tensor<2x2x1x2xf32>) -> tensor<2x1x2x2xf32>
    %conv = "xir.conv2d"(%it, %wt) {{kernel = [1, 2], strides = [1, 1], dilations = [1, 1], pads = [0, 0, 0, 0], group = 1 : i64, pad_mode = "FLOOR", ResultNames = [["conv"]]}} : (tensor<1x2x3x2xf32>, tensor<2x1x2x2xf32>) -> tensor<1x2x2x2xf32>
    %ot = "xir.transpose"(%conv) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    %quantized = "xir.quantize_linear"(%ot, %scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["output_q"]]}} : (tensor<1x2x2x2xf32>, tensor<f32>, tensor<ui8>) -> tensor<1x2x2x2xui8>
    return %quantized : tensor<1x2x2x2xui8>''')

    def quantized_depthwise(self, element="ui8", weight_element="i8", scalar=False, bias=None):
        zero = {"ui8": 128, "i8": -12, "ui16": 32768, "i16": -1000}[element]
        parameter_shape = "" if scalar else "2x"
        weight_scales = "0.5" if scalar else "[0.5, 0.25]"
        weight_zeros = "1" if scalar else "[1, 2]"
        text = module(f"%input: tensor<1x2x2x3x{element}>", f"tensor<1x2x2x2x{element}>", f'''
    %scale = "xir.const"() {{value = dense<0.25> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %weights = "xir.const"() {{value = dense<[[[[1, 2]]], [[[5, 6]]]]> : tensor<2x1x1x2x{weight_element}>, ResultNames = [["weights"]]}} : () -> tensor<2x1x1x2x{weight_element}>
    %ws = "xir.const"() {{value = dense<{weight_scales}> : tensor<{parameter_shape}f32>}} : () -> tensor<{parameter_shape}f32>
    %wz = "xir.const"() {{value = dense<{weight_zeros}> : tensor<{parameter_shape}{weight_element}>}} : () -> tensor<{parameter_shape}{weight_element}>
    %idq = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64}} : (tensor<1x2x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x2x2x3xf32>
    %wdq = "xir.dequantize_linear"(%weights, %ws, %wz) {{axis = 0 : si64}} : (tensor<2x1x1x2x{weight_element}>, tensor<{parameter_shape}f32>, tensor<{parameter_shape}{weight_element}>) -> tensor<2x1x1x2xf32>
    %it = "xir.transpose"(%idq) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}} : (tensor<1x2x2x3xf32>) -> tensor<1x2x3x2xf32>
    %wt = "xir.transpose"(%wdq) {{perms = [1 : i32, 2 : i32, 3 : i32, 0 : i32]}} : (tensor<2x1x1x2xf32>) -> tensor<1x1x2x2xf32>
    %conv = "xir.depthwise_conv2d"(%it, %wt) {{kernel = [1, 2], stride = [1, 1], dilation = [1, 1], pad = [0, 0, 0, 0], pad_mode = "FLOOR", ResultNames = [["conv"]]}} : (tensor<1x2x3x2xf32>, tensor<1x1x2x2xf32>) -> tensor<1x2x2x2xf32>
    %ot = "xir.transpose"(%conv) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    %quantized = "xir.quantize_linear"(%ot, %scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["output_q"]]}} : (tensor<1x2x2x2xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x2x2x2x{element}>
    return %quantized : tensor<1x2x2x2x{element}>''')
        if bias:
            bias_shape = "" if bias == "scalar" else "2x"
            bias_scales = "0.125" if bias == "scalar" else "[0.125, 0.25]"
            bias_zeros = "-3" if bias == "scalar" else "[-3, 4]"
            insertion = f'''
    %bc = "xir.const"() {{value = dense<[-13, 21]> : tensor<2xi32>}} : () -> tensor<2xi32>
    %bs = "xir.const"() {{value = dense<{bias_scales}> : tensor<{bias_shape}f32>}} : () -> tensor<{bias_shape}f32>
    %bz = "xir.const"() {{value = dense<{bias_zeros}> : tensor<{bias_shape}i32>}} : () -> tensor<{bias_shape}i32>
    %bias = "xir.dequantize_linear"(%bc, %bs, %bz) {{axis = 0 : si64}} : (tensor<2xi32>, tensor<{bias_shape}f32>, tensor<{bias_shape}i32>) -> tensor<2xf32>
'''
            text = text.replace('    %conv =', insertion + '    %conv =')
            text = text.replace('"xir.depthwise_conv2d"(%it, %wt)', '"xir.depthwise_conv2d"(%it, %wt, %bias)')
            text = text.replace('(tensor<1x2x3x2xf32>, tensor<1x1x2x2xf32>)', '(tensor<1x2x3x2xf32>, tensor<1x1x2x2xf32>, tensor<2xf32>)')
        return text

    def test_quantized_depthwise_layout(self):
        for element in ("ui8", "i8", "ui16", "i16"):
            for weight_element in ("i8", "ui8"):
                for scalar in (False, True):
                    with self.subTest(element=element, weight=weight_element, scalar=scalar):
                        output = self.convert(self.quantized_depthwise(element, weight_element, scalar), generic=True)
                        self.assertIn('"xir.qlinear_depthwise_conv2d"', output)
                        self.assertIn('dense<[[[[1, 5], [2, 6]]]]>', output)
                        self.assertIn('output_q', output)
                        self.assertNotIn('"xir.depthwise_conv2d"', output)

    def test_quantized_depthwise_protected_attributes_preserved(self):
        for original in ('kernel = [1, 2]', 'perms = [1 : i32, 2 : i32, 3 : i32, 0 : i32]', 'axis = 0 : si64', 'saturate = 1 : si64'):
            with self.subTest(attribute=original):
                text = self.quantized_depthwise().replace(original, original + ', protected = true')
                output = self.convert(text, generic=True)
                self.assertIn('"xir.depthwise_conv2d"', output)
                self.assertNotIn('"xir.qlinear_depthwise_conv2d"', output)

    def test_quantized_depthwise_bias(self):
        for bias in ("scalar", "channel"):
            with self.subTest(bias=bias):
                output = self.convert(self.quantized_depthwise(bias=bias), generic=True)
                self.assertIn('"xir.qlinear_depthwise_conv2d"', output)
                self.assertIn('b_scale =', output)
                self.assertIn('b_zero_point =', output)

    def test_quantized_depthwise_shared_float_preserved(self):
        text = self.quantized_depthwise().replace('-> tensor<1x2x2x2xui8> {', '-> (tensor<1x2x2x2xui8>, tensor<1x2x2x2xf32>) {')
        text = text.replace('return %quantized : tensor<1x2x2x2xui8>', 'return %quantized, %ot : tensor<1x2x2x2xui8>, tensor<1x2x2x2xf32>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.depthwise_conv2d"', output)
        self.assertNotIn('"xir.qlinear_depthwise_conv2d"', output)

    def test_quantized_depthwise_invalid_parameters_preserved(self):
        for original, replacement in (('dense<0.25>', 'dense<-0.25>'), ('saturate = 1', 'saturate = 0'), ('axis = 0 : si64', 'axis = 3 : si64')):
            with self.subTest(replacement=replacement):
                output = self.convert(self.quantized_depthwise().replace(original, replacement), generic=True)
                self.assertNotIn('"xir.qlinear_depthwise_conv2d"', output)

    def quantized_conv1d(self, element="ui16", weight_element="i8", bias=None,
                         stride=1, dilation=1, padding=1, group=1):
        zero = {"ui8": 128, "i8": -12, "ui16": 32768, "i16": -1000}[element]
        channels = 2 // group
        length = (7 + 2 * padding - dilation * 2 - 1) // stride + 1
        weights = [[[index * 6 + channel * 3 + offset - 3 for offset in range(3)]
                    for channel in range(channels)] for index in range(2)]
        if weight_element == "ui8":
            weights = [[[value + 128 for value in channel] for channel in row]
                       for row in weights]
        weight_zero = 128 if weight_element == "ui8" else 0
        bias_ops = ""
        bias_argument = ""
        bias_type = ""
        if bias:
            shape = "" if bias == "scalar" else "2x"
            scale = "0.125" if bias == "scalar" else "[0.125, 0.25]"
            zero_point = "-3" if bias == "scalar" else "[-3, 4]"
            bias_ops = f'''
    %bs = "xir.const"() {{value = dense<{scale}> : tensor<{shape}f32>}} : () -> tensor<{shape}f32>
    %bz = "xir.const"() {{value = dense<{zero_point}> : tensor<{shape}i32>}} : () -> tensor<{shape}i32>
    %bc = "xir.const"() {{value = dense<[-13, 21]> : tensor<2xi32>}} : () -> tensor<2xi32>
    %bias = "xir.dequantize_linear"(%bc, %bs, %bz) {{axis = 0 : si64}} : (tensor<2xi32>, tensor<{shape}f32>, tensor<{shape}i32>) -> tensor<2xf32>'''
            bias_argument = ", %bias"
            bias_type = ", tensor<2xf32>"
        return module(f'%input: tensor<1x2x7x{element}> {{onnx.name = "input"}}',
                      f"tensor<1x2x{length}x{element}>", f'''
    %scale = "xir.const"() {{value = dense<0.25> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %weights = "xir.const"() {{value = dense<{weights}> : tensor<2x{channels}x3x{weight_element}>, ResultNames = [["weights"]]}} : () -> tensor<2x{channels}x3x{weight_element}>
    %ws = "xir.const"() {{value = dense<0.5> : tensor<f32>}} : () -> tensor<f32>
    %wz = "xir.const"() {{value = dense<{weight_zero}> : tensor<{weight_element}>}} : () -> tensor<{weight_element}>
    %idq = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64, ResultNames = [["input_dq"]]}} : (tensor<1x2x7x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x2x7xf32>
    %wdq = "xir.dequantize_linear"(%weights, %ws, %wz) {{axis = 0 : si64, ResultNames = [["weight_dq"]]}} : (tensor<2x{channels}x3x{weight_element}>, tensor<f32>, tensor<{weight_element}>) -> tensor<2x{channels}x3xf32>
    %ir = "xir.reshape"(%idq) {{shape = [1 : i32, 2 : i32, 1 : i32, 7 : i32]}} : (tensor<1x2x7xf32>) -> tensor<1x2x1x7xf32>
    %wr = "xir.reshape"(%wdq) {{shape = [2 : i32, {channels} : i32, 1 : i32, 3 : i32]}} : (tensor<2x{channels}x3xf32>) -> tensor<2x{channels}x1x3xf32>
    %it = "xir.transpose"(%ir) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}} : (tensor<1x2x1x7xf32>) -> tensor<1x1x7x2xf32>
    %wt = "xir.transpose"(%wr) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}} : (tensor<2x{channels}x1x3xf32>) -> tensor<2x1x3x{channels}xf32>{bias_ops}
    %conv = "xir.conv2d"(%it, %wt{bias_argument}) {{kernel = [1, 3], strides = [1, {stride}], dilations = [1, {dilation}], pads = [0, {padding}, 0, {padding}], group = {group} : i64, pad_mode = "FLOOR", ResultNames = [["conv"]]}} : (tensor<1x1x7x2xf32>, tensor<2x1x3x{channels}xf32>{bias_type}) -> tensor<1x1x{length}x2xf32>
    %ot = "xir.transpose"(%conv) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<1x1x{length}x2xf32>) -> tensor<1x2x1x{length}xf32>
    %restored = "xir.reshape"(%ot) {{shape = [1 : i32, 2 : i32, {length} : i32]}} : (tensor<1x2x1x{length}xf32>) -> tensor<1x2x{length}xf32>
    %quantized = "xir.quantize_linear"(%restored, %scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["output_q"]]}} : (tensor<1x2x{length}xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x2x{length}x{element}>
    return %quantized : tensor<1x2x{length}x{element}>''')

    def test_quantized_conv1d_layout(self):
        for bias in (None, "scalar", "channel"):
            with self.subTest(bias=bias):
                output = self.convert(self.quantized_conv1d(bias=bias), generic=True)
                self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
                self.assertNotIn('"xir.conv2d"', output)
                self.assertNotIn('"xir.dequantize_linear"', output)
                self.assertNotIn('"xir.quantize_linear"', output)
                self.assertIn('["Reshape", [1, 2, 7], [1, 2, 1, 7]]', output)
                self.assertIn('["Reshape", [2, 2, 3], [2, 2, 1, 3]]', output)
                self.assertIn('ResultNames = [["output_q"]]', output)

    def test_quantized_conv1d_shared_input(self):
        text = self.quantized_conv1d().replace('-> tensor<1x2x7xui16> {',
            '-> (tensor<1x2x7xui16>, tensor<2x2x3xf32>) {', 1)
        text = text.replace('return %quantized : tensor<1x2x7xui16>',
            'return %quantized, %wdq : tensor<1x2x7xui16>, tensor<2x2x3xf32>')
        output = self.convert(text, generic=True)
        self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('ResultNames = [["weight_dq"]]', output)

    def test_quantized_conv1d_shared_output_preserved(self):
        text = self.quantized_conv1d().replace('-> tensor<1x2x7xui16> {',
            '-> (tensor<1x2x7xui16>, tensor<1x2x7xf32>) {', 1)
        text = text.replace('return %quantized : tensor<1x2x7xui16>',
            'return %quantized, %restored : tensor<1x2x7xui16>, tensor<1x2x7xf32>')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.qlinear_conv2d"', output)
        self.assertIn('"xir.conv2d"', output)

    def test_quantized_conv1d_protected_attributes_preserved(self):
        for node in ('%idq', '%wdq', '%ir', '%wr', '%it', '%wt', '%ot', '%restored', '%quantized'):
            with self.subTest(node=node):
                text = self.quantized_conv1d()
                text = '\n'.join(line.replace('{', '{protected = true,', 1)
                    if line.strip().startswith(node + ' =') else line for line in text.splitlines())
                output = self.convert(text, generic=True)
                self.assertNotIn('"xir.qlinear_conv2d"', output)
                self.assertIn('protected = true', output)

    def test_quantized_conv_layout(self):
        for element in ("i8", "ui8"):
            for axis in (0, -4):
                with self.subTest(element=element, axis=axis):
                    output = self.convert(self.quantized_conv_layout(element, axis), generic=True)
                    self.assertEqual(output.count('"xir.transpose"'), 2)
                    self.assertEqual(output.count('"xir.dequantize_linear"'), 0)
                    self.assertEqual(output.count('"xir.quantize_linear"'), 0)
                    self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
                    self.assertIn(f'dense<[[[[1, 3], [2, 4]]], [[[5, 7], [6, 8]]]]> : tensor<2x1x2x2x{element}>', output)
                    self.assertIn('w_scale = [5.000000e-01 : f32, 2.500000e-01 : f32]', output)
                    self.assertIn('w_zero_point = [1 : i32, 2 : i32]', output)
                    self.assertIn('x_zero_point = [128 : i32]', output)
                    self.assertIn('ResultNames = [["output_q"]]', output)
                    self.assertIn('["Transpose", [2, 2, 1, 2], [0, 2, 3, 1], [2, 1, 2, 2]]', output)

    def test_quantized_conv_layout_splat(self):
        text = self.quantized_conv_layout().replace('dense<[[[[1, 2]], [[3, 4]]], [[[5, 6]], [[7, 8]]]]>', 'dense<3>')
        output = self.convert(text, generic=True)
        self.assertIn('dense<3> : tensor<2x1x2x2xi8>', output)

    def test_quantized_conv_layout_shared_input(self):
        text = self.quantized_conv_layout().replace('-> tensor<1x2x2x2xui8> {', '-> (tensor<1x2x2x2xui8>, tensor<2x2x1x2xf32>) {', 1)
        text = text.replace('return %quantized : tensor<1x2x2x2xui8>', 'return %quantized, %wdq : tensor<1x2x2x2xui8>, tensor<2x2x1x2xf32>')
        output = self.convert(text, generic=True)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('ResultNames = [["weight_dq"]]', output)
        self.assertIn('tensor<2x1x2x2xi8>', output)

    def test_quantized_conv_layout_shared_output_preserved(self):
        text = self.quantized_conv_layout().replace('-> tensor<1x2x2x2xui8> {', '-> (tensor<1x2x2x2xui8>, tensor<1x2x2x2xf32>) {', 1)
        text = text.replace('return %quantized : tensor<1x2x2x2xui8>', 'return %quantized, %ot : tensor<1x2x2x2xui8>, tensor<1x2x2x2xf32>')
        output = self.convert(text, generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 3)

    def test_quantized_conv_layout_non_int8_preserved(self):
        output = self.convert(self.quantized_conv_layout(element="i16"), generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 3)

    def test_quantized_conv_layout_per_axis_activation_preserved(self):
        text = self.quantized_conv_layout().replace('tensor<f32>', 'tensor<2xf32>').replace('tensor<ui8>', 'tensor<2xui8>')
        output = self.convert(text, generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 3)

    def test_quantized_conv_non_output_weight_axis_preserved(self):
        for axis in (1, -3):
            with self.subTest(axis=axis):
                output = self.convert(self.quantized_conv_layout(axis=axis), generic=True)
                self.assertNotIn('"xir.qlinear_conv2d"', output)

    def test_quantized_conv_signed_zero_points(self):
        text = self.quantized_conv_layout().replace('tensor<ui8>', 'tensor<i8>').replace('xui8>', 'xi8>').replace('dense<128>', 'dense<-12>').replace('dense<[1, 2]>', 'dense<[-1, -2]>')
        output = self.convert(text, generic=True)
        self.assertIn('x_zero_point = [-12 : i32]', output)
        self.assertIn('y_zero_point = [-12 : i32]', output)
        self.assertIn('w_zero_point = [-1 : i32, -2 : i32]', output)

    def test_quantized_conv_16bit_activation(self):
        for element, zero in (("i16", -1000), ("ui16", 32768)):
            with self.subTest(element=element):
                text = self.quantized_conv_layout().replace('tensor<ui8>', f'tensor<{element}>').replace('xui8>', f'x{element}>').replace('dense<128>', f'dense<{zero}>')
                output = self.convert(text, generic=True)
                self.assertIn('"xir.qlinear_conv2d"', output)
                self.assertIn(f'x_zero_point = [{zero} : i32]', output)
                self.assertIn(f'y_zero_point = [{zero} : i32]', output)
                self.assertRegex(output, rf'"xir.qlinear_conv2d".*-> tensor<1x2x2x2x{element}>')

    def test_quantized_conv_non_saturating_preserved(self):
        text = self.quantized_conv_layout().replace('saturate = 1', 'saturate = 0')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.qlinear_conv2d"', output)

    def test_quantized_conv_raw_bias_preserved(self):
        text = self.quantized_conv_layout().replace('%conv =', '%bias = "xir.const"() {value = dense<1.0> : tensor<2xf32>} : () -> tensor<2xf32>\n    %conv =')
        text = text.replace('"xir.conv2d"(%it, %wt)', '"xir.conv2d"(%it, %wt, %bias)')
        text = text.replace('(tensor<1x2x3x2xf32>, tensor<2x1x2x2xf32>)', '(tensor<1x2x3x2xf32>, tensor<2x1x2x2xf32>, tensor<2xf32>)')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.qlinear_conv2d"', output)

    def quantized_conv_bias(self, scalar=False, axis=0, transposed=False):
        parameter_shape = '' if scalar else '2x'
        scale = '0.125' if scalar else '[0.125, 0.0625]'
        zero = '-3' if scalar else '[-3, 4]'
        bias = f'''%bias_storage = "xir.const"() {{value = dense<[-13, 21]> : tensor<2xi32>, ResultNames = [["bias_storage"]]}} : () -> tensor<2xi32>
    %bias_scale = "xir.const"() {{value = dense<{scale}> : tensor<{parameter_shape}f32>}} : () -> tensor<{parameter_shape}f32>
    %bias_zero = "xir.const"() {{value = dense<{zero}> : tensor<{parameter_shape}i32>}} : () -> tensor<{parameter_shape}i32>
    %bias = "xir.dequantize_linear"(%bias_storage, %bias_scale, %bias_zero) {{axis = {axis} : si64, ResultNames = [["bias_dq"]]}} : (tensor<2xi32>, tensor<{parameter_shape}f32>, tensor<{parameter_shape}i32>) -> tensor<2xf32>
    %conv ='''
        text = self.quantized_conv_layout().replace('%conv =', bias)
        text = text.replace('"xir.conv2d"(%it, %wt)', '"xir.conv2d"(%it, %wt, %bias)')
        text = text.replace('(tensor<1x2x3x2xf32>, tensor<2x1x2x2xf32>)', '(tensor<1x2x3x2xf32>, tensor<2x1x2x2xf32>, tensor<2xf32>)')
        if transposed:
            text = text.replace('"xir.conv2d"', '"xir.transposed_conv2d"')
            text = text.replace('pads = [0, 0, 0, 0]', 'pads = [0, 1, 0, 1], output_padding = [0, 0]')
            text = text.replace('"xir.transpose"(%wdq) {perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}', '"xir.transpose"(%wdq) {perms = [1 : i32, 2 : i32, 3 : i32, 0 : i32]}')
            text = text.replace('"xir.dequantize_linear"(%weights, %ws, %wz) {axis = 0', '"xir.dequantize_linear"(%weights, %ws, %wz) {axis = 1')
        return text

    def test_quantized_transposed_conv_bias(self):
        for scalar in (False, True):
            with self.subTest(scalar=scalar):
                output = self.convert(self.quantized_conv_bias(scalar=scalar, transposed=True), generic=True)
                self.assertEqual(output.count('"xir.qlinear_transposed_conv2d"'), 1)
                self.assertNotIn('"xir.dequantize_linear"', output)
                self.assertIn('b_zero_point = [-3 : i32' + (']' if scalar else ', 4 : i32]'), output)
                self.assertIn('output_padding = [0, 0]', output)

    def test_quantized_conv_bias(self):
        for scalar in (False, True):
            for axis in (0, -1):
                with self.subTest(scalar=scalar, axis=axis):
                    output = self.convert(self.quantized_conv_bias(scalar, axis), generic=True)
                    self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
                    self.assertNotIn('"xir.dequantize_linear"', output)
                    self.assertIn('b_zero_point = [-3 : i32' + (']' if scalar else ', 4 : i32]'), output)
                    self.assertIn('b_scale = [1.250000e-01 : f32' + (']' if scalar else ', 6.250000e-02 : f32]'), output)
                    self.assertRegex(output, r'"xir.qlinear_conv2d"\([^,]+, [^,]+, [^)]+\)')
                    self.assertIn('ResultNames = [["output_q"]]', output)

    def test_quantized_conv_shared_bias(self):
        text = self.quantized_conv_bias().replace('-> tensor<1x2x2x2xui8> {', '-> (tensor<1x2x2x2xui8>, tensor<2xf32>) {', 1)
        text = text.replace('return %quantized : tensor<1x2x2x2xui8>', 'return %quantized, %bias : tensor<1x2x2x2xui8>, tensor<2xf32>')
        output = self.convert(text, generic=True)
        self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('ResultNames = [["bias_dq"]]', output)

    def test_quantized_conv_bias_depth_to_space_order(self):
        for mode in ('CRD', 'DCR'):
            for transposed in (False, True):
                with self.subTest(mode=mode, transposed=transposed):
                    text = self.quantized_conv_bias(transposed=transposed)
                    text = text.replace('-> tensor<1x2x2x2xui8> {', '-> tensor<1x2x2x2xf32> {', 1)
                    text = text.replace('return %quantized : tensor<1x2x2x2xui8>', f'''
    %after_dq = "xir.dequantize_linear"(%quantized, %scale, %zero) {{axis = 1 : si64}} : (tensor<1x2x2x2xui8>, tensor<f32>, tensor<ui8>) -> tensor<1x2x2x2xf32>
    %after_transpose = "xir.transpose"(%after_dq) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}} : (tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    %spatial = "xir.gstiling"(%after_transpose) {{block_size = 1 : i64, mode = "{mode}"}} : (tensor<1x2x2x2xf32>) -> tensor<1x2x2x2xf32>
    return %spatial : tensor<1x2x2x2xf32>''')
                    output = self.convert(text, generic=True)
                    operation = '"xir.qlinear_transposed_conv2d"' if transposed else '"xir.qlinear_conv2d"'
                    if mode == 'CRD':
                        self.assertNotIn(operation, output)
                        self.assertIn('"xir.dequantize_linear"', output)
                    else:
                        self.assertIn(operation, output)

    def test_quantized_conv_dynamic_bias_preserved(self):
        text = self.quantized_conv_bias().replace('%input: tensor<1x2x2x3xui8>', '%input: tensor<1x2x2x3xui8>, %bias_storage: tensor<2xi32>')
        text = re.sub(r'%bias_storage = "xir.const"\(\)[^\n]+\n', '', text)
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.qlinear_conv2d"', output)

    def test_quantized_conv_non_int32_bias_preserved(self):
        output = self.convert(self.quantized_conv_bias().replace('tensor<2xi32>', 'tensor<2xi16>'), generic=True)
        self.assertNotIn('"xir.qlinear_conv2d"', output)

    def test_quantized_conv_invalid_bias_scale_preserved(self):
        for scale in ('0.0', '-0.125', '0x7F800000', '0x7FC00000'):
            with self.subTest(scale=scale):
                text = self.quantized_conv_bias().replace('dense<[0.125, 0.0625]>', f'dense<[{scale}, 0.0625]>')
                output = self.convert(text, generic=True)
                self.assertNotIn('"xir.qlinear_conv2d"', output)

    def quantized_space_to_depth(self, block=2, channels=3, element='ui8', shared=False):
        input_shape = f'1x{channels}x{2 * block}x{3 * block}'
        native_shape = f'1x{2 * block}x{3 * block}x{channels}'
        result_channels = channels * block * block
        output_shape = f'1x{result_channels}x2x3'
        native_output = f'1x2x3x{result_channels}'
        zero = '13' if element.startswith('u') else '-7'
        return_type = f'tensor<{output_shape}x{element}>'
        if shared:
            return_type = f'({return_type}, tensor<{input_shape}xf32>)'
        return module(f'%input: tensor<{input_shape}x{element}>', return_type, f'''
    %scale = "xir.const"() {{value = dense<0.25> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %dq = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64, ResultNames = [["input_dq"]]}} : (tensor<{input_shape}x{element}>, tensor<f32>, tensor<{element}>) -> tensor<{input_shape}xf32>
    %it = "xir.transpose"(%dq) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32]}} : (tensor<{input_shape}xf32>) -> tensor<{native_shape}xf32>
    %spatial = "xir.space_to_depth"(%it) {{block_size = {block} : i64, ResultNames = [["spatial"]]}} : (tensor<{native_shape}xf32>) -> tensor<{native_output}xf32>
    %ot = "xir.transpose"(%spatial) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<{native_output}xf32>) -> tensor<{output_shape}xf32>
    %quantized = "xir.quantize_linear"(%ot, %scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["output_q"]]}} : (tensor<{output_shape}xf32>, tensor<f32>, tensor<{element}>) -> tensor<{output_shape}x{element}>
    return %quantized{', %dq' if shared else ''} : tensor<{output_shape}x{element}>{f', tensor<{input_shape}xf32>' if shared else ''}''')

    def test_quantized_space_to_depth(self):
        for block in (2, 3, 4):
            for element in ('ui8', 'i8', 'ui16', 'i16'):
                with self.subTest(block=block, element=element):
                    output = self.convert(self.quantized_space_to_depth(block=block, element=element), generic=True)
                    self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
                    self.assertNotIn('"xir.space_to_depth"', output)
                    self.assertNotIn('"xir.dequantize_linear"', output)
                    self.assertIn(f'kernel = [{block}, {block}]', output)
                    self.assertIn(f'strides = [{block}, {block}]', output)
                    self.assertIn('w_scale = [1.000000e+00 : f32]', output)
                    self.assertIn('w_zero_point = [0 : i32]', output)
                    self.assertIn('ResultNames = [["output_q"]]', output)

    def test_quantized_space_to_depth_shared_input(self):
        output = self.convert(self.quantized_space_to_depth(shared=True), generic=True)
        self.assertEqual(output.count('"xir.qlinear_conv2d"'), 1)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)

    def test_quantized_space_to_depth_shared_output_preserved(self):
        text = self.quantized_space_to_depth(shared=True).replace('return %quantized, %dq', 'return %quantized, %ot')
        text = text.replace('tensor<1x3x4x6xf32>) {', 'tensor<1x12x2x3xf32>) {', 1)
        text = text.replace('return %quantized, %ot : tensor<1x12x2x3xui8>, tensor<1x3x4x6xf32>', 'return %quantized, %ot : tensor<1x12x2x3xui8>, tensor<1x12x2x3xf32>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.space_to_depth"', output)
        self.assertNotIn('"xir.qlinear_conv2d"', output)

    def test_quantized_space_to_depth_unhandled_preserved(self):
        cases = [self.quantized_space_to_depth(block=5),
                 self.quantized_space_to_depth(channels=65),
                 self.quantized_space_to_depth().replace('saturate = 1', 'saturate = 0'),
                 self.quantized_space_to_depth().replace('dense<0.25>', 'dense<0.0>'),
                 self.quantized_space_to_depth().replace('dense<0.25>', 'dense<3.0e38>')]
        for text in cases:
            with self.subTest(text=text):
                output = self.convert(text, generic=True)
                self.assertIn('"xir.space_to_depth"', output)
                self.assertNotIn('"xir.qlinear_conv2d"', output)

    def test_quantized_conv_scalar_weight_parameters(self):
        text = self.quantized_conv_layout().replace('dense<[0.5, 0.25]>', 'dense<0.5>').replace('dense<[1, 2]>', 'dense<1>').replace('tensor<2xf32>', 'tensor<f32>').replace('tensor<2xi8>', 'tensor<i8>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.qlinear_conv2d"', output)
        self.assertIn('w_scale = [5.000000e-01 : f32]', output)

    def test_quantized_conv_asymmetric_layout(self):
        text = self.quantized_conv_layout()
        text = text.replace('tensor<1x2x2x3x', 'tensor<1x2x3x4x')
        text = text.replace('tensor<1x2x3x2x', 'tensor<1x3x4x2x')
        text = text.replace('tensor<1x2x2x2x', 'tensor<1x2x3x3x')
        text = text.replace('-> tensor<1x2x3x3xf32>', '-> tensor<1x3x3x2xf32>', 1)
        text = text.replace('(tensor<1x2x3x3xf32>)', '(tensor<1x3x3x2xf32>)')
        output = self.convert(text, generic=True)
        self.assertRegex(output, r'"xir.qlinear_conv2d".*\(tensor<1x3x4x2xui8>, tensor<2x1x2x2xi8>\) -> tensor<1x3x3x2xui8>')
        self.assertRegex(output, r'"xir.transpose".*\(tensor<1x3x3x2xui8>\) -> tensor<1x2x3x3xui8>')

    def constant_dq_transpose(self, axis=0, element="i8", shared=False):
        result = "(tensor<1x2xf32>, tensor<2x3xf32>)" if shared else "tensor<1x2xf32>"
        returned = "return %result, %dequant : tensor<1x2xf32>, tensor<2x3xf32>" if shared else "return %result : tensor<1x2xf32>"
        return module("%input: tensor<1x3xf32>", result, f"""%weights = hip.constant {{value = dense<[[0, 1, 2], [3, 4, 5]]> : tensor<2x3x{element}>}} : tensor<2x3x{element}>
    %scale = hip.constant {{value = dense<[1.0, 2.0]> : tensor<2xf32>}} : tensor<2xf32>
    %zero = hip.constant {{value = dense<[1, 2]> : tensor<2x{element}>}} : tensor<2x{element}>
    %init = tensor.empty() : tensor<2x3xf32>
    %dequant = hip.dequantize_linear(%ctx) ins(%weights, %scale : tensor<2x3x{element}>, tensor<2xf32>) zero_point(%zero : tensor<2x{element}>) outs(%init : tensor<2x3xf32>) {{axis = {axis} : i64, block_size = 0 : i64, ResultNames = [["weights"]]}} : tensor<2x3xf32>
    %trans_init = tensor.empty() : tensor<3x2xf32>
    %transposed = hip.transpose(%ctx) ins(%dequant : tensor<2x3xf32>) outs(%trans_init : tensor<3x2xf32>) {{perm = [1, 0], ResultNames = [["transposed"]]}} : tensor<3x2xf32>
    %result = "xir.matmul"(%input, %transposed) {{transpose_a = false, transpose_b = false}} : (tensor<1x3xf32>, tensor<3x2xf32>) -> tensor<1x2xf32>
    {returned}""")

    def test_constant_dequant_transpose_weights_preserved(self):
        for axis in (0, -2):
            for element in ("i8", "ui8", "i16", "ui16"):
                with self.subTest(axis=axis, element=element):
                    output = self.convert(self.constant_dq_transpose(axis, element), generic=True)
                    self.assertIn('"xir.transpose"', output)
                    self.assertIn(f"dense<[[0, 1, 2], [3, 4, 5]]> : tensor<2x3x{element}>", output)
                    self.assertRegex(output, r'"xir.dequantize_linear".*axis = 0 : si64')
                    self.assertIn('ResultNames = [["transposed"]]', output)

    def test_constant_dequant_transpose_shared_user(self):
        output = self.convert(self.constant_dq_transpose(shared=True), generic=True)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('"xir.transpose"', output)
        self.assertIn('dense<[[0, 1, 2], [3, 4, 5]]> : tensor<2x3xi8>', output)
        self.assertNotIn('dense<[[0, 3], [1, 4], [2, 5]]>', output)

    def test_constant_dequant_transpose_rank_three(self):
        text = self.constant_dq_transpose()
        text = text.replace('dense<[[0, 1, 2], [3, 4, 5]]>',
                            'dense<[[[0, 1], [2, 3], [4, 5]], [[6, 7], [8, 9], [10, 11]]]>')
        text = text.replace('tensor<2x3x', 'tensor<2x3x2x')
        text = text.replace('tensor<3x2x', 'tensor<2x2x3x')
        text = text.replace('perm = [1, 0]', 'perm = [2, 0, 1]')
        text = text.replace('tensor<1x3xf32>', 'tensor<2x1x2xf32>')
        text = text.replace('tensor<1x2xf32>', 'tensor<2x1x3xf32>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.transpose"', output)
        self.assertIn('dense<[[[0, 1], [2, 3], [4, 5]], [[6, 7], [8, 9], [10, 11]]]>', output)
        self.assertRegex(output, r'"xir.dequantize_linear".*axis = 0 : si64')

    def test_dequant_transpose_nonconstant_weights_preserved(self):
        text = self.constant_dq_transpose().replace('%input: tensor<1x3xf32>', '%input: tensor<1x3xf32>, %weights: tensor<2x3xi8>')
        text = text.replace('%weights = hip.constant {value = dense<[[0, 1, 2], [3, 4, 5]]> : tensor<2x3xi8>} : tensor<2x3xi8>', '')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.transpose"', output)
        self.assertRegex(output, r'"xir.dequantize_linear".*axis = 0 : si64')

    def test_dequant_transpose_activation_preserved(self):
        text = self.constant_dq_transpose()
        text = text.replace('%input: tensor<1x3xf32>', '%input: tensor<2x1xf32>')
        text = text.replace('"xir.matmul"(%input, %transposed)', '"xir.matmul"(%transposed, %input)')
        text = text.replace('(tensor<1x3xf32>, tensor<3x2xf32>)', '(tensor<3x2xf32>, tensor<2x1xf32>)')
        text = text.replace('tensor<1x2xf32>', 'tensor<3x1xf32>')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.transpose"', output)

    def unit_transpose_reshape(self, quantized=True, shared=False, nonunit=False,
                               per_axis=False, reshape_attribute=""):
        source = "1x2x3x4" if nonunit else "1x1x1x4"
        transposed = "1x4x2x3" if nonunit else "1x4x1x1"
        result_shape = "1x24" if nonunit else "1x4"
        source_type = f"tensor<{source}xf32>"
        transposed_type = f"tensor<{transposed}xf32>"
        result_type = f"tensor<{result_shape}xf32>"
        returns = f"({result_type}, {transposed_type})" if shared else result_type
        parameter_shape = "4x" if per_axis else ""
        scalar_type = f"tensor<{parameter_shape}f32>"
        zero_type = f"tensor<{parameter_shape}ui8>"
        body = f"""%init = tensor.empty() : {transposed_type}
    %transposed = hip.transpose(%ctx) ins(%input : {source_type}) outs(%init : {transposed_type}) {{perm = [0, 3, 1, 2], ResultNames = [["transposed"]]}} : {transposed_type}"""
        if quantized:
            body += f"""
    %scale = hip.constant {{value = dense<0.25> : {scalar_type}}} : {scalar_type}
    %zero = hip.constant {{value = dense<12> : {zero_type}}} : {zero_type}
    %quant_init = tensor.empty() : tensor<{transposed}xui8>
    %quantized = hip.quantize_linear(%ctx) ins(%transposed, %scale : {transposed_type}, {scalar_type}) zero_point(%zero : {zero_type}) outs(%quant_init : tensor<{transposed}xui8>) {{axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64, ResultNames = [["quantized"]]}} : tensor<{transposed}xui8>
    %dequantized = hip.dequantize_linear(%ctx) ins(%quantized, %scale : tensor<{transposed}xui8>, {scalar_type}) zero_point(%zero : {zero_type}) outs(%init : {transposed_type}) {{axis = 1 : i64, block_size = 0 : i64, ResultNames = [["dequantized"]]}} : {transposed_type}"""
        value = "%dequantized" if quantized else "%transposed"
        body += f"""
    %result = "xir.reshape"({value}) {{shape = [1 : i32, {24 if nonunit else 4} : i32], ResultNames = [["reshaped"]]{reshape_attribute}}} : ({transposed_type}) -> {result_type}
    """
        body += f"return %result, {value} : {result_type}, {transposed_type}" if shared else f"return %result : {result_type}"
        return module(f"%input: {source_type}", returns, body)

    def shared_terminal_dequantize(self, element="ui8", copies=2, extent=6,
                                  scale="0.25", zero="0", extra="", first_extra="",
                                  second_scale=False, second_input=False,
                                  axis=1, shared=False, lineage=False, flat=False):
        source = f"tensor<1x{extent}x{element}>"
        target = f"tensor<1x{extent}xf32>"
        body = f'''%scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %other_scale = "xir.const"() {{value = dense<0.5> : tensor<f32>}} : () -> tensor<f32>
'''
        for index in range(copies):
            aliases = f'"output{index}"' if flat else f'["output{index}"]'
            if lineage and index:
                aliases = f'["output{index}", ["Reshape", [6 : i64], [1 : i64, 6 : i64]]]'
            operand = "%other" if second_input and index else "%input"
            parameter = "%other_scale" if second_scale and index else "%scale"
            body += f'''%result{index} = "xir.dequantize_linear"({operand}, {parameter}, %zero) {{axis = {axis if index else 1} : si64, ResultNames = [{aliases}]{extra if index else first_extra}}} : ({source}, tensor<f32>, tensor<{element}>) -> {target}\n'''
        values = [f"%result{index}" for index in range(copies)]
        if shared:
            body += f'''%other_result = "xir.add"(%result0, %result0) : ({target}, {target}) -> {target}\n'''
            values.append("%other_result")
        body += "return " + ", ".join(values) + " : " + ", ".join([target] * len(values))
        arguments = f"%input: {source}" + (f", %other: {source}" if second_input else "")
        return module(arguments, "(" + ", ".join([target] * len(values)) + ")", body)

    def test_shared_terminal_dequantize(self):
        for element in ("ui8", "i8", "ui16", "i16"):
            for copies in (2, 3):
                for flat in (False, True):
                    with self.subTest(element=element, copies=copies, flat=flat):
                        output = self.convert(self.shared_terminal_dequantize(element=element, copies=copies, flat=flat), generic=True)
                        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
                        for index in range(copies):
                            self.assertIn(f'"output{index}"', output)
                        returns = next(line for line in output.splitlines() if '"func.return"' in line)
                        values = re.findall(r'%\w+', returns.split(')')[0])
                        self.assertEqual(len(values), copies)
                        self.assertEqual(len(set(values)), 1)

    def test_shared_terminal_dequantize_guards(self):
        variants = [dict(extra=extra) for extra in (", xmc.no_fold", ", protected = true", ", tiling_ofm_shape = [1 : i32, 6 : i32]")]
        variants += [dict(first_extra=", xmc.no_fold"), dict(second_scale=True),
                     dict(second_input=True), dict(axis=0), dict(shared=True), dict(lineage=True)]
        for arguments in variants:
            with self.subTest(arguments=arguments):
                output = self.convert(self.shared_terminal_dequantize(**arguments), generic=True)
                self.assertEqual(output.count('"xir.dequantize_linear"'), 2)

    def shared_inverse_transpose(self, shape=(1, 2, 3, 4), perm=(0, 3, 1, 2), element="ui8", extra="", inner_extra="", other_name="shared", shared_inner=False, copies=2):
        source = "tensor<" + "x".join(map(str, shape)) + "x" + element + ">"
        target = "tensor<" + "x".join(str(shape[axis]) for axis in perm) + "x" + element + ">"
        inverse = tuple(perm.index(axis) for axis in range(len(perm)))
        attributes = lambda values: ", ".join(str(value) + " : i32" for value in values)
        body = f'''%inner = "xir.transpose"(%input) {{perms = [{attributes(perm)}], ResultNames = [["original"]]{inner_extra}}} : ({source}) -> {target}\n'''
        for index in range(copies):
            name = "shared" if index == 0 else other_name
            body += f'''%branch{index} = "xir.transpose"(%inner) {{perms = [{attributes(inverse)}], ResultNames = [["{name}"]]{extra}}} : ({target}) -> {source}\n'''
        values = [f"%branch{index}" for index in range(copies)]
        result_types = [source] * copies
        if shared_inner:
            values.append("%inner")
            result_types.append(target)
        body += "return " + ", ".join(values) + " : " + ", ".join(result_types)
        return module(f"%input: {source}", "(" + ", ".join(result_types) + ")", body)

    def test_shared_inverse_transpose(self):
        for element in ("ui8", "i8", "ui16", "i16"):
            for copies in (2, 3):
                with self.subTest(element=element, copies=copies):
                    output = self.convert(self.shared_inverse_transpose(element=element, copies=copies), generic=True)
                    self.assertEqual(output.count('"xir.transpose"'), 2)
                    self.assertEqual(output.count('"xir.reshape"'), 1)
                    self.assertRegex(output, r'"xir.reshape".*ResultNames = \[\["shared"\]\].*xmc.no_fold')
                    returns = next(line for line in output.splitlines() if '"func.return"' in line)
                    values = re.findall(r'%\w+', returns.split(')')[0])
                    self.assertEqual(len(set(values)), 1)
                    self.assertEqual(len(values), copies)

    def test_shared_inverse_transpose_guards(self):
        texts = [self.shared_inverse_transpose(element=element) for element in ("f32", "i32", "i64")]
        texts += [self.shared_inverse_transpose(extra=extra) for extra in (", protected = true", ", xmc.no_fold")]
        texts += [self.shared_inverse_transpose(inner_extra=", xmc.no_fold"),
                  self.shared_inverse_transpose(other_name="different"),
                  self.shared_inverse_transpose(shared_inner=True),
                  self.shared_inverse_transpose(copies=1)]
        for text in texts:
            with self.subTest(text=text):
                output = self.convert(text, generic=True)
                self.assertNotIn('"xir.reshape"', output)

    def integer_singleton_transpose(self, shape=(1, 150, 1), perm=(1, 0, 2), element="i32", extra="", shared=False):
        source = "tensor<" + "x".join(map(str, shape)) + "x" + element + ">"
        target = "tensor<" + "x".join(str(shape[axis]) for axis in perm) + "x" + element + ">"
        returns = f"({target}, {source})" if shared else target
        body = f'''%result = "xir.transpose"(%input) {{perms = [{", ".join(str(axis) + " : i32" for axis in perm)}], ResultNames = [["mask_transposed"]]{extra}}} : ({source}) -> {target}
    return %result{", %input" if shared else ""} : {target}{", " + source if shared else ""}'''
        return module(f"%input: {source}", returns, body)

    def test_integer_singleton_transpose(self):
        for element in ("i32", "ui32", "i64", "ui64"):
            for shape, perm in (((1, 150, 1), (1, 0, 2)), ((2, 1, 3, 1), (1, 0, 3, 2))):
                with self.subTest(element=element, shape=shape):
                    output = self.convert(self.integer_singleton_transpose(shape, perm, element), generic=True)
                    self.assertNotIn('"xir.transpose"', output)
                    self.assertIn('"xir.reshape"', output)
                    self.assertIn('ResultNames = [["mask_transposed"]]', output)

    def test_integer_singleton_transpose_shared(self):
        output = self.convert(self.integer_singleton_transpose(shared=True), generic=True)
        self.assertNotIn('"xir.transpose"', output)
        self.assertRegex(output, r'"func.return".*tensor<150x1x1xi32>, tensor<1x150x1xi32>')

    def test_integer_singleton_transpose_guards(self):
        texts = [self.integer_singleton_transpose(element=element) for element in ("i8", "ui8", "i16", "ui16", "f32")]
        texts += [self.integer_singleton_transpose(extra=extra) for extra in (", xmc.no_fold", ", protected = true", ", tiling_ifm_shape = [1, 150, 1]")]
        texts += [self.integer_singleton_transpose((2, 1, 3), (2, 1, 0)), self.integer_singleton_transpose((2, 1, 2), (2, 1, 0))]
        for text in texts:
            with self.subTest(text=text):
                output = self.convert(text, generic=True)
                self.assertIn('"xir.transpose"', output)

    def test_unit_transpose_reshape_preserves_quantization(self):
        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                output = self.convert(self.unit_transpose_reshape(quantized), generic=True)
                self.assertNotIn('"xir.transpose"', output)
                self.assertEqual(output.count('"xir.quantize_linear"'), int(quantized))
                self.assertEqual(output.count('"xir.dequantize_linear"'), int(quantized))
                self.assertRegex(output, r'"xir.reshape".*\(tensor<1x1x1x4xf32>\) -> tensor<1x4xf32>')
                self.assertIn('ResultNames = [["reshaped"]]', output)

    def test_unit_transpose_reshape_shared_quantization(self):
        output = self.convert(self.unit_transpose_reshape(shared=True), generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 1)
        self.assertEqual(output.count('"xir.quantize_linear"'), 2)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 2)
        self.assertRegex(output, r'"xir.reshape".*\(tensor<1x1x1x4xf32>\) -> tensor<1x4xf32>')
        self.assertIn('["Transpose", [1, 4, 1, 1], [0, 2, 3, 1], [1, 1, 1, 4]]', output)

    def test_unit_transpose_reshape_nonunit_order_preserved(self):
        output = self.convert(self.unit_transpose_reshape(nonunit=True), generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 1)
        self.assertRegex(output, r'"xir.reshape".*\(tensor<1x4x2x3xf32>\) -> tensor<1x24xf32>')

    def test_unit_transpose_reshape_matrix_layout_preserved(self):
        text = self.unit_transpose_reshape()
        text = text.replace('tensor<1x1x1x4x', 'tensor<1x2x1x4x')
        text = text.replace('tensor<1x4x1x1x', 'tensor<1x1x2x4x')
        text = text.replace('tensor<1x4xf32>', 'tensor<1x8xf32>')
        text = text.replace('perm = [0, 3, 1, 2]', 'perm = [0, 2, 1, 3]')
        text = text.replace('shape = [1 : i32, 4 : i32]', 'shape = [1 : i32, 8 : i32]')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.transpose"', output)
        self.assertRegex(output, r'"xir.reshape".*\(tensor<1x1x2x4xf32>\) -> tensor<1x8xf32>')

    def test_unit_transpose_reshape_per_axis_preserved(self):
        output = self.convert(self.unit_transpose_reshape(per_axis=True), generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 1)
        self.assertEqual(output.count('"xir.quantize_linear"'), 1)

    def test_unit_transpose_reshape_protected_attributes(self):
        for attribute in (", xmc.no_fold", ", tiling_ifm_shape = [1, 4, 1, 1]", ", tiling_ofm_shape = [1, 4]"):
            with self.subTest(attribute=attribute):
                output = self.convert(self.unit_transpose_reshape(reshape_attribute=attribute), generic=True)
                self.assertIn('"xir.transpose"', output)

    def shared_dequantize_view(self, storage="ui8", existing=True, earlier=False,
                               vector=False, extra_use=False, scale="0.25"):
        integer_type = f"tensor<1x3x2x4x{storage}>"
        moved_integer = f"tensor<1x2x4x3x{storage}>"
        float_type = "tensor<1x3x2x4xf32>"
        moved_float = "tensor<1x2x4x3xf32>"
        prefix = "3x" if vector else ""
        scale_type = f"tensor<{prefix}f32>"
        zero_type = f"tensor<{prefix}{storage}>"
        operations = [
            f'%scale = "xir.const"() {{value = dense<{scale}> : {scale_type}}} : () -> {scale_type}',
            f'%zero = "xir.const"() {{value = dense<0> : {zero_type}}} : () -> {zero_type}',
            f'%decoded = "xir.dequantize_linear"(%codes, %scale, %zero) {{axis = 1 : si64, ResultNames = [["decoded"]], op_name = "decoded_op"}} : ({integer_type}, {scale_type}, {zero_type}) -> {float_type}',
            f'%float_view = "xir.transpose"(%decoded) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32], ResultNames = [["float_view", "alias"]], op_name = "float_view_op"}} : ({float_type}) -> {moved_float}',
        ]
        results, types = ["%float_view"], [moved_float]
        if existing:
            peer = f'%integer_view = "xir.transpose"(%codes) {{perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32], ResultNames = [["integer_view"]]}} : ({integer_type}) -> {moved_integer}'
            operations.insert(2 if earlier else len(operations), peer)
            results.append("%integer_view")
            types.append(moved_integer)
        if extra_use:
            results.append("%decoded")
            types.append(float_type)
        operations.append(f'return {", ".join(results)} : {", ".join(types)}')
        return module(f"%codes: {integer_type}", f'({", ".join(types)})',
                      "\n    ".join(operations))

    def test_scalar_dequantize_reuses_integer_transpose(self):
        for storage in ["ui8", "i8", "ui16", "i16"]:
            for earlier in [False, True]:
                with self.subTest(storage=storage, earlier=earlier):
                    output = self.convert(self.shared_dequantize_view(
                        storage=storage, earlier=earlier), generic=True)
                    self.assertEqual(output.count('"xir.transpose"'), 1)
                    self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
                    self.assertIn('ResultNames = [["float_view", "alias"]]', output)
                    self.assertIn('op_name = "float_view_op"', output)
                    self.assertNotIn('op_name = "decoded_op"', output)
                    self.assertIn('ResultNames = [["integer_view"]]', output)
                    self.assertNotIn('"MultiUseConflict"', output)

    def test_shared_dequantize_preserves_other_users(self):
        output = self.convert(self.shared_dequantize_view(extra_use=True), generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 1)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 2)
        self.assertIn('ResultNames = [["decoded"]]', output)
        self.assertEqual(output.count('op_name = "decoded_op"'), 1)
        self.assertEqual(output.count('op_name = "float_view_op"'), 1)

    def test_shared_dequantize_does_not_create_integer_view(self):
        output = self.convert(self.shared_dequantize_view(existing=False), generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 1)
        self.assertIn('ResultNames = [["decoded"]]', output)

    def test_shared_dequantize_preserves_protected_operations(self):
        for name in ["decoded", "float_view", "integer_view"]:
            for attribute in ["xmc.no_fold", "tiling_ifm_shape = [1, 3, 2, 4]",
                              'custom.metadata = "keep"']:
                with self.subTest(name=name, attribute=attribute):
                    source = self.shared_dequantize_view()
                    marker = f'ResultNames = [["{name}"'
                    source = source.replace(marker, attribute + ", " + marker)
                    output = self.convert(source, generic=True)
                    self.assertEqual(output.count('"xir.transpose"'), 2)
                    self.assertIn(attribute, output)

    def test_shared_dequantize_rejects_non_scalar_or_wide_storage(self):
        for options in [dict(vector=True), dict(storage="i32")]:
            with self.subTest(options=options):
                output = self.convert(self.shared_dequantize_view(**options), generic=True)
                self.assertEqual(output.count('"xir.transpose"'), 2)

    def test_shared_dequantize_rejects_runtime_parameters(self):
        source = self.shared_dequantize_view()
        source = "\n".join(line for line in source.splitlines()
                           if '%scale = "xir.const"' not in line)
        source = source.replace("%ctx: !hip.context,", "%ctx: !hip.context, %scale: tensor<f32>,")
        output = self.convert(source, generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 2)

    def test_shared_dequantize_rejects_nonpositive_or_nonfinite_scale(self):
        for scale in ["0.0", "-0.25", "0x7F800000", "0x7FC00000", "0x00000001"]:
            with self.subTest(scale=scale):
                output = self.convert(self.shared_dequantize_view(scale=scale), generic=True)
                self.assertEqual(output.count('"xir.transpose"'), 2)

    def test_shared_dequantize_rejects_different_permutation(self):
        source = self.shared_dequantize_view().replace(
            'perms = [0 : i32, 2 : i32, 3 : i32, 1 : i32], ResultNames = [["integer_view"]]',
            'perms = [0 : i32, 3 : i32, 2 : i32, 1 : i32], ResultNames = [["integer_view"]]'
        ).replace("tensor<1x2x4x3xui8>", "tensor<1x4x2x3xui8>")
        output = self.convert(source, generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 2)

    def test_shared_dequantize_unnamed_output_does_not_inherit_input_name(self):
        source = self.shared_dequantize_view().replace(
            ', ResultNames = [["float_view", "alias"]], op_name = "float_view_op"', "")
        output = self.convert(source, generic=True)
        self.assertEqual(output.count('"xir.transpose"'), 1)
        self.assertNotIn('"decoded"', output)
        self.assertNotIn('"decoded_op"', output)

    def test_shared_dequantize_is_idempotent(self):
        output = self.convert(self.shared_dequantize_view(), generic=True)
        rerun = output.replace('function_type = (', 'function_type = (!hip.context, ', 1)
        rerun = rerun.replace('^bb0(', '^bb0(%ctx: !hip.context, ', 1)
        repeated = self.convert(rerun, generic=True)
        self.assertEqual(repeated.count('"xir.transpose"'), 1)
        self.assertEqual(repeated.count('"xir.dequantize_linear"'), 1)
        self.assertNotIn('"MultiUseConflict"', repeated)

    def convert(self, text, generic=False):
        result = subprocess.run(
            [str(TOOL), "--convert-hip-to-xir"]
            + (["--mlir-print-op-generic"] if generic else []),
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

    def test_tensor_shape_operations(self):
        text = module("%input: tensor<2x3x4xf32>", "tensor<6x2x2xf32>", """%flat = tensor.collapse_shape %input [[0, 1, 2]] : tensor<2x3x4xf32> into tensor<24xf32>
    %result = tensor.expand_shape %flat [[0, 1, 2]] output_shape [6, 2, 2] {ResultNames = [["reshaped"]]} : tensor<24xf32> into tensor<6x2x2xf32>
    return %result : tensor<6x2x2xf32>""")
        output = self.convert(text, generic=True)
        self.assertIn('"xir.reshape"', output)
        self.assertIn('ResultNames = [["reshaped"]]', output)
        self.assertIn("shape = [6 : i32, 2 : i32, 2 : i32]", output)
        self.assertNotIn("tensor.collapse_shape", output)
        self.assertNotIn("tensor.expand_shape", output)

    def test_static_tensor_slice(self):
        text = module("%input: tensor<2x3x7xf32>", "tensor<3x3xf32>", """%result = tensor.extract_slice %input[1, 0, 1] [1, 3, 3] [1, 1, 2] : tensor<2x3x7xf32> to tensor<3x3xf32>
    return %result : tensor<3x3xf32>""")
        output = self.convert(text, generic=True)
        self.assertIn('"xir.strided_slice"', output)
        self.assertIn('"xir.reshape"', output)
        self.assertIn("begin = [1 : i32, 0 : i32, 1 : i32]", output)
        self.assertIn("end = [2 : i32, 3 : i32, 7 : i32]", output)
        self.assertIn("strides = [1 : i32, 1 : i32, 2 : i32]", output)

    def test_reshaped_empty_destination(self):
        text = module("%input: tensor<1x2x3x1xf32>", "tensor<1x2x3x1xf32>", '''%empty = tensor.empty() : tensor<1x2x3xf32>
    %init = tensor.expand_shape %empty [[0], [1], [2, 3]] output_shape [1, 2, 3, 1] : tensor<1x2x3xf32> into tensor<1x2x3x1xf32>
    %result = hip.sigmoid(%ctx) ins(%input : tensor<1x2x3x1xf32>) outs(%init : tensor<1x2x3x1xf32>) : tensor<1x2x3x1xf32>
    return %result : tensor<1x2x3x1xf32>''')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.sigmoid"', output)
        self.assertNotIn('"xir.reshape"', output)
        text = text.replace('%empty = tensor.empty() : tensor<1x2x3xf32>', '%empty = "xir.const"() {value = dense<0.0> : tensor<1x2x3xf32>} : () -> tensor<1x2x3xf32>')
        self.preserve(text, '"hip.sigmoid"')

    def gelu(self, approximate="none", element="f32", extra="", shape="2x3"):
        tensor = f"tensor<{shape}x{element}>"
        return module(f"%input: {tensor}", tensor, f'''%init = tensor.empty() : {tensor}
    %result = hip.gelu(%ctx) ins(%input : {tensor}) outs(%init : {tensor}) {{approximate = "{approximate}", ResultNames = [["gelu_result"]]{extra}}} : {tensor}
    return %result : {tensor}''')

    def test_gelu(self):
        for mode in ("none", "tanh"):
            for element in ("f32", "f16", "bf16"):
                with self.subTest(mode=mode, element=element):
                    output = self.convert(self.gelu(mode, element), generic=True)
                    self.assertIn('"xir.gelu"', output)
                    self.assertIn(f'approximate = "{mode}"', output)
                    self.assertIn('ResultNames = [["gelu_result"]]', output)

    def test_gelu_guards(self):
        for options in (dict(approximate="fast"), dict(extra=", extra = true"), dict(element="i32")):
            with self.subTest(options=options):
                self.preserve(self.gelu(**options), '"hip.gelu"')

    def test_unary_activations(self):
        for operation in ("sigmoid", "tanh", "reciprocal", "leaky_relu", "sin", "cos", "sqrt"):
            for element in ("f32", "f16", "bf16"):
                with self.subTest(operation=operation, element=element):
                    tensor = f"tensor<2x3x{element}>"
                    attributes = "{alpha = 0.2 : f64}" if operation == "leaky_relu" else ""
                    text = module(f"%input: {tensor}", tensor, f"""%init = tensor.empty() : {tensor}
    %result = hip.{operation}(%ctx) ins(%input : {tensor}) outs(%init : {tensor}) {attributes} : {tensor}
    return %result : {tensor}""")
                    output = self.convert(text, generic=True)
                    self.assertIn(f'"xir.{operation}"', output)
                    if operation == "leaky_relu":
                        self.assertIn("alpha = 2.000000e-01 : f32", output)

    def test_activation_unknown_attribute_preserved(self):
        text = module("%input: tensor<2x3xf32>", "tensor<2x3xf32>", """%init = tensor.empty() : tensor<2x3xf32>
    %result = hip.sigmoid(%ctx) ins(%input : tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) {extra = true} : tensor<2x3xf32>
    return %result : tensor<2x3xf32>""")
        self.preserve(text, '"hip.sigmoid"')
        self.preserve(text.replace("f32", "i32").replace(" {extra = true}", ""), '"hip.sigmoid"')

    def trig(self, operation="sin", shape="2x3", element="f32", extra=""):
        tensor = f"tensor<{shape + 'x' if shape else ''}{element}>"
        return module(f"%input: {tensor}", tensor, f'''%init = tensor.empty() : {tensor}
    %result = hip.{operation}(%ctx) ins(%input : {tensor}) outs(%init : {tensor}) {{ResultNames = [["trig_result"]]{extra}}} : {tensor}
    return %result : {tensor}''')

    def test_trig_shapes_and_names(self):
        for operation in ("sin", "cos"):
            for shape in ("", "5", "2x3", "2x3x4", "1x2x3x4"):
                with self.subTest(operation=operation, shape=shape):
                    output = self.convert(self.trig(operation, shape), generic=True)
                    self.assertIn(f'"xir.{operation}"', output)
                    self.assertIn('ResultNames = [["trig_result"]]', output)
                    self.assertNotIn('"xir.transpose"', output)
                    self.assertNotIn('"xir.reshape"', output)

    def test_trig_unsupported_attributes_and_types(self):
        for operation in ("sin", "cos"):
            for text in (self.trig(operation, extra=", unknown = true"),
                         self.trig(operation, element="i32")):
                with self.subTest(operation=operation, text=text):
                    self.preserve(text, f'"hip.{operation}"')

    def test_miopen_softmax_last_axis(self):
        for shape, axis in (("4", 0), ("2x3", 1), ("2x3x4", 2)):
            for element in ("f32", "f16", "bf16"):
                with self.subTest(shape=shape, element=element):
                    tensor = f"tensor<{shape}x{element}>"
                    text = module(f"%input: {tensor}", tensor, f"""%init = tensor.empty() : {tensor}
    %result = hip.miopen.softmax(%ctx) ins(%input : {tensor}) outs(%init : {tensor}) -> {tensor}
    return %result : {tensor}""")
                    output = self.convert(text, generic=True)
                    self.assertIn('"xir.softmax"', output)
                    self.assertIn(f"axis = {axis} : si64", output)
                    self.assertNotIn('"hip.miopen.softmax"', output)

    def test_miopen_softmax_unknown_attribute_preserved(self):
        text = module("%input: tensor<2x3xf32>", "tensor<2x3xf32>", """%init = tensor.empty() : tensor<2x3xf32>
    %result = hip.miopen.softmax(%ctx) ins(%input : tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) {extra = true} -> tensor<2x3xf32>
    return %result : tensor<2x3xf32>""")
        self.preserve(text, '"hip.miopen.softmax"')

    def test_instance_norm(self):
        text = module("%input: tensor<2x3x4x5xf32>, %scale: tensor<3xf32>, %bias: tensor<3xf32>", "tensor<2x3x4x5xf32>", """%init = tensor.empty() : tensor<2x3x4x5xf32>
    %result = hip.instance_norm(%ctx) ins(%input, %scale, %bias : tensor<2x3x4x5xf32>, tensor<3xf32>, tensor<3xf32>) outs(%init : tensor<2x3x4x5xf32>) {epsilon = 0.0001 : f32} : tensor<2x3x4x5xf32>
    return %result : tensor<2x3x4x5xf32>""")
        output = self.convert(text, generic=True)
        self.assertIn('"xir.instancenorm"', output)
        self.assertIn("epsilon = 9.99999974E-5 : f32", output)
        self.assertNotIn("xir.transpose", output)

    def reduction(self, operation="reduce_sum", axes="[-1]", count=1,
                  shape="2x3", keep=0, extra="", element="f32", dynamic=False):
        result = f"tensor<{shape + 'x' if shape else ''}{element}>"
        source = f"tensor<2x3x4x{element}>"
        arguments = f"%input: {source}"
        constant = f"%axes = hip.constant {{value = dense<{axes}> : tensor<{count}xi64>}} : tensor<{count}xi64>"
        if dynamic:
            arguments += f", %axes: tensor<{count}xi64>"
            constant = ""
        return module(arguments, result, f"""{constant}
    %init = tensor.empty() : {result}
    %result = hip.{operation}(%ctx) ins(%input, %axes : {source}, tensor<{count}xi64>) outs(%init : {result}) {{keepdims = {keep} : i64, noop_with_empty_axes = 1 : i64, ResultNames = [["reduced"]]{extra}}} : {result}
    return %result : {result}""")

    def l2_rms_norm(self, shape="1x1x40x64", scale_shape="64", scale="0.125",
                    axis=-1, epsilon="0.0", stash=1, element="f32", extra="",
                    dynamic_scale=False):
        tensor = f"tensor<{shape}x{element}>"
        scale_type = f"tensor<{scale_shape}x{element}>"
        arguments = f"%input: {tensor}"
        constant = f"%scale = hip.constant {{value = dense<{scale}> : {scale_type}}} : {scale_type}"
        if dynamic_scale:
            arguments += f", %scale: {scale_type}"
            constant = ""
        return module(arguments, tensor, f"""{constant}
    %init = tensor.empty() : {tensor}
    %result = hip.rms_norm(%ctx) ins(%input, %scale : {tensor}, {scale_type}) outs(%init : {tensor}) {{axis = {axis} : i64, epsilon = {epsilon} : f32, stash_type = {stash} : i64, ResultNames = [["normalized"]]{extra}}} : {tensor}
    return %result : {tensor}""")

    def test_l2_rms_norm(self):
        for shape, width, scale, axis, expected_axis in (
            ("64", "64", "0.125", -1, 0),
            ("2x64", "64", "0.125", 1, 1),
            ("1x1x40x64", "64", "0.125", -1, 3),
            ("1x1x40x64", "64", "0.125", 3, 3),
            ("2x4", "4", "0.5", -1, 1),
            ("2x16", "16", "0.25", -1, 1),
            ("2x256", "256", "0.0625", -1, 1),
            ("2x1", "1", "1.0", -1, 1),
        ):
            with self.subTest(shape=shape, axis=axis):
                output = self.convert(self.l2_rms_norm(shape, width, scale, axis),
                                      generic=True)
                self.assertIn('"xir.l2_normalize"', output)
                self.assertIn(f"axis = {expected_axis} : i32", output)
                self.assertIn("epsilon = 0.000000e+00 : f64", output)
                self.assertIn('ResultNames = [["normalized"]]', output)

    def test_non_l2_rms_norm_preserved(self):
        for options in (
            dict(epsilon="1.0e-12"), dict(epsilon="-1.0"),
            dict(epsilon="0x7FC00000"), dict(epsilon="0x7F800000"),
            dict(scale="0.25"), dict(scale="0x3E000001"),
            dict(scale="-0.125"), dict(scale="0.0"),
            dict(scale="0x7FC00000"), dict(scale="0x7F800000"),
            dict(axis=0), dict(axis=-2), dict(axis=4), dict(axis=-5),
            dict(stash=0), dict(stash=2), dict(dynamic_scale=True),
            dict(extra=", extra = true"), dict(scale_shape="1x64"),
            dict(element="f16"), dict(element="bf16"),
            dict(shape="2x2", scale_shape="2", scale="0.70710677"),
            dict(shape="2x9", scale_shape="9", scale="0.33333334"),
            dict(shape="2x4", scale_shape="4", scale="[0.5, 0.5, 0.5, 0.25]"),
        ):
            with self.subTest(options=options):
                output = self.partial(self.l2_rms_norm(**options))
                self.assertIn('"hip.rms_norm"', output)
                self.assertNotIn('"xir.l2_normalize"', output)

    def quantized_l2_rms_norm(self, storage="ui8", input_zero=129,
                              output_zero=130, parameter_shape="",
                              input_scale="0.25", output_scale="0.125",
                              interleaved=False, float_output=False):
        tensor = f"tensor<1x1x40x64x{storage}>"
        expressed = "tensor<1x1x40x64xf32>"
        scale_type = f"tensor<{parameter_shape}f32>"
        zero_type = f"tensor<{parameter_shape}{storage}>"
        quant_constants = f"""%ys = hip.constant {{value = dense<{output_scale}> : {scale_type}}} : {scale_type}
    %yz = hip.constant {{value = dense<{output_zero}> : {zero_type}}} : {zero_type}"""
        result_type = f"({tensor}, {expressed})" if float_output else tensor
        returned = (f"return %quant, %norm : {tensor}, {expressed}" if float_output
                    else f"return %quant : {tensor}")
        return module(f"%input: {tensor}", result_type, f"""
    %xs = hip.constant {{value = dense<{input_scale}> : {scale_type}}} : {scale_type}
    %xz = hip.constant {{value = dense<{input_zero}> : {zero_type}}} : {zero_type}
    {'' if interleaved else quant_constants}
    %gain = hip.constant {{value = dense<0.125> : tensor<64xf32>}} : tensor<64xf32>
    %init = tensor.empty() : {expressed}
    %input_float = hip.dequantize_linear(%ctx) ins(%input, %xs : {tensor}, {scale_type}) zero_point(%xz : {zero_type}) outs(%init : {expressed}) {{axis = 3 : i64, block_size = 0 : i64}} : {expressed}
    %norm = hip.rms_norm(%ctx) ins(%input_float, %gain : {expressed}, tensor<64xf32>) outs(%init : {expressed}) {{axis = -1 : i64, epsilon = 0.0 : f32, stash_type = 1 : i64}} : {expressed}
    {quant_constants if interleaved else ''}
    %quant_init = tensor.empty() : {tensor}
    %quant = hip.quantize_linear(%ctx) ins(%norm, %ys : {expressed}, {scale_type}) zero_point(%yz : {zero_type}) outs(%quant_init : {tensor}) {{axis = 3 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64, ResultNames = [["quantized"]]}} : {tensor}
    {returned}""")

    def test_quantized_l2_scale_convention(self):
        for storage, input_zero, output_zero in (
            ("ui8", 129, 130), ("i8", -5, -6),
            ("ui16", 30000, 40000), ("i16", -500, -700),
        ):
            for parameter_shape in ("", "1x"):
                for interleaved in (False, True):
                    with self.subTest(storage=storage, shape=parameter_shape,
                                      interleaved=interleaved):
                        text = self.quantized_l2_rms_norm(
                            storage, input_zero, output_zero, parameter_shape,
                            interleaved=interleaved)
                        output = self.convert(text, generic=True)
                        self.assertIn('"xir.qlinear_l2_normalize"', output)
                        self.assertNotIn('"xir.l2_normalize"', output)
                        self.assertIn("epsilon = 0.000000e+00 : f64", output)
                        self.assertIn('ResultNames = [["quantized"]]', output)
                        for attribute, expected in (("x_scale", 4.0), ("y_scale", 8.0),
                                                     ("x_zero_point", input_zero),
                                                     ("y_zero_point", output_zero)):
                            match = re.search(attribute + r" = \[([^ :]+) : ", output)
                            self.assertIsNotNone(match, output)
                            self.assertEqual(float(match.group(1)), expected)

    def test_quantized_l2_float_user_preserved(self):
        output = self.convert(self.quantized_l2_rms_norm(float_output=True),
                              generic=True)
        self.assertIn('"xir.l2_normalize"', output)
        self.assertIn('"xir.quantize_linear"', output)
        self.assertNotIn('"xir.qlinear_l2_normalize"', output)

    def test_quantized_l2_unsupported_parameters_preserved(self):
        for options in (dict(parameter_shape="64x"), dict(input_scale="1.0e-40"),
                        dict(output_scale="1.0e-40")):
            with self.subTest(options=options):
                output = self.partial(self.quantized_l2_rms_norm(**options))
                self.assertIn('"hip.rms_norm"', output)
                self.assertNotIn('"xir.qlinear_l2_normalize"', output)

    def test_reduction_axes_and_keepdims(self):
        for operation in ("reduce_sum", "reduce_mean", "reduce_max"):
            for axes, count, shape, keep, expected in (
                ("[-1]", 1, "2x3", 0, "[2 : i32]"),
                ("[1]", 1, "2x1x4", 1, "[1 : i32]"),
                ("[-1, 0]", 2, "3", 0, "[0 : i32, 2 : i32]"),
                ("[2, 0, 1]", 3, "", 0, "[0 : i32, 1 : i32, 2 : i32]"),
            ):
                with self.subTest(operation=operation, axes=axes, keep=keep):
                    output = self.convert(self.reduction(operation, axes, count,
                                                         shape, keep), generic=True)
                    self.assertIn('"xir.' + operation.replace("reduce_", "reduction_") + '"', output)
                    self.assertIn("axis = " + expected, output)
                    self.assertIn("keep_dims = " + str(bool(keep)).lower(), output)
                    self.assertIn('ResultNames = [["reduced"]]', output)

    def test_reduction_supported_element_types(self):
        for operation, elements in (("reduce_sum", ("f32", "f16", "bf16", "i32")),
                                    ("reduce_mean", ("f32", "f16", "bf16")),
                                    ("reduce_max", ("f32", "f16", "bf16", "i32"))):
            for element in elements:
                with self.subTest(operation=operation, element=element):
                    self.convert(self.reduction(operation, element=element))

    def test_reduction_cached_axes(self):
        self.convert(self.reduction(extra=", reduced_axes = array<i64: 2>"))
        self.preserve(self.reduction(extra=", reduced_axes = array<i64: 1>"),
                      '"hip.reduce_sum"')

    def test_reduction_unsupported_preserved(self):
        cases = [
            dict(dynamic=True), dict(extra=", extra = true"),
            dict(axes="[3]"), dict(axes="[-4]"),
            dict(axes="[2, -1]", count=2), dict(keep=2),
            dict(shape="2x4"), dict(axes="[]", count=0, shape="2x3x4"),
            dict(operation="reduce_mean", element="i32"),
        ]
        for options in cases:
            with self.subTest(options=options):
                operation = options.get("operation", "reduce_sum")
                output = self.partial(self.reduction(**options))
                self.assertIn('"hip.' + operation + '"', output)
                self.assertNotIn('"xir.reduction_', output)

    def cast_tensor(self, source="i64", target="i32", to=6, shape="2x3", result_shape=None, extra=""):
        result_shape = shape if result_shape is None else result_shape
        source_type = f"tensor<{shape + 'x' if shape else ''}{source}>"
        target_type = f"tensor<{result_shape + 'x' if result_shape else ''}{target}>"
        return module(f"%input: {source_type}", target_type, f'''%init = tensor.empty() : {target_type}
    %result = hip.cast(%ctx) ins(%input : {source_type}) outs(%init : {target_type}) {{to = {to} : i64, ResultNames = [["cast_result"]]{extra}}} : {target_type}
    return %result : {target_type}''')

    def test_cast_tensor(self):
        for source, target, to in (("i64", "i32", 6), ("i32", "i64", 7), ("i32", "f32", 1),
                                   ("i64", "f32", 1), ("f32", "i32", 6), ("i32", "ui8", 2),
                                   ("f32", "f16", 10), ("f16", "f32", 1), ("f32", "bf16", 16)):
            with self.subTest(source=source, target=target, to=to):
                output = self.convert(self.cast_tensor(source, target, to), generic=True)
                self.assertIn('"xir.cast"', output)
                self.assertIn(f'data_type = "{target}"', output)
                self.assertIn('ResultNames = [["cast_result"]]', output)

    def test_cast_integer_storage_signedness(self):
        for target in ("i8", "ui8"):
            for to in (2, 3):
                with self.subTest(target=target, to=to):
                    output = self.convert(self.cast_tensor("i32", target, to), generic=True)
                    self.assertIn(f'data_type = "{target}"', output)

    def test_cast_shapes(self):
        for shape in ("", "7", "2x3x4", "1x2x3x4"):
            with self.subTest(shape=shape):
                output = self.convert(self.cast_tensor(shape=shape), generic=True)
                self.assertNotIn('"xir.reshape"', output)
                self.assertNotIn('"xir.transpose"', output)

    def test_cast_unsupported_preserved(self):
        for options in (dict(to=1), dict(to=999), dict(extra=", extra = true"),
                        dict(result_shape="3x2"), dict(source="i1"),
                        dict(target="f64", to=11)):
            with self.subTest(options=options):
                self.preserve(self.cast_tensor(**options), '"hip.cast"')

    def expand_tensor(self, source=(1, 3), requested=(2, 3), result=(2, 3), element="f32", dynamic=False, extra=""):
        source_type = "tensor<" + "x".join(map(str, (*source, element))) + ">"
        result_type = "tensor<" + "x".join(map(str, (*result, element))) + ">"
        shape_type = f"tensor<{len(requested)}xi64>"
        arguments = f"%input: {source_type}"
        constant = f"%shape = hip.constant {{value = dense<{list(requested)}> : {shape_type}}} : {shape_type}"
        if dynamic:
            arguments += f", %shape: {shape_type}"
            constant = ""
        return module(arguments, result_type, f'''{constant}
    %init = tensor.empty() : {result_type}
    %result = hip.expand(%ctx) ins(%input, %shape : {source_type}, {shape_type}) outs(%init : {result_type}) {{ResultNames = [["expanded"]]{extra}}} : {result_type}
    return %result : {result_type}''')

    def test_expand_tensor(self):
        for source, requested, result in (((1, 3), (2, 3), (2, 3)), ((3,), (2, 1), (2, 3)),
                                           ((2, 3), (1,), (2, 3)), ((), (2, 3), (2, 3)),
                                           ((1, 1, 1, 7), (1, 6, 1, 7), (1, 6, 1, 7))):
            for element in ("f32", "i64", "ui8", "f16"):
                with self.subTest(source=source, requested=requested, element=element):
                    output = self.convert(self.expand_tensor(source, requested, result, element), generic=True)
                    expected = '"xir.concat"' if element == "ui8" and len(source) == len(requested) and source != result else '"xir.expand"'
                    self.assertIn(expected, output)
                    self.assertIn('ResultNames = [["expanded"]]', output)

    def test_expand_tensor_guards(self):
        for options in (dict(dynamic=True), dict(extra=", extra = true"), dict(requested=(2, 4)),
                        dict(requested=(-1, 3)), dict(result=(3, 3))):
            with self.subTest(options=options):
                self.preserve(self.expand_tensor(**options), '"hip.expand"')

    def quantized_expand(self, source=(1, 3), requested=(2, 3), result=(2, 3), storage="ui16", scale="0.003", zero=128, output_scale=None, extra=""):
        text = self.expand_tensor(source, requested, result)
        source_type = "tensor<" + "x".join(map(str, (*source, "f32"))) + ">"
        result_type = "tensor<" + "x".join(map(str, (*result, "f32"))) + ">"
        storage_source = source_type.replace("f32", storage)
        storage_result = result_type.replace("f32", storage)
        text = text.replace(f"%input: {source_type}", f"%input: {storage_source}")
        text = text.replace(f"-> {result_type}", f"-> {storage_result}")
        text = text.replace("%shape = hip.constant", f'''%scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %output_scale = "xir.const"() {{value = dense<{output_scale or scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{storage}>}} : () -> tensor<{storage}>
    %decoded = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64}} : ({storage_source}, tensor<f32>, tensor<{storage}>) -> {source_type}
    %shape = hip.constant''')
        text = text.replace("ins(%input, %shape", "ins(%decoded, %shape")
        return text.replace(f"return %result : {result_type}", f'''%quantized = "xir.quantize_linear"(%result, %output_scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_expand"]]{extra}}} : ({result_type}, tensor<f32>, tensor<{storage}>) -> {storage_result}
    return %quantized : {storage_result}''')

    def test_quantized_expand(self):
        for storage, zero in (("ui8", 127), ("i8", -13), ("ui16", 18367), ("i16", -3000)):
            with self.subTest(storage=storage):
                output = self.convert(self.quantized_expand(storage=storage, zero=zero), generic=True)
                self.assertIn('"xir.qlinear_eltwise"', output)
                self.assertIn('op_type = "ADD"', output)
                self.assertNotIn('"xir.quantize_linear"', output)
                self.assertNotIn('"xir.dequantize_linear"', output)
                self.assertIn('ResultNames = [["quantized_expand"]]', output)

    def test_quantized_expand_guards(self):
        for options in (dict(scale="0.0"), dict(scale="-1.0"), dict(scale="3.0e+38"),
                        dict(output_scale="0.006"), dict(extra=", xmc.no_fold"), dict(extra=", protected = true")):
            with self.subTest(options=options):
                output = self.convert(self.quantized_expand(**options), generic=True)
                self.assertIn('"xir.quantize_linear"', output)

    def stable_logsoftmax(self, shape=(2, 3, 4), axis=2, sum_axis=None,
                          extra="", shared=False, element="f32"):
        sum_axis = axis if sum_axis is None else sum_axis
        reduced = list(shape)
        reduced[axis] = 1
        tensor = "tensor<" + "x".join(map(str, (*shape, element))) + ">"
        reduced_type = "tensor<" + "x".join(map(str, (*reduced, element))) + ">"
        result_type = f"({tensor}, {tensor})" if shared else tensor
        returned = f"return %result, %shift : {tensor}, {tensor}" if shared else f"return %result : {tensor}"
        return module(f"%input: {tensor}", result_type, f'''%axes = hip.constant {{value = dense<[{axis}]> : tensor<1xi64>}} : tensor<1xi64>
    %sum_axes = hip.constant {{value = dense<[{sum_axis}]> : tensor<1xi64>}} : tensor<1xi64>
    %reduced_init = tensor.empty() : {reduced_type}
    %init = tensor.empty() : {tensor}
    %maximum = hip.reduce_max(%ctx) ins(%input, %axes : {tensor}, tensor<1xi64>) outs(%reduced_init : {reduced_type}) {{keepdims = 1 : i64, noop_with_empty_axes = 1 : i64}} : {reduced_type}
    %shift = hip.sub(%ctx) ins(%input, %maximum : {tensor}, {reduced_type}) outs(%init : {tensor}) : {tensor}
    %exponential = hip.exp(%ctx) ins(%shift : {tensor}) outs(%init : {tensor}) {{{extra}}} : {tensor}
    %sum = hip.reduce_sum(%ctx) ins(%exponential, %sum_axes : {tensor}, tensor<1xi64>) outs(%reduced_init : {reduced_type}) {{keepdims = 1 : i64, noop_with_empty_axes = 1 : i64}} : {reduced_type}
    %logarithm = hip.log(%ctx) ins(%sum : {reduced_type}) outs(%reduced_init : {reduced_type}) : {reduced_type}
    %result = hip.sub(%ctx) ins(%shift, %logarithm : {tensor}, {reduced_type}) outs(%init : {tensor}) {{ResultNames = [["logsoftmax_result"]]}} : {tensor}
    {returned}''')

    def test_stable_logsoftmax(self):
        for shape in ((7,), (2, 3), (2, 3, 4), (1, 2, 3, 4)):
            for axis in range(len(shape)):
                with self.subTest(shape=shape, axis=axis):
                    output = self.convert(self.stable_logsoftmax(shape, axis), generic=True)
                    self.assertIn('"xir.log_softmax"', output)
                    self.assertIn(f'axis = {axis} : si64', output)
                    self.assertIn('ResultNames = [["logsoftmax_result"]]', output)
                    self.assertNotIn('"hip.exp"', output)
                    self.assertNotIn('"hip.log"', output)

    def test_stable_logsoftmax_guards(self):
        for options in (dict(extra="protected = true"), dict(shared=True),
                        dict(element="f16"), dict(sum_axis=1)):
            with self.subTest(options=options):
                output = self.partial(self.stable_logsoftmax(**options))
                self.assertNotIn('"xir.log_softmax"', output)
                self.assertIn('"hip.exp"', output)
                self.assertIn('"hip.log"', output)

    def argmax(self, shape=(2, 3, 4), axis=-1, keep=0, last=0, extra="", element="f32"):
        reduced = list(shape)
        normalized = axis + len(shape) if axis < 0 else axis
        if 0 <= normalized < len(shape):
            if keep:
                reduced[normalized] = 1
            else:
                reduced.pop(normalized)
        source = "tensor<" + "x".join(map(str, (*shape, element))) + ">"
        target = "tensor<" + "x".join(map(str, (*reduced, "i64"))) + ">"
        return module(f"%input: {source}", target, f'''%init = tensor.empty() : {target}
    %result = hip.arg_max(%ctx) ins(%input : {source}) outs(%init : {target}) {{axis = {axis} : i64, keepdims = {keep} : i64, select_last_index = {last} : i64, ResultNames = [["argmax_result"]]{extra}}} : {target}
    return %result : {target}''')

    def test_argmax(self):
        for shape in ((7,), (2, 3), (2, 3, 4), (1, 2, 3, 4)):
            for axis in range(-len(shape), len(shape)):
                for keep in (0, 1):
                    with self.subTest(shape=shape, axis=axis, keep=keep):
                        output = self.convert(self.argmax(shape, axis, keep), generic=True)
                        self.assertIn('"xir.argmax"', output)
                        self.assertIn('ResultNames = [["argmax_result"]]', output)

    def test_argmax_guards(self):
        for options in (dict(last=1), dict(extra=", extra = true"),
                        dict(axis=3), dict(axis=-4), dict(keep=2), dict(element="i64")):
            with self.subTest(options=options):
                self.preserve(self.argmax(**options), '"hip.arg_max"')

    def test_argmax_intermediate_name(self):
        output = self.convert(self.argmax(), generic=True)
        argmax = next(line for line in output.splitlines() if '"xir.argmax"' in line)
        self.assertIn('ResultNames = [["argmax_result", ["Reshape", [2, 3], [2, 3, 1]]]]', argmax)

    def test_argmax_restored_shape_name(self):
        text = self.quantized_argmax().replace('-> tensor<2x3xi64> {', '-> (tensor<2x3xi64>, tensor<2x3x1xi64>) {')
        text = text.replace('return %result : tensor<2x3xi64>', '''%unsqueezed = "xir.reshape"(%result) {shape = [2 : i32, 3 : i32, 1 : i32], ResultNames = [["indices_expanded"]]} : (tensor<2x3xi64>) -> tensor<2x3x1xi64>
    return %result, %unsqueezed : tensor<2x3xi64>, tensor<2x3x1xi64>''')
        output = self.convert(text, generic=True)
        argmax = next(line for line in output.splitlines() if '"xir.qlinear_argmax"' in line)
        self.assertIn('ResultNames = [["indices_expanded"]]', argmax)
        self.assertIn('ResultNames = [["argmax_result"]]', output)

    def quantized_comparison(self, element="ui16", chain=False, extra=""):
        zero = {"ui8": 128, "i8": -12, "ui16": 31000, "i16": -1000}[element]
        output = "tensor<1x8x8xui8>" if chain else "tensor<1x8xui8>"
        tail = 'return %compared : tensor<1x8xui8>'
        if chain:
            tail = '''%left = "xir.reshape"(%compared) {shape = [1 : i32, 8 : i32, 1 : i32]} : (tensor<1x8xui8>) -> tensor<1x8x1xui8>
    %right = "xir.reshape"(%compared) {shape = [1 : i32, 1 : i32, 8 : i32]} : (tensor<1x8xui8>) -> tensor<1x1x8xui8>
    %and_init = tensor.empty() : tensor<1x8x8xui8>
    %both = "hip.and"(%ctx, %left, %right, %and_init) {ResultNames = [["boolean_outer"]]} : (!hip.context, tensor<1x8x1xui8>, tensor<1x1x8xui8>, tensor<1x8x8xui8>) -> tensor<1x8x8xui8>
    return %both : tensor<1x8x8xui8>'''
        return module(f"%input: tensor<1x8x{element}>, %threshold: tensor<{element}>", output, f'''
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %ts = "xir.const"() {{value = dense<0.011> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %input_dq = "xir.dequantize_linear"(%input, %xs, %zero) {{axis = 1 : si64}} : (tensor<1x8x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x8xf32>
    %threshold_dq = "xir.dequantize_linear"(%threshold, %ts, %zero) {{axis = 1 : si64}} : (tensor<{element}>, tensor<f32>, tensor<{element}>) -> tensor<f32>
    %init = tensor.empty() : tensor<1x8xui8>
    %compared = "hip.less"(%ctx, %threshold_dq, %input_dq, %init) {{ResultNames = [["compared"]]{extra}}} : (!hip.context, tensor<f32>, tensor<1x8xf32>, tensor<1x8xui8>) -> tensor<1x8xui8>
    {tail}''')

    def test_quantized_comparison(self):
        for element in ("ui8", "i8", "ui16", "i16"):
            output = self.convert(self.quantized_comparison(element), generic=True)
            self.assertNotIn('"hip.less"', output)
            self.assertEqual(output.count('op_type = "GREATER"'), 1)
            self.assertIn('y_scale = [1.000000e+00 : f32]', output)
            self.assertIn('y_zero_point = [0 : i32]', output)
            self.assertIn('ResultNames = [["compared"]]', output)

    def test_proven_boolean_and(self):
        output = self.convert(self.quantized_comparison(chain=True), generic=True)
        self.assertNotIn('"hip.and"', output)
        self.assertEqual(output.count('op_type = "GREATER"'), 1)
        self.assertEqual(output.count('op_type = "MUL"'), 1)
        self.assertIn('ResultNames = [["boolean_outer"]]', output)

    def test_quantized_comparison_guards(self):
        for text in (self.quantized_comparison(extra=", protected = true"),
                     self.quantized_comparison().replace('dense<0.007>', 'dense<-0.007>'),
                     self.quantized_comparison().replace('axis = 1 : si64}', 'axis = 1 : si64, protected = true}')):
            output = self.partial(text)
            self.assertIn('"hip.less"', output)
            self.assertNotIn('op_type = "GREATER"', output)

    def test_boolean_and_requires_proof(self):
        text = module('%left: tensor<1x8x1xui8>, %right: tensor<1x1x8xui8>', 'tensor<1x8x8xui8>', '''
    %init = tensor.empty() : tensor<1x8x8xui8>
    %both = "hip.and"(%ctx, %left, %right, %init) : (!hip.context, tensor<1x8x1xui8>, tensor<1x1x8xui8>, tensor<1x8x8xui8>) -> tensor<1x8x8xui8>
    return %both : tensor<1x8x8xui8>''')
        output = self.partial(text)
        self.assertIn('"hip.and"', output)
        self.assertNotIn('op_type = "MUL"', output)
        protected = self.quantized_comparison(chain=True).replace('shape = [1 : i32, 8 : i32, 1 : i32]}', 'shape = [1 : i32, 8 : i32, 1 : i32], protected = true}')
        output = self.partial(protected)
        self.assertIn('"hip.and"', output)
        self.assertNotIn('op_type = "MUL"', output)

    def quantized_channel_mean(self, element="ui16", zero=31000, shared=False, extra=""):
        output_type = f"tensor<1x1x2x3x{element}>"
        result = f"({output_type}, tensor<1x1x2x3xf32>)" if shared else output_type
        tail = f"return %quantized, %mean : {output_type}, tensor<1x1x2x3xf32>" if shared else f"return %quantized : {output_type}"
        return module(f"%input: tensor<1x2x3x4x{element}>", result, f'''
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<0.003> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %transposed = "xir.transpose"(%input) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<1x2x3x4x{element}>) -> tensor<1x4x2x3x{element}>
    %decoded = "xir.dequantize_linear"(%transposed, %xs, %zero) {{axis = 1 : si64}} : (tensor<1x4x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3xf32>
    %mean = "xir.reduction_mean"(%decoded) {{axis = [1 : i32], keep_dims = true, ResultNames = [["mean"]]{extra}}} : (tensor<1x4x2x3xf32>) -> tensor<1x1x2x3xf32>
    %quantized = "xir.quantize_linear"(%mean, %ys, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["mean_q"]]}} : (tensor<1x1x2x3xf32>, tensor<f32>, tensor<{element}>) -> {output_type}
    {tail}''')

    def quantized_sub_square_mean(self, element="ui16", zero=31000):
        text = self.quantized_spatial_binary("sub", element, zero, "1x1x2x3")
        text = text.replace(f"-> tensor<1x4x2x3x{element}> {{", f"-> tensor<1x1x2x3x{element}> {{", 1)
        return text.replace(f"return %quantized : tensor<1x4x2x3x{element}>", f'''
    %centered = "xir.dequantize_linear"(%quantized, %ys, %zero) {{axis = 1 : si64}} : (tensor<1x4x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3xf32>
    %squared = "xir.mul"(%centered, %centered) : (tensor<1x4x2x3xf32>, tensor<1x4x2x3xf32>) -> tensor<1x4x2x3xf32>
    %squared_q = "xir.quantize_linear"(%squared, %ys, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["squared_q"]]}} : (tensor<1x4x2x3xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3x{element}>
    %squared_dq = "xir.dequantize_linear"(%squared_q, %ys, %zero) {{axis = 1 : si64}} : (tensor<1x4x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x3xf32>
    %mean = "xir.reduction_mean"(%squared_dq) {{axis = [1 : i32], keep_dims = true, ResultNames = [["mean"]]}} : (tensor<1x4x2x3xf32>) -> tensor<1x1x2x3xf32>
    %mean_q = "xir.quantize_linear"(%mean, %ys, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["mean_q"]]}} : (tensor<1x1x2x3xf32>, tensor<f32>, tensor<{element}>) -> tensor<1x1x2x3x{element}>
    return %mean_q : tensor<1x1x2x3x{element}>''')

    def test_quantized_channel_mean_layout_preserved(self):
        for text in (self.quantized_channel_mean(), self.quantized_sub_square_mean()):
            output = self.convert(text, generic=True)
            self.assertRegex(output, r'"xir.(?:qlinear_)?reduction_mean"[^\n]*axis = \[1 : i32\]')
            self.assertIn('ResultNames = [["mean_q"]]', output)

    def test_quantized_native_channel_mean(self):
        for element, zero in (("ui8", 128), ("i8", -12), ("ui16", 31000), ("i16", -1000)):
            output = self.convert(self.quantized_channel_mean(element, zero), generic=True)
            self.assertEqual(output.count('"xir.qlinear_reduction_mean"'), 1)
            self.assertNotIn('"xir.quantize_linear"', output)
            self.assertNotIn('"xir.dequantize_linear"', output)
            self.assertEqual(output.count('"xir.transpose"'), 1)
            self.assertRegex(output, r'"xir.qlinear_reduction_mean"[^\n]*axis = \[1 : i32\]')
            self.assertIn('keep_dims = true', output)

    def test_quantized_channel_mean_guards(self):
        for text in (self.quantized_channel_mean(shared=True),
                     self.quantized_channel_mean(extra=", protected = true"),
                     self.quantized_channel_mean().replace('dense<0.007>', 'dense<-0.007>'),
                     self.quantized_channel_mean().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_channel_mean().replace('axis = 1 : si64}', 'axis = 1 : si64, protected = true}')):
            output = self.convert(text, generic=True)
            self.assertRegex(output, r'"xir.reduction_mean"[^\n]*axis = \[1 : i32\]')

    def integer_expand(self, element="i32", source=(2, 3, 1), target=(2, 3, 4), extra=""):
        source_type = 'tensor<' + 'x'.join(map(str, source)) + 'x' + element + '>'
        target_type = 'tensor<' + 'x'.join(map(str, target)) + 'x' + element + '>'
        return module(f"%input: {source_type}", target_type, f'''
    %shape = "xir.const"() {{value = dense<{list(target)}> : tensor<{len(target)}xi64>}} : () -> tensor<{len(target)}xi64>
    %expanded = "xir.expand"(%input, %shape) {{ResultNames = [["expanded"]]{extra}}} : ({source_type}, tensor<{len(target)}xi64>) -> {target_type}
    return %expanded : {target_type}''')

    def test_integer_expand_concat(self):
        for element in ("ui8", "i8", "ui16", "i16", "i32"):
            for source, target in (((2, 3, 1), (2, 3, 4)), ((1, 1, 2, 1), (2, 3, 2, 4))):
                output = self.convert(self.integer_expand(element, source, target), generic=True)
                self.assertNotIn('"xir.expand"', output)
                self.assertIn('"xir.concat"', output)
                self.assertNotIn('"xir.cast"', output)
                self.assertNotIn('"xir.qlinear_eltwise"', output)
                self.assertIn('ResultNames = [["expanded"]]', output)

    def test_integer_expand_concat_guards(self):
        for text in (self.integer_expand("i64"), self.integer_expand("f32"),
                     self.integer_expand(extra=", protected = true"),
                     self.integer_expand(target=(2, 3, 7)),
                     self.integer_expand(source=(1, 1, 1), target=(6, 6, 6))):
            output = self.convert(text, generic=True)
            self.assertIn('"xir.expand"', output)
            self.assertNotIn('"xir.concat"', output)

    def quantized_spatial_concat(self, element="ui16", zero=1854, shared=False,
                                 extra="", left_scale="0.007", right_scale="0.003",
                                 output_scale="0.004"):
        output_type = f"tensor<1x5x2x3x{element}>"
        result = f"({output_type}, tensor<1x5x2x3xf32>)" if shared else output_type
        tail = f"return %quantized, %concat : {output_type}, tensor<1x5x2x3xf32>" if shared else f"return %quantized : {output_type}"
        return module(f"%left: tensor<1x2x3x2x{element}>, %right: tensor<1x2x3x3x{element}>", result, f'''
    %ls = "xir.const"() {{value = dense<{left_scale}> : tensor<f32>}} : () -> tensor<f32>
    %rs = "xir.const"() {{value = dense<{right_scale}> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<{output_scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %left_t = "xir.transpose"(%left) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<1x2x3x2x{element}>) -> tensor<1x2x2x3x{element}>
    %right_t = "xir.transpose"(%right) {{perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]}} : (tensor<1x2x3x3x{element}>) -> tensor<1x3x2x3x{element}>
    %left_dq = "xir.dequantize_linear"(%left_t, %ls, %zero) {{axis = 1 : si64}} : (tensor<1x2x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x2x2x3xf32>
    %right_dq = "xir.dequantize_linear"(%right_t, %rs, %zero) {{axis = 1 : si64}} : (tensor<1x3x2x3x{element}>, tensor<f32>, tensor<{element}>) -> tensor<1x3x2x3xf32>
    %concat = "xir.concat"(%left_dq, %right_dq) {{axis = 1 : si64, ResultNames = [["joined"]]{extra}}} : (tensor<1x2x2x3xf32>, tensor<1x3x2x3xf32>) -> tensor<1x5x2x3xf32>
    %quantized = "xir.quantize_linear"(%concat, %ys, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["joined_q"]]}} : (tensor<1x5x2x3xf32>, tensor<f32>, tensor<{element}>) -> {output_type}
    {tail}''')

    def test_quantized_spatial_concat(self):
        for element, zero in (("ui8", 128), ("i8", -12), ("ui16", 1854), ("i16", -1000)):
            output = self.convert(self.quantized_spatial_concat(element=element, zero=zero), generic=True)
            self.assertNotIn('"xir.quantize_linear"', output)
            self.assertEqual(output.count('op_type = "REQUANTIZE"'), 2)
            self.assertEqual(output.count('"xir.concat"'), 1)
            self.assertRegex(output, r'"xir.concat"[^\n]*ResultNames = \[\["joined_q"')

    def quantized_integer_cast(self, element="i32", output_element="ui16", scale="0.007", zero=1854, shared=False, extra=""):
        result_type = f"tensor<2x4x{output_element}>"
        return_type = f"({result_type}, tensor<2x4xf32>)" if shared else result_type
        tail = f"return %quantized, %converted : {result_type}, tensor<2x4xf32>" if shared else f"return %quantized : {result_type}"
        return module(f"%input: tensor<2x4x{element}>", return_type, f'''
    %scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{output_element}>}} : () -> tensor<{output_element}>
    %converted = "xir.cast"(%input) {{data_type = "f32", ResultNames = [["cast_float"]]{extra}}} : (tensor<2x4x{element}>) -> tensor<2x4xf32>
    %quantized = "xir.quantize_linear"(%converted, %scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["cast_q"]]}} : (tensor<2x4xf32>, tensor<f32>, tensor<{output_element}>) -> {result_type}
    {tail}''')

    def test_quantized_integer_cast(self):
        for element in ("ui8", "i8", "ui16", "i16", "i32"):
            for output_element, zero in (("ui8", 128), ("i8", -12), ("ui16", 1854), ("i16", -1000)):
                with self.subTest(element=element, output=output_element):
                    output = self.convert(self.quantized_integer_cast(element, output_element, zero=zero), generic=True)
                    self.assertEqual(output.count('op_type = "REQUANTIZE"'), 1)
                    self.assertIn('a_scale = [1.000000e+00 : f32]', output)
                    self.assertIn('a_zero_point = [0 : i32]', output)
                    self.assertIn('cast_q', output)
                    self.assertNotIn('"xir.cast"', output)

    def test_quantized_integer_cast_unsupported_storage(self):
        for element, output_element in (("ui32", "ui16"), ("i64", "ui16"), ("ui64", "ui16"), ("f32", "ui16")):
            with self.subTest(element=element, output=output_element):
                output = self.convert(self.quantized_integer_cast(element, output_element), generic=True)
                self.assertNotIn('op_type = "REQUANTIZE"', output)
                self.assertIn('"xir.quantize_linear"', output)
        result = subprocess.run([str(TOOL), "--convert-hip-to-xir"],
                                input=self.quantized_integer_cast("i32", "i32"),
                                text=True, capture_output=True, timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("result #0 must be tensor", result.stderr)

    def test_quantized_integer_cast_shared_float(self):
        output = self.convert(self.quantized_integer_cast(shared=True), generic=True)
        self.assertIn('op_type = "REQUANTIZE"', output)
        self.assertIn('"xir.cast"', output)
        self.assertIn('cast_float', output)

    def test_quantized_integer_cast_guards(self):
        for text in (self.quantized_integer_cast(extra=", protected = true"),
                     self.quantized_integer_cast(scale="-0.007"),
                     self.quantized_integer_cast(scale="0.0"),
                     self.quantized_integer_cast().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_integer_cast().replace('saturate = 1 : si64', 'saturate = 1 : si64, protected = true')):
            output = self.convert(text, generic=True)
            self.assertNotIn('op_type = "REQUANTIZE"', output)

    def test_quantized_integer_cast_late_parameters(self):
        text = self.quantized_integer_cast()
        scale = next(line for line in text.splitlines() if '%scale = ' in line)
        text = text.replace(scale + '\n', '').replace('    %quantized = ', scale + '\n    %quantized = ')
        output = self.convert(text, generic=True)
        self.assertIn('op_type = "REQUANTIZE"', output)

    def quantized_wide_reduction_users(self, scale="0.00228885328", storage="ui16", zero=0, threshold=0, late=False):
        cast_quantize = f'''
    %converted = "xir.cast"(%sum) {{data_type = "f32", ResultNames = [["sum_float"]]}} : (tensor<2xi64>) -> tensor<2xf32>
    %quantized = "xir.quantize_linear"(%converted, %scale, %zero) {{axis = 0 : si64, saturate = 1 : si64, ResultNames = [["sum_q"]]}} : (tensor<2xf32>, tensor<f32>, tensor<{storage}>) -> tensor<2x{storage}>'''
        comparison = '''
    %init = tensor.empty() : tensor<2xui8>
    %compared = "hip.less"(%ctx, %threshold, %sum, %init) {ResultNames = [["positive"]]} : (!hip.context, tensor<i64>, tensor<2xi64>, tensor<2xui8>) -> tensor<2xui8>'''
        suffix = comparison + cast_quantize if late else cast_quantize + comparison
        return module("%input: tensor<4x2xi32>", f"(tensor<2x{storage}>, tensor<2xui8>)", f'''
    %scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{storage}>}} : () -> tensor<{storage}>
    %threshold = "xir.const"() {{value = dense<{threshold}> : tensor<i64>}} : () -> tensor<i64>
    %wide = "xir.cast"(%input) {{data_type = "i64", ResultNames = [["wide"]]}} : (tensor<4x2xi32>) -> tensor<4x2xi64>
    %sum = "xir.reduction_sum"(%wide) {{axis = [0 : i32], keep_dims = false, ResultNames = [["sum"]]}} : (tensor<4x2xi64>) -> tensor<2xi64>
    {suffix}
    return %quantized, %compared : tensor<2x{storage}>, tensor<2xui8>''')

    def test_quantized_wide_reduction_users(self):
        for storage in ("ui8", "ui16"):
            for scale in ("0.00228885328", "0.007", "1.0", "1.99999988"):
                with self.subTest(storage=storage, scale=scale):
                    output = self.convert(self.quantized_wide_reduction_users(scale=scale, storage=storage), generic=True)
                    self.assertEqual(output.count('op_type = "REQUANTIZE"'), 1)
                    self.assertEqual(output.count('op_type = "GREATER"'), 3)
                    self.assertNotIn('"hip.less"', output)
                    self.assertNotIn('"xir.quantize_linear"', output)
                    self.assertEqual(output.count('"xir.qlinear_reduction_sum"'), 2)
                    self.assertEqual(output.count('"xir.qlinear_where"'), 2)
                    self.assertNotIn('"xir.reduction_sum"', output)
                    self.assertRegex(output, r'"xir.qlinear_where"[^\n]*ResultNames = \[\["sum_q"')
                    self.assertIn('y_scale = [1.310720e+05 : f32]', output)
                    self.assertIn('y_scale = [2.560000e+02 : f32]', output)
                    self.assertIn('ResultNames = [["positive"]]', output)
                    self.assertNotIn('data_type = "i64"', output)
                    self.assertNotIn('data_type = "f32"', output)

    def test_quantized_wide_reduction_extent_guard(self):
        for extent in (1, 150, 256, 257, 4096):
            with self.subTest(extent=extent):
                text = self.quantized_wide_reduction_users().replace('4x2x', f'{extent}x2x')
                output = self.convert(text, generic=True)
                if extent <= 256:
                    self.assertEqual(output.count('"xir.qlinear_reduction_sum"'), 2)
                    self.assertNotIn('tensor<2xi64>', output)
                else:
                    self.assertNotIn('"xir.qlinear_reduction_sum"', output)
                    self.assertIn('"xir.reduction_sum"', output)
                    self.assertRegex(output, r'"xir.qlinear_eltwise"[^\n]*\(tensor<2xi64>\)')

    def test_quantized_wide_reduction_shared_sum(self):
        text = self.quantized_wide_reduction_users()
        text = text.replace('-> (tensor<2xui16>, tensor<2xui8>)',
                            '-> (tensor<2xui16>, tensor<2xui8>, tensor<2xi64>)')
        text = text.replace('return %quantized, %compared : tensor<2xui16>, tensor<2xui8>',
                            'return %quantized, %compared, %sum : tensor<2xui16>, tensor<2xui8>, tensor<2xi64>')
        output = self.partial(text)
        self.assertNotIn('"xir.qlinear_reduction_sum"', output)
        self.assertIn('"xir.reduction_sum"', output)
        self.assertIn('"hip.less"', output)

    def test_quantized_wide_reduction_correction_arithmetic(self):
        def float32(value):
            return struct.unpack('f', struct.pack('f', value))[0]

        generator = random.Random(20261214)
        for length in (1, 2, 150, 256):
            vectors = [[-(2**31)] * length, [2**31 - 1] * length, [0] * length]
            vectors += [[generator.randrange(-(2**31), 2**31) for _ in range(length)]
                        for _ in range(128)]
            if length >= 2:
                pairs = [(2**31 - 1, 2**31 - 1), (-(2**31), -1),
                         (2**24 + 1, -(2**24)), (257, -256)]
                pairs += [(2**31 - 1, target - (2**31 - 1)) for target in range(153)]
                pairs += [(-(2**31), target + 2**31) for target in range(-153, 0)]
                vectors += [[left, right] + [0] * (length - 2) for left, right in pairs]
            for storage, maximum in (("ui8", 255), ("ui16", 65535)):
                for raw_scale in ("0.00228885328", "0.007", "1.0", "1.99999988"):
                    text = self.quantized_wide_reduction_users(scale=raw_scale, storage=storage)
                    output = self.convert(text.replace('4x2x', f'{length}x2x'), generic=True)
                    coarse_cast = next(line for line in output.splitlines() if 'op_type = "REQUANTIZE"' in line)
                    divisor = float(re.search(r'y_scale = \[([^ ]+) : f32\]', coarse_cast).group(1))
                    coarse_reduce = next(line for line in output.splitlines()
                                         if '"xir.qlinear_reduction_sum"' in line and '-> tensor<2xi16>' in line)
                    sum_divisor = float(re.search(r'y_scale = \[([^ ]+) : f32\]', coarse_reduce).group(1))
                    self.assertIn('dense<2> : tensor<2xi16>', output)
                    self.assertIn('dense<-2> : tensor<2xi16>', output)
                    scale = float32(float(raw_scale))
                    reciprocal = float32(1.0 / scale)
                    for values in vectors:
                        exact = sum(values)
                        coarse_sum = sum(round(float32(float32(value) / divisor)) for value in values)
                        coarse = round(float32(float32(coarse_sum) / sum_divisor))
                        residue = (exact + 2**31) % 2**32 - 2**31
                        low_code = min(maximum, max(0, round(float32(float32(residue) * reciprocal))))
                        actual = maximum if coarse > 2 else 0 if coarse < -2 else low_code
                        expected = min(maximum, max(0, round(float32(float32(exact) / scale))))
                        self.assertEqual(actual, expected, (length, storage, raw_scale, exact))
                        self.assertEqual(actual > 0, exact > 0)
                        self.assertLessEqual(abs(coarse - exact / (divisor * sum_divisor)), length / 256 + 0.5)

    def test_quantized_wide_reduction_users_guards(self):
        variants = [dict(scale=value) for value in ("2.0", "0.0", "-1.0", "1.0e-30", "0.724565327167511")]
        variants += [dict(zero=1), dict(threshold=1), dict(storage="i16"), dict(late=True)]
        for options in variants:
            with self.subTest(options=options):
                output = self.partial(self.quantized_wide_reduction_users(**options))
                self.assertIn('"hip.less"', output)
                self.assertIn('"xir.quantize_linear"', output)
                self.assertNotIn('op_type = "REQUANTIZE"', output)
        text = self.quantized_wide_reduction_users()
        for fragment in ('data_type = "i64"', 'data_type = "f32"', 'keep_dims = false',
                         'saturate = 1 : si64', 'ResultNames = [["positive"]]'):
            with self.subTest(fragment=fragment):
                output = self.partial(text.replace(fragment, fragment + ', protected = true'))
                self.assertIn('"hip.less"', output)
                self.assertIn('"xir.quantize_linear"', output)
        output = self.partial(text.replace('saturate = 1', 'saturate = 0'))
        self.assertIn('"hip.less"', output)
        self.assertIn('"xir.quantize_linear"', output)

    def test_quantized_wide_reduction_users_shared_float(self):
        text = self.quantized_wide_reduction_users()
        text = text.replace('-> (tensor<2xui16>, tensor<2xui8>)', '-> (tensor<2xui16>, tensor<2xui8>, tensor<2xf32>)')
        text = text.replace('return %quantized, %compared : tensor<2xui16>, tensor<2xui8>',
                            'return %quantized, %compared, %converted : tensor<2xui16>, tensor<2xui8>, tensor<2xf32>')
        output = self.partial(text)
        self.assertIn('"hip.less"', output)
        self.assertIn('"xir.quantize_linear"', output)
        self.assertNotIn('op_type = "REQUANTIZE"', output)

    def quantized_native_concat(self, **kwargs):
        text = self.quantized_spatial_concat(**kwargs)
        text = '\n'.join(line for line in text.splitlines()
                         if '%left_t = ' not in line and '%right_t = ' not in line)
        text = text.replace('%left_t', '%left').replace('%right_t', '%right')
        return text.replace('tensor<1x2x3x2x', 'tensor<1x2x2x3x').replace('tensor<1x2x3x3x', 'tensor<1x3x2x3x')

    def test_quantized_native_concat(self):
        for element, zero in (("ui8", 128), ("i8", -12), ("ui16", 1854), ("i16", -1000)):
            with self.subTest(element=element):
                output = self.convert(self.quantized_native_concat(element=element, zero=zero), generic=True)
                self.assertEqual(output.count('op_type = "REQUANTIZE"'), 2)
                self.assertNotIn('"xir.quantize_linear"', output)
                self.assertRegex(output, r'"xir.concat"[^\n]*axis = 1 : si64')
                self.assertNotIn('"xir.transpose"', output)
                self.assertIn('joined_q', output)

    def test_quantized_native_concat_guards(self):
        for text in (self.quantized_native_concat(shared=True),
                     self.quantized_native_concat(extra=", protected = true"),
                     self.quantized_native_concat(left_scale="-0.007"),
                     self.quantized_native_concat().replace('saturate = 1', 'saturate = 0')):
            output = self.convert(text, generic=True)
            self.assertEqual(output.count('"xir.quantize_linear"'), 1)
            self.assertNotIn('op_type = "REQUANTIZE"', output)

    def test_quantized_native_concat_late_parameters(self):
        text = self.quantized_native_concat()
        scale = next(line for line in text.splitlines() if '%ys = ' in line)
        text = text.replace(scale + '\n', '').replace('    %quantized = ', scale + '\n    %quantized = ')
        output = self.convert(text, generic=True)
        self.assertEqual(output.count('op_type = "REQUANTIZE"'), 2)
        self.assertNotIn('"xir.quantize_linear"', output)

    def test_quantized_spatial_concat_guards(self):
        for text in (self.quantized_spatial_concat(shared=True),
                     self.quantized_spatial_concat(extra=", protected = true"),
                     self.quantized_spatial_concat().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_spatial_concat().replace('axis = 1 : si64}', 'axis = 1 : si64, protected = true}')):
            output = self.convert(text, generic=True)
            self.assertEqual(output.count('"xir.quantize_linear"'), 1)
            self.assertRegex(output, r'"xir.concat"[^\n]*ResultNames = \[\["joined"\]\]')

    def test_quantized_spatial_concat_late_parameters(self):
        text = self.quantized_spatial_concat()
        scale = next(line for line in text.splitlines() if '%ys = ' in line)
        text = text.replace(scale + '\n', '').replace('    %quantized = ', scale + '\n    %quantized = ')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.quantize_linear"', output)
        self.assertEqual(output.count('op_type = "REQUANTIZE"'), 2)
        self.assertRegex(output, r'"xir.concat"[^\n]*ResultNames = \[\["joined_q"')

    def quantized_slice(self, element="ui16", scale="0.000150194566",
                        output_scale=None, zero=1854, extra="", shared=False,
                        stride=1):
        output_scale = scale if output_scale is None else output_scale
        width = (6 - 1) // stride + 1
        source_type = f"tensor<1x4x2x6x{element}>"
        output_type = f"tensor<1x2x2x{width}x{element}>"
        floating = f"tensor<1x2x2x{width}xf32>"
        result = f"({output_type}, {floating})" if shared else output_type
        tail = f"return %quantized, %slice : {output_type}, {floating}" if shared else f"return %quantized : {output_type}"
        return module(f"%input: {source_type}", result, f'''
    %scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %output_scale = "xir.const"() {{value = dense<{output_scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %dq = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64}} : ({source_type}, tensor<f32>, tensor<{element}>) -> tensor<1x4x2x6xf32>
    %slice = "xir.strided_slice"(%dq) {{begin = [0 : i32, 1 : i32, 0 : i32, 0 : i32], end = [1 : i32, 3 : i32, 2 : i32, 6 : i32], strides = [1 : i32, 1 : i32, 1 : i32, {stride} : i32], ResultNames = [["sliced"]]{extra}}} : (tensor<1x4x2x6xf32>) -> {floating}
    %quantized = "xir.quantize_linear"(%slice, %output_scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["sliced_q"]]}} : ({floating}, tensor<f32>, tensor<{element}>) -> {output_type}
    {tail}''')

    def test_quantized_slice(self):
        for element, zero in (("ui8", 128), ("i8", -12), ("ui16", 1854), ("i16", -1000)):
            for stride in (1, 2, 3):
                output = self.convert(self.quantized_slice(element=element, zero=zero, stride=stride), generic=True)
                self.assertEqual(output.count('"xir.strided_slice"'), 1)
                self.assertNotIn('"xir.quantize_linear"', output)
                self.assertNotIn('"xir.dequantize_linear"', output)
                self.assertIn('ResultNames = [["sliced_q"]]', output)

    def test_quantized_slice_shared(self):
        output = self.convert(self.quantized_slice(shared=True), generic=True)
        self.assertEqual(output.count('"xir.strided_slice"'), 2)
        self.assertIn('"xir.dequantize_linear"', output)
        self.assertNotIn('"xir.quantize_linear"', output)
        self.assertIn('ResultNames = [["sliced"]]', output)
        self.assertIn('ResultNames = [["sliced_q"]]', output)

    def test_quantized_slice_guards(self):
        for text in (self.quantized_slice(output_scale="0.01"),
                     self.quantized_slice(scale="-0.007"),
                     self.quantized_slice(extra=", protected = true"),
                     self.quantized_slice().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_slice().replace('axis = 1 : si64}', 'axis = 1 : si64, protected = true}')):
            output = self.convert(text, generic=True)
            self.assertIn('"xir.quantize_linear"', output)
            self.assertIn('"xir.dequantize_linear"', output)

    def quantized_grid_sample(self, mode=1, padding=0, align=0, shared=False,
                              chain=False, element="ui16", grid_element="ui16", extra=""):
        zero = {"ui8": 128, "i8": -12, "ui16": 31000, "i16": -1000}[element]
        grid_zero = {"ui8": 128, "ui16": 32768}[grid_element]
        grid_scale = "0.02" if grid_element == "ui8" else "0.0001"
        arguments = f"%input: tensor<2x3x3x4x{element}>, %grid: tensor<2x2x5x2x{grid_element}>"
        output_type = f"tensor<2x3x2x5x{element}>"
        result_type = f"({output_type}, tensor<2x3x2x5xf32>)" if shared else output_type
        tail = f"return %quantized" + (f", %sampled : {output_type}, tensor<2x3x2x5xf32>" if shared else f" : {output_type}")
        if chain:
            arguments += f", %weights: tensor<2x1x2x5x{element}>"
            result_type = f"tensor<2x3x2x{element}>"
            tail = f'''
    %ws = "xir.const"() {{value = dense<0.004> : tensor<f32>}} : () -> tensor<f32>
    %ps = "xir.const"() {{value = dense<0.019> : tensor<f32>}} : () -> tensor<f32>
    %rs = "xir.const"() {{value = dense<0.029> : tensor<f32>}} : () -> tensor<f32>
    %sample_dq = "xir.dequantize_linear"(%quantized, %ys, %zero) {{axis = 1 : si64}} : ({output_type}, tensor<f32>, tensor<{element}>) -> tensor<2x3x2x5xf32>
    %weight_dq = "xir.dequantize_linear"(%weights, %ws, %zero) {{axis = 1 : si64}} : (tensor<2x1x2x5x{element}>, tensor<f32>, tensor<{element}>) -> tensor<2x1x2x5xf32>
    %product = "xir.mul"(%sample_dq, %weight_dq) {{ResultNames = [["weighted"]]}} : (tensor<2x3x2x5xf32>, tensor<2x1x2x5xf32>) -> tensor<2x3x2x5xf32>
    %product_q = "xir.quantize_linear"(%product, %ps, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["weighted_q"]]}} : (tensor<2x3x2x5xf32>, tensor<f32>, tensor<{element}>) -> {output_type}
    %product_dq = "xir.dequantize_linear"(%product_q, %ps, %zero) {{axis = 1 : si64}} : ({output_type}, tensor<f32>, tensor<{element}>) -> tensor<2x3x2x5xf32>
    %reduced = "xir.reduction_sum"(%product_dq) {{axis = [3 : i32], keep_dims = false, ResultNames = [["reduced"]]}} : (tensor<2x3x2x5xf32>) -> tensor<2x3x2xf32>
    %reduced_q = "xir.quantize_linear"(%reduced, %rs, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["reduced_q"]]}} : (tensor<2x3x2xf32>, tensor<f32>, tensor<{element}>) -> {result_type}
    return %reduced_q : {result_type}'''
        return module(arguments, result_type, f'''
    %xs = "xir.const"() {{value = dense<0.007> : tensor<f32>}} : () -> tensor<f32>
    %gs = "xir.const"() {{value = dense<{grid_scale}> : tensor<f32>}} : () -> tensor<f32>
    %ys = "xir.const"() {{value = dense<0.003> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{element}>}} : () -> tensor<{element}>
    %grid_zero = "xir.const"() {{value = dense<{grid_zero}> : tensor<{grid_element}>}} : () -> tensor<{grid_element}>
    %input_dq = "xir.dequantize_linear"(%input, %xs, %zero) {{axis = 1 : si64}} : (tensor<2x3x3x4x{element}>, tensor<f32>, tensor<{element}>) -> tensor<2x3x3x4xf32>
    %grid_dq = "xir.dequantize_linear"(%grid, %gs, %grid_zero) {{axis = 1 : si64}} : (tensor<2x2x5x2x{grid_element}>, tensor<f32>, tensor<{grid_element}>) -> tensor<2x2x5x2xf32>
    %init = tensor.empty() : tensor<2x3x2x5xf32>
    %sampled = hip.grid_sample(%ctx) ins(%input_dq, %grid_dq : tensor<2x3x3x4xf32>, tensor<2x2x5x2xf32>) outs(%init : tensor<2x3x2x5xf32>) {{mode = {mode} : i64, padding_mode = {padding} : i64, align_corners = {align} : i64, ResultNames = [["sampled"]]{extra}}} : tensor<2x3x2x5xf32>
    %quantized = "xir.quantize_linear"(%sampled, %ys, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["quantized_grid"]]}} : (tensor<2x3x2x5xf32>, tensor<f32>, tensor<{element}>) -> {output_type}
    {tail}''')

    def test_quantized_grid_sample(self):
        for mode, mode_name in ((0, "nearest"), (1, "bilinear")):
            for padding, padding_name in enumerate(("zeros", "border", "reflection")):
                for align in (0, 1):
                    output = self.convert(self.quantized_grid_sample(mode, padding, align), generic=True)
                    self.assertEqual(output.count('"xir.qlinear_grid_sample"'), 1)
                    self.assertIn(f'mode = "{mode_name}"', output)
                    self.assertIn(f'padding_mode = "{padding_name}"', output)
                    self.assertIn(f'align_corners = {align} : i32', output)
                    self.assertIn('ResultNames = [["quantized_grid"]]', output)

    def test_quantized_grid_sample_chain(self):
        output = self.convert(self.quantized_grid_sample(chain=True), generic=True)
        self.assertEqual(output.count('"xir.qlinear_grid_sample"'), 1)
        self.assertEqual(output.count('"xir.transpose"'), 2)
        self.assertNotIn('"xir.mul"', output)
        self.assertIn('"xir.reduction_sum"', output)
        self.assertEqual(output.count('"xir.qlinear_eltwise"'), 1)
        self.assertIn('ResultNames = [["weighted_q"]]', output)
        self.assertIn('ResultNames = [["reduced_q"]]', output)

    def test_quantized_grid_sample_guards(self):
        for text in (self.quantized_grid_sample(shared=True),
                     self.quantized_grid_sample(extra=", protected = true"),
                     self.quantized_grid_sample().replace('saturate = 1', 'saturate = 0'),
                     self.quantized_grid_sample().replace('dense<0.007>', 'dense<-0.007>'),
                     self.quantized_grid_sample().replace('axis = 1 : si64}', 'axis = 1 : si64, protected = true}')):
            output = self.partial(text)
            self.assertNotIn('"xir.qlinear_grid_sample"', output)
            self.assertIn('"hip.grid_sample"', output)

    def quantized_where(self, storage="ui16", shape="2x3", condition_shape="2x1",
                        constant="-10000.0", scale="0.003", zero=128,
                        input_scale="0.002", input_zero=12, extra="", shared=False,
                        both_constants=False):
        output = f"tensor<{shape}x{storage}>"
        floating = f"tensor<{shape}xf32>"
        condition = f"tensor<{condition_shape}xui8>"
        arguments = f"%condition: {condition}"
        if not both_constants:
            arguments += f", %input: {output}"
        left = f'''%xs = "xir.const"() {{value = dense<{input_scale}> : tensor<f32>}} : () -> tensor<f32>
    %xz = "xir.const"() {{value = dense<{input_zero}> : tensor<{storage}>}} : () -> tensor<{storage}>
    %left = "xir.dequantize_linear"(%input, %xs, %xz) {{axis = 1 : si64}} : ({output}, tensor<f32>, tensor<{storage}>) -> {floating}'''
        if both_constants:
            left = f'%left = "xir.const"() {{value = dense<0.0> : {floating}}} : () -> {floating}'
        result_type = f"({output}, {floating})" if shared else output
        returned = f"return %result, %selected : {output}, {floating}" if shared else f"return %result : {output}"
        return module(arguments, result_type, f'''{left}
    %right = "xir.const"() {{value = dense<{constant}> : tensor<f32>}} : () -> tensor<f32>
    %scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{storage}>}} : () -> tensor<{storage}>
    %init = tensor.empty() : {floating}
    %selected = hip.where(%ctx) ins(%condition, %left, %right : {condition}, {floating}, tensor<f32>) outs(%init : {floating}) {{{extra}}} : {floating}
    %result = "xir.quantize_linear"(%selected, %scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["where_quantized"]]}} : ({floating}, tensor<f32>, tensor<{storage}>) -> {output}
    {returned}''')

    def quantized_where_reshapes(self, storage="ui16", both_constants=False,
                                 shared=False, constant="-1000.0", scale="0.003", zero=128):
        text = self.quantized_where(storage=storage, both_constants=both_constants,
                                    constant=constant, scale=scale, zero=zero)
        result_types = f"tensor<1x2x1x3x{storage}>, tensor<6x{storage}>"
        returns = "%first, %second"
        if shared:
            result_types += ", tensor<2x3xf32>"
            returns += ", %selected"
        text = text.replace(f"-> tensor<2x3x{storage}> {{", f"-> ({result_types}) {{", 1)
        return text.split('%result =')[0] + f'''
    %view0 = "xir.reshape"(%selected) {{shape = [1 : i32, 2 : i32, 1 : i32, 3 : i32]}} : (tensor<2x3xf32>) -> tensor<1x2x1x3xf32>
    %first = "xir.quantize_linear"(%view0, %scale, %zero) {{axis = 1 : si64, saturate = 1 : si64, ResultNames = [["first_quantized"]]}} : (tensor<1x2x1x3xf32>, tensor<f32>, tensor<{storage}>) -> tensor<1x2x1x3x{storage}>
    %view1 = "xir.reshape"(%selected) {{shape = [6 : i32]}} : (tensor<2x3xf32>) -> tensor<6xf32>
    %second = "xir.quantize_linear"(%view1, %scale, %zero) {{axis = 0 : si64, saturate = 1 : si64, ResultNames = [["second_quantized"]]}} : (tensor<6xf32>, tensor<f32>, tensor<{storage}>) -> tensor<6x{storage}>
    return {returns} : {result_types}
  }}
}}
'''

    def test_quantized_where_reshapes(self):
        for both_constants in (False, True):
            output = self.convert(self.quantized_where_reshapes(both_constants=both_constants), generic=True)
            self.assertEqual(output.count('"xir.qlinear_where"'), 1)
            self.assertNotIn('"hip.where"', output)
            self.assertNotIn('"xir.quantize_linear"', output)
            self.assertIn('ResultNames = [["first_quantized"]]', output)
            self.assertIn('ResultNames = [["second_quantized"]]', output)

    def test_quantized_where_reshapes_guards(self):
        text = self.quantized_where_reshapes()
        different_scale = text.replace('%view1 =', '%other_scale = "xir.const"() {value = dense<0.007> : tensor<f32>} : () -> tensor<f32>\n    %view1 =')
        different_scale = different_scale.replace('(%view1, %scale, %zero)', '(%view1, %other_scale, %zero)')
        candidates = [self.quantized_where_reshapes(shared=True), different_scale]
        for node in ('%view0', '%view1', '%first', '%second'):
            candidates.append('\n'.join(line.replace('{', '{protected = true,', 1)
                if line.strip().startswith(node + ' =') else line for line in text.splitlines()))
        for candidate in candidates:
            output = self.partial(candidate)
            self.assertIn('"hip.where"', output)
            self.assertNotIn('"xir.qlinear_where"', output)
            self.assertEqual(output.count('"xir.quantize_linear"'), 2)

    def test_quantized_where_reshapes_parameter_dominance(self):
        text = self.quantized_where_reshapes()
        lines = text.splitlines()
        parameters = [line for line in lines if line.strip().startswith(('%scale =', '%zero ='))]
        text = '\n'.join(line for line in lines if line not in parameters)
        text = text.replace('%view0 =', '\n'.join(parameters) + '\n    %view0 =')
        output = self.partial(text)
        self.assertEqual(output.count('"xir.qlinear_where"'), 1)
        self.assertNotIn('"hip.where"', output)

    def test_quantized_where(self):
        for storage in ("ui8", "i8", "ui16", "i16"):
            for constant in ("0.0", "-10000.0", "10000.0", "0.0015"):
                with self.subTest(storage=storage, constant=constant):
                    output = self.convert(self.quantized_where(storage=storage, constant=constant, zero=12), generic=True)
                    self.assertIn('"xir.qlinear_where"', output)
                    self.assertIn('ResultNames = [["where_quantized"]]', output)
        output = self.convert(self.quantized_where(both_constants=True), generic=True)
        self.assertIn('"xir.qlinear_where"', output)

    def test_quantized_where_guards(self):
        for options in (dict(extra="protected = true"), dict(shared=True), dict(condition_shape="2x4"),
                        dict(scale="0.0"), dict(scale="-1.0"), dict(scale="3.0e+38")):
            with self.subTest(options=options):
                output = self.partial(self.quantized_where(**options))
                self.assertNotIn('"xir.qlinear_where"', output)
                self.assertIn('"hip.where"', output)

    def quantized_topk(self, shape=(2, 3, 4), axis=-1, count=2, storage="ui16", scale="0.003", zero=128, largest=True, sorted=True, extra="", dq_extra=""):
        result = list(shape)
        result[axis] = count
        tensor = lambda dims, element: "tensor<" + "x".join(map(str, (*dims, element))) + ">"
        source_type = tensor(shape, storage)
        float_type = tensor(shape, "f32")
        values_type = tensor(result, "f32")
        indices_type = tensor(result, "i64")
        return module(f"%input: {source_type}", f"({values_type}, {indices_type})", f'''%scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{storage}>}} : () -> tensor<{storage}>
    %decoded = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64{dq_extra}}} : ({source_type}, tensor<f32>, tensor<{storage}>) -> {float_type}
    %count = hip.constant {{value = dense<{count}> : tensor<1xi64>}} : tensor<1xi64>
    %values_init = tensor.empty() : {values_type}
    %indices_init = tensor.empty() : {indices_type}
    %values, %indices = hip.top_k(%ctx) ins(%decoded, %count : {float_type}, tensor<1xi64>) outs(%values_init, %indices_init : {values_type}, {indices_type}) {{axis = {axis} : i64, largest = {str(largest).lower()}, sorted = {str(sorted).lower()}, ResultNames = [["topk_values"], ["topk_indices"]]{extra}}} : {values_type}, {indices_type}
    return %values, %indices : {values_type}, {indices_type}''')

    def test_quantized_topk(self):
        for shape in ((5,), (3, 5), (2, 3, 5), (2, 3, 4, 5)):
            for axis in range(-len(shape), len(shape)):
                for count in (1, shape[axis]):
                    with self.subTest(shape=shape, axis=axis, count=count):
                        output = self.convert(self.quantized_topk(shape, axis, count), generic=True)
                        self.assertIn('"xir.qlinear_topk"', output)
                        self.assertEqual(output.count('"xir.strided_slice"'), 2)
                        self.assertIn('ResultNames = [["topk_values"]]', output)
                        self.assertIn('ResultNames = [["topk_indices"]]', output)
                        self.assertNotIn('ResultNames = [["topk_values"], ["topk_indices"]]', output)

    def test_quantized_topk_guards(self):
        for options in (dict(largest=False), dict(sorted=False), dict(scale="0.0"),
                        dict(scale="-1.0"), dict(scale="3.0e+38"), dict(storage="ui8"),
                        dict(storage="i16"), dict(extra=", protected = true"),
                        dict(dq_extra=", protected = true"), dict(shape=(1, 65537), count=2),
                        dict(shape=(1, 1, 1, 1, 5)), dict(count=5)):
            with self.subTest(options=options):
                output = self.partial(self.quantized_topk(**options))
                self.assertIn('"hip.top_k"', output)
                self.assertNotIn('"xir.qlinear_topk"', output)

    def test_quantized_topk_dynamic_count(self):
        text = self.quantized_topk().replace("%input: tensor<2x3x4xui16>", "%input: tensor<2x3x4xui16>, %dynamic: tensor<1xi64>")
        text = text.replace("ins(%decoded, %count :", "ins(%decoded, %dynamic :")
        self.assertIn('"hip.top_k"', self.partial(text))

    def test_quantized_topk_internal_names(self):
        text = self.quantized_topk().replace(', ResultNames = [["topk_values"], ["topk_indices"]]', '')
        output = self.convert(text, generic=True)
        for line in output.splitlines():
            if any(operation in line for operation in ('"xir.qlinear_topk"', '"xir.strided_slice"', '"xir.cast"')):
                self.assertNotIn('ResultNames', line)

    def test_quantized_topk_single_live_output(self):
        for name, element in (("values", "f32"), ("indices", "i64")):
            with self.subTest(name=name):
                text = self.quantized_topk().replace('-> (tensor<2x3x2xf32>, tensor<2x3x2xi64>)', f'-> tensor<2x3x2x{element}>')
                text = text.replace('return %values, %indices : tensor<2x3x2xf32>, tensor<2x3x2xi64>', f'return %{name} : tensor<2x3x2x{element}>')
                output = self.convert(text, generic=True)
                self.assertIn('"xir.qlinear_topk"', output)
                self.assertIn(f'ResultNames = [["topk_{name}"]]', output)
                self.assertEqual(output.count('"xir.strided_slice"'), 1)

    def test_quantized_topk_invalid_axis_and_shape(self):
        text = self.quantized_topk()
        for candidate in (text.replace('axis = -1 : i64', 'axis = 3 : i64'),
                          text.replace('axis = -1 : i64', 'axis = -4 : i64'),
                          text.replace('tensor<2x3x2x', 'tensor<3x2x2x'),
                          text.replace('tensor<2x3x2xi64>', 'tensor<2x3x2xi32>')):
            with self.subTest(candidate=candidate):
                self.assertIn('"hip.top_k"', self.partial(candidate))

    def test_quantized_topk_initialized_destination(self):
        text = self.quantized_topk().replace("%values_init = tensor.empty() : tensor<2x3x2xf32>", "%values_init = hip.constant {value = dense<0.0> : tensor<2x3x2xf32>} : tensor<2x3x2xf32>")
        self.assertIn('"hip.top_k"', self.partial(text))

    def gather_extended_indices(self, storage="ui16", extra="", shared=False, extent=7, count=3):
        data_type = f"tensor<{extent}xf32>"
        index_type = f"tensor<{count}x{storage}>"
        extended_type = f"tensor<{count}xi64>"
        result_type = f"tensor<{count}xf32>"
        results = f"({result_type}, {extended_type})" if shared else result_type
        return module(f"%data: {data_type}, %indices: {index_type}", results, f'''%extended = "xir.cast"(%indices) {{data_type = "i64"}} : ({index_type}) -> {extended_type}
    %init = tensor.empty() : {result_type}
    %gathered = hip.gather_elements(%ctx) ins(%data, %extended : {data_type}, {extended_type}) outs(%init : {result_type}) {{axis = -1 : i64, ResultNames = [["gathered"]]{extra}}} : {result_type}
    return %gathered''' + (f", %extended : {result_type}, {extended_type}" if shared else f" : {result_type}"))

    def gather_argmax_indices(self, extent=7, shared=False, extra="", scale="1.0", zero=0):
        data_type = f"tensor<2x{extent}xf32>"
        score_type = f"tensor<2x{extent}xui16>"
        index_type = "tensor<2x1xi64>"
        result_type = "tensor<2x1xf32>"
        results = f"({result_type}, {index_type})" if shared else result_type
        return module(f"%data: {data_type}, %scores: {score_type}", results, f'''
    %indices = "xir.qlinear_argmax"(%scores) {{axis = 1 : i32, x_scale = [0.003 : f32], x_zero_point = [18367 : i32], y_scale = [{scale} : f32], y_zero_point = [{zero} : i32], ResultNames = [["indices"]]{extra}}} : ({score_type}) -> {index_type}
    %init = tensor.empty() : {result_type}
    %gathered = hip.gather_elements(%ctx) ins(%data, %indices : {data_type}, {index_type}) outs(%init : {result_type}) {{axis = -1 : i64, ResultNames = [["gathered"]]}} : {result_type}
    return %gathered''' + (f", %indices : {result_type}, {index_type}" if shared else f" : {result_type}"))

    def test_gather_argmax_indices(self):
        for shared in (False, True):
            output = self.convert(self.gather_argmax_indices(shared=shared), generic=True)
            self.assertIn('"xir.gather_elements"', output)
            self.assertIn('op_type = "REQUANTIZE"', output)
            self.assertEqual(output.count('"xir.qlinear_argmax"'), 1)
            self.assertIn('ResultNames = [["indices"]]', output)
            self.assertIn('ResultNames = [["gathered"]]', output)

    def test_gather_argmax_indices_guards(self):
        for options in (dict(extent=16777217), dict(extent=2147483648), dict(extra=", protected = true"),
                        dict(scale="2.0"), dict(zero=1)):
            with self.subTest(options=options):
                self.assertIn('"hip.gather_elements"', self.partial(self.gather_argmax_indices(**options)))

    def test_gather_extended_indices(self):
        for shared in (False, True):
            with self.subTest(shared=shared):
                output = self.convert(self.gather_extended_indices(shared=shared), generic=True)
                self.assertIn('"xir.gather_elements"', output)
                self.assertIn('ResultNames = [["gathered"]]', output)
                self.assertEqual('"xir.cast"' in output, shared)

    def test_gather_extended_indices_guards(self):
        for options in (dict(storage="ui32"), dict(storage="i16"), dict(extra=", protected = true")):
            with self.subTest(options=options):
                self.assertIn('"hip.gather_elements"', self.partial(self.gather_extended_indices(**options)))

    def topk_index_cast(self, target="i32", extra="", shared=False):
        text = self.quantized_topk()
        text = text.replace("-> (tensor<2x3x2xf32>, tensor<2x3x2xi64>)", f"-> (tensor<2x3x2xf32>, tensor<2x3x2x{target}>" + (", tensor<2x3x2xi64>)" if shared else ")"))
        text = text.replace("return %values, %indices : tensor<2x3x2xf32>, tensor<2x3x2xi64>", f'''%cast_init = tensor.empty() : tensor<2x3x2x{target}>
    %cast = hip.cast(%ctx) ins(%indices : tensor<2x3x2xi64>) outs(%cast_init : tensor<2x3x2x{target}>) {{to = {1 if target == "f32" else 6} : i64, ResultNames = [["cast_indices"]]{extra}}} : tensor<2x3x2x{target}>
    return %values, %cast''' + (", %indices" if shared else "") + f" : tensor<2x3x2xf32>, tensor<2x3x2x{target}>" + (", tensor<2x3x2xi64>" if shared else ""))
        return text

    def test_topk_index_cast(self):
        for target in ("i32", "f32"):
            for shared in (False, True):
                with self.subTest(target=target, shared=shared):
                    output = self.convert(self.topk_index_cast(target, shared=shared), generic=True)
                    self.assertIn('ResultNames = [["cast_indices"]]', output)
                    self.assertEqual('"xir.cast"' in output, shared)
                    if target == "i32":
                        self.assertIn('op_type = "REQUANTIZE"', output)

    def test_topk_index_cast_guard(self):
        self.assertIn('"hip.cast"', self.partial(self.topk_index_cast(extra=", protected = true")))

    def test_preserve_unrelated_quantized_identity(self):
        text = self.quantized_expand(source=(2, 3), requested=(2, 3), result=(2, 3))
        text = text.replace('"xir.quantize_linear"(%result,', '"xir.quantize_linear"(%decoded,')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.quantize_linear"', output)
        self.assertIn('"xir.dequantize_linear"', output)

    def quantized_argmax(self, shape=(2, 3, 4), axis=-1, keep=0, storage="ui16", scale="0.003", zero=128, extra=""):
        text = self.argmax(shape, axis, keep)
        source_type = "tensor<" + "x".join(map(str, (*shape, "f32"))) + ">"
        storage_type = source_type.replace("f32", storage)
        text = text.replace(f"%input: {source_type}", f"%input: {storage_type}")
        text = text.replace("%init = tensor.empty()", f'''%scale = "xir.const"() {{value = dense<{scale}> : tensor<f32>}} : () -> tensor<f32>
    %zero = "xir.const"() {{value = dense<{zero}> : tensor<{storage}>}} : () -> tensor<{storage}>
    %decoded = "xir.dequantize_linear"(%input, %scale, %zero) {{axis = 1 : si64{extra}}} : ({storage_type}, tensor<f32>, tensor<{storage}>) -> {source_type}
    %init = tensor.empty()''')
        return text.replace(f"ins(%input : {source_type})", f"ins(%decoded : {source_type})")

    def test_quantized_argmax(self):
        for storage, zero in (("ui8", 127), ("i8", -13), ("ui16", 18367), ("i16", -3000)):
            with self.subTest(storage=storage):
                output = self.convert(self.quantized_argmax(storage=storage, zero=zero), generic=True)
                self.assertIn('"xir.qlinear_argmax"', output)
                self.assertIn('ResultNames = [["argmax_result"]]', output)
                self.assertIn(f'x_zero_point = [{zero} : i32]', output)

    def test_quantized_argmax_guards(self):
        for options in (dict(scale="-1.0"), dict(scale="0.0"), dict(scale="3.0e+38"),
                        dict(extra=", protected = true"), dict(storage="i32")):
            with self.subTest(options=options):
                output = self.convert(self.quantized_argmax(**options), generic=True)
                self.assertIn('"xir.argmax"', output)
                self.assertNotIn('"xir.qlinear_argmax"', output)

    def test_batched_matmul_transposes(self):
        text = module("%left: tensor<2x1x3x4xf32>, %right: tensor<1x5x6x3xf32>", "tensor<2x5x4x6xf32>", """%init = tensor.empty() : tensor<2x5x4x6xf32>
    %result = hip.matmul(%ctx) ins(%left, %right : tensor<2x1x3x4xf32>, tensor<1x5x6x3xf32>) outs(%init : tensor<2x5x4x6xf32>) {transA = 1 : i64, transB = 1 : i64} : tensor<2x5x4x6xf32>
    return %result : tensor<2x5x4x6xf32>""")
        output = self.convert(text, generic=True)
        self.assertIn('"xir.matmul"', output)
        self.assertIn("transpose_a = true", output)
        self.assertIn("transpose_b = true", output)

    def test_invalid_gemm_preserved_without_partial_rewrite(self):
        text = module("%left: tensor<2x3xf32>, %right: tensor<3x4xf32>", "tensor<2x4xf32>", """%init = tensor.empty() : tensor<2x4xf32>
    %result = hip.gemm(%ctx) ins(%left, %right : tensor<2x3xf32>, tensor<3x4xf32>) outs(%init : tensor<2x4xf32>) {transA = 2 : i64, alpha = 2.0 : f32} : tensor<2x4xf32>
    return %result : tensor<2x4xf32>""")
        output = self.partial(text)
        self.assertIn('"hip.gemm"', output)
        self.assertNotIn('"xir.mul"', output)
        self.assertNotIn('"xir.matmul"', output)

    def test_gemm_alpha_beta(self):
        text = module("%left: tensor<2x3xf32>, %right: tensor<4x3xf32>, %bias: tensor<4xf32>", "tensor<2x4xf32>", """%init = tensor.empty() : tensor<2x4xf32>
    %result = hip.gemm(%ctx) ins(%left, %right, %bias : tensor<2x3xf32>, tensor<4x3xf32>, tensor<4xf32>) outs(%init : tensor<2x4xf32>) {transB = 1 : i64, alpha = 2.0 : f32, beta = 0.5 : f32} : tensor<2x4xf32>
    return %result : tensor<2x4xf32>""")
        output = self.convert(text, generic=True)
        self.assertIn('"xir.matmul"', output)
        self.assertEqual(output.count('"xir.mul"'), 2)
        self.assertIn("transpose_b = true", output)

    def test_transposed_convolution(self):
        text = convolution("1x2x3x3", "2x4x3x3", "1x4x6x6", 1,
                           "3, 3", "2, 2", "1, 1, 1, 1", "1, 1")
        text = text.replace("hip.conv(", "hip.conv_transpose(").replace(
            "group = 1 : i64", "group = 1 : i64, output_padding = [1, 1]")
        output = self.convert(text, generic=True)
        self.assertIn('"xir.transposed_conv2d"', output)
        self.assertIn("output_padding = [1, 1]", output)
        self.assertIn("tensor<4x3x3x2xf32>", output)
        self.assertIn("tensor<1x6x6x4xf32>", output)

    def test_transposed_convolution_quantized_weight_flip(self):
        text = module("%input: tensor<1x1x2x2xf32>", "tensor<1x1x3x3xf32>", """%raw = hip.constant {value = dense<[[[[1, 2], [3, 4]]]]> : tensor<1x1x2x2xi8>} : tensor<1x1x2x2xi8>
    %scale = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
    %zero = hip.constant {value = dense<0> : tensor<i8>} : tensor<i8>
    %weight_init = tensor.empty() : tensor<1x1x2x2xf32>
    %weights = hip.dequantize_linear(%ctx) ins(%raw, %scale : tensor<1x1x2x2xi8>, tensor<f32>) zero_point(%zero : tensor<i8>) outs(%weight_init : tensor<1x1x2x2xf32>) {axis = 0 : i64, block_size = 0 : i64} : tensor<1x1x2x2xf32>
    %init = tensor.empty() : tensor<1x1x3x3xf32>
    %result = hip.conv_transpose(%ctx) ins(%input, %weights : tensor<1x1x2x2xf32>, tensor<1x1x2x2xf32>) outs(%init : tensor<1x1x3x3xf32>) {kernel_shape = [2, 2], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64, output_padding = [0, 0]} : tensor<1x1x3x3xf32>
    return %result : tensor<1x1x3x3xf32>""")
        output = self.convert(text, generic=True)
        self.assertIn("dense<[[[[4, 3], [2, 1]]]]>", output)
        self.assertIn('"xir.transposed_conv2d"', output)
        shared = text.replace("-> tensor<1x1x3x3xf32>", "-> (tensor<1x1x3x3xf32>, tensor<1x1x2x2xf32>)").replace(
            "return %result : tensor<1x1x3x3xf32>",
            "return %result, %weights : tensor<1x1x3x3xf32>, tensor<1x1x2x2xf32>")
        shared_output = self.convert(shared, generic=True)
        self.assertIn("dense<[[[[4, 3], [2, 1]]]]>", shared_output)
        self.assertIn("dense<[[[[1, 2], [3, 4]]]]>", shared_output)

    def quantized_transposed_convolution(self, axis=1, shared=False):
        text = module("%input: tensor<1x2x2x3xui8>", "tensor<1x3x3x4xui8>", f'''
    %scale = hip.constant {{value = dense<0.25> : tensor<f32>}} : tensor<f32>
    %zero = hip.constant {{value = dense<3> : tensor<ui8>}} : tensor<ui8>
    %raw = hip.constant {{value = dense<[[[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]], [[[13, 14], [15, 16]], [[17, 18], [19, 20]], [[21, 22], [23, 24]]]]> : tensor<2x3x2x2xi8>}} : tensor<2x3x2x2xi8>
    %ws = hip.constant {{value = dense<[0.5, 0.25, 0.125]> : tensor<3xf32>}} : tensor<3xf32>
    %wz = hip.constant {{value = dense<[1, 2, 3]> : tensor<3xi8>}} : tensor<3xi8>
    %weight_init = tensor.empty() : tensor<2x3x2x2xf32>
    %weights = hip.dequantize_linear(%ctx) ins(%raw, %ws : tensor<2x3x2x2xi8>, tensor<3xf32>) zero_point(%wz : tensor<3xi8>) outs(%weight_init : tensor<2x3x2x2xf32>) {{axis = {axis} : i64, block_size = 0 : i64, ResultNames = [["weight_dq"]]}} : tensor<2x3x2x2xf32>
    %input_init = tensor.empty() : tensor<1x2x2x3xf32>
    %dequant = hip.dequantize_linear(%ctx) ins(%input, %scale : tensor<1x2x2x3xui8>, tensor<f32>) zero_point(%zero : tensor<ui8>) outs(%input_init : tensor<1x2x2x3xf32>) {{axis = 1 : i64, block_size = 0 : i64}} : tensor<1x2x2x3xf32>
    %init = tensor.empty() : tensor<1x3x3x4xf32>
    %conv = hip.conv_transpose(%ctx) ins(%dequant, %weights : tensor<1x2x2x3xf32>, tensor<2x3x2x2xf32>) outs(%init : tensor<1x3x3x4xf32>) {{kernel_shape = [2, 2], strides = [1, 1], pads = [0, 0, 0, 0], dilations = [1, 1], group = 1 : i64, output_padding = [0, 0], ResultNames = [["deconv"]]}} : tensor<1x3x3x4xf32>
    %output_init = tensor.empty() : tensor<1x3x3x4xui8>
    %quantized = hip.quantize_linear(%ctx) ins(%conv, %scale : tensor<1x3x3x4xf32>, tensor<f32>) zero_point(%zero : tensor<ui8>) outs(%output_init : tensor<1x3x3x4xui8>) {{axis = 1 : i64, block_size = 0 : i64, precision = 0 : i64, saturate = 1 : i64, ResultNames = [["output_q"]]}} : tensor<1x3x3x4xui8>
    return %quantized : tensor<1x3x3x4xui8>''')
        if shared:
            text = text.replace('-> tensor<1x3x3x4xui8> {', '-> (tensor<1x3x3x4xui8>, tensor<2x3x2x2xf32>) {')
            text = text.replace('return %quantized : tensor<1x3x3x4xui8>', 'return %quantized, %weights : tensor<1x3x3x4xui8>, tensor<2x3x2x2xf32>')
        return text

    def test_quantized_transposed_convolution(self):
        for axis in (1, -3):
            with self.subTest(axis=axis):
                output = self.convert(self.quantized_transposed_convolution(axis), generic=True)
                self.assertIn('"xir.qlinear_transposed_conv2d"', output)
                self.assertNotIn('"xir.transposed_conv2d"', output)
                self.assertIn('dense<[[[[4, 16], [3, 15]], [[2, 14], [1, 13]]], [[[8, 20], [7, 19]], [[6, 18], [5, 17]]], [[[12, 24], [11, 23]], [[10, 22], [9, 21]]]]>', output)
                self.assertIn('tensor<3x2x2x2xi8>', output)
                self.assertIn('w_zero_point = [1 : i32, 2 : i32, 3 : i32]', output)
                self.assertIn('output_padding = [0, 0]', output)
                self.assertIn('ResultNames = [["output_q"]]', output)

    def test_quantized_transposed_convolution_shared_weight(self):
        output = self.convert(self.quantized_transposed_convolution(shared=True), generic=True)
        self.assertIn('"xir.qlinear_transposed_conv2d"', output)
        self.assertEqual(output.count('"xir.dequantize_linear"'), 1)
        self.assertIn('ResultNames = [["weight_dq"]]', output)

    def test_quantized_transposed_convolution_16bit(self):
        text = self.quantized_transposed_convolution().replace('ui8', 'ui16')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.qlinear_transposed_conv2d"', output)
        self.assertIn('tensor<1x3x4x3xui16>', output)

    def test_quantized_transposed_convolution_constant_branch_preserved(self):
        for indirect in (False, True):
            with self.subTest(indirect=indirect):
                text = self.quantized_transposed_convolution().replace('%input: tensor', '%unused: tensor')
                constant = '%raw_input' if indirect else '%input'
                prefix = f'{constant} = hip.constant {{value = dense<4> : tensor<1x2x2x3xui8>}} : tensor<1x2x2x3xui8>\n'
                if indirect:
                    prefix += '%input = "xir.reshape"(%raw_input) {shape = [1 : i32, 2 : i32, 2 : i32, 3 : i32]} : (tensor<1x2x2x3xui8>) -> tensor<1x2x2x3xui8>\n'
                text = text.replace('%scale = hip.constant', prefix + '%scale = hip.constant', 1)
                output = self.convert(text, generic=True)
                self.assertNotIn('"xir.qlinear_transposed_conv2d"', output)
                self.assertIn('"xir.transposed_conv2d"', output)

    def test_quantized_transposed_convolution_input_axis_preserved(self):
        text = self.quantized_transposed_convolution(axis=0)
        text = text.replace('dense<[0.5, 0.25, 0.125]>', 'dense<[0.5, 0.25]>').replace('dense<[1, 2, 3]>', 'dense<[1, 2]>')
        text = text.replace('tensor<3xf32>', 'tensor<2xf32>').replace('tensor<3xi8>', 'tensor<2xi8>')
        output = self.convert(text, generic=True)
        self.assertNotIn('"xir.qlinear_transposed_conv2d"', output)
        self.assertIn('"xir.transposed_conv2d"', output)

    def test_quantized_transposed_convolution_output_padding(self):
        text = self.quantized_transposed_convolution().replace('strides = [1, 1]', 'strides = [2, 2]').replace('output_padding = [0, 0]', 'output_padding = [1, 0]')
        text = text.replace('tensor<1x3x3x4x', 'tensor<1x3x5x6x')
        output = self.convert(text, generic=True)
        self.assertIn('"xir.qlinear_transposed_conv2d"', output)
        self.assertIn('output_padding = [1, 0]', output)
        self.assertIn('tensor<1x5x6x3xui8>', output)

    def test_pad_axes_and_fill(self):
        text = module("%input: tensor<2x3xf32>", "tensor<2x6xf32>", """%pads = hip.constant {value = dense<[1, 2]> : tensor<2xi64>} : tensor<2xi64>
    %axes = hip.constant {value = dense<[-1]> : tensor<1xi64>} : tensor<1xi64>
    %fill = hip.constant {value = dense<0.5> : tensor<f32>} : tensor<f32>
    %init = tensor.empty() : tensor<2x6xf32>
    %result = hip.pad(%ctx) ins(%input, %pads : tensor<2x3xf32>, tensor<2xi64>) cval(%fill : tensor<f32>) axes(%axes : tensor<1xi64>) outs(%init : tensor<2x6xf32>) {mode = "constant"} : tensor<2x6xf32>
    return %result : tensor<2x6xf32>""")
        output = self.convert(text, generic=True)
        self.assertIn('"xir.pad"', output)
        self.assertIn("paddings = [0 : i32, 0 : i32, 1 : i32, 2 : i32]", output)
        self.assertIn("constant_values = [5.000000e-01 : f32]", output)
        self.preserve(text.replace('mode = "constant"', 'mode = "wrap"'), '"hip.pad"')

    def test_batch_norm_channel_layout(self):
        for shape in ("2x3", "2x3x4x5"):
            with self.subTest(shape=shape):
                tensor = f"tensor<{shape}xf32>"
                text = module(f"%input: {tensor}, %param: tensor<3xf32>", tensor, f"""%init = tensor.empty() : {tensor}
    %result = hip.batch_norm(%ctx) ins(%input, %param, %param, %param, %param : {tensor}, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>, tensor<3xf32>) outs(%init : {tensor}) {{epsilon = 0.00001 : f32}} : {tensor}
    return %result : {tensor}""")
                output = self.convert(text, generic=True)
                self.assertIn('"xir.batchnorm"', output)
                self.assertEqual(output.count('"xir.transpose"'), 0 if shape == "2x3" else 2)

    def test_resize_modes(self):
        for mode, target in ((0, "NEAREST"), (1, "BILINEAR")):
            output = self.convert(resize(mode=mode))
            self.assertIn("xir.resize", output)
            self.assertIn(f'mode = "{target}"', output)
            self.assertIn("dense<[6, 8]> : tensor<2xi64>", output)
            self.assertIn("tensor<1x3x4x2xf32>", output)
            self.assertIn("tensor<1x6x8x2xf32>", output)

    def test_resize_coordinate_modes(self):
        for coordinate, name in enumerate(("half_pixel", "asymmetric", "align_corners", "pytorch_half_pixel")):
            output = self.convert(resize(coordinate=coordinate), generic=True)
            self.assertIn(f'coordinate_transformation_mode = "{name}"', output)

    def test_resize_nearest_modes(self):
        for nearest, name in enumerate(("round_prefer_floor", "round_prefer_ceil", "floor", "ceil")):
            output = self.convert(resize(mode=0, nearest=nearest), generic=True)
            self.assertIn(f'nearest_mode = "{name}"', output)

    def test_resize_explicit_scales_preserved(self):
        self.preserve(resize(extra=", scales = [1.0 : f64, 1.0 : f64, 2.1 : f64, 2.1 : f64]"), "hip.resize")

    def test_resize_channel_change_preserved(self):
        self.preserve(resize().replace("1x2x6x8", "1x4x6x8"), "hip.resize")

    def test_pooling(self):
        for global_pool in (False, True):
            for mode, target in ((0, "xir.avgpool2d"), (1, "xir.maxpool2d")):
                with self.subTest(global_pool=global_pool, mode=mode):
                    output = self.convert(pooling(global_pool, mode))
                    self.assertIn(target, output)
                    self.assertIn("tensor<1x5x6x2xf32>", output)
                    self.assertIn("global = " + str(global_pool).lower(), output)
                    self.assertIn("pad_mode = \"FLOOR\"", output)
                    self.assertIn("perms = [0 : i32, 3 : i32, 1 : i32, 2 : i32]", output)
                    if global_pool:
                        self.assertIn("kernel = [5, 6]", output)
                    else:
                        self.assertIn("kernel = [2, 3]", output)
                        self.assertIn("pad = [1, 2, 0, 1]", output)
                        self.assertIn("tensor<1x3x4x2xf32>", output)

    def test_average_pool_padding_count(self):
        for include_pad in (0, 1):
            output = self.convert(pooling(include_pad=include_pad))
            self.assertIn("count_include_pad = " + str(bool(include_pad)).lower(), output)

    def test_pool_layout_names(self):
        source = pooling(global_pool=True).replace(
            "%input: tensor<1x2x5x6xf32>",
            '%input: tensor<1x2x5x6xf32> {onnx.name = "image"}',
        ).replace("mode = 0", 'ResultNames = [["pooled"]], mode = 0')
        output = self.convert(source)
        self.assertIn('["image", ["Transpose", [1, 2, 5, 6], [0, 2, 3, 1], [1, 5, 6, 2]]]', output)
        self.assertIn('["pooled", ["Transpose", [1, 2, 1, 1], [0, 2, 3, 1], [1, 1, 1, 2]]]', output)
        self.assertIn('ResultNames = [["pooled"]]', output)

    def test_convolution_layout_names(self):
        source = convolution().replace("group = 1", 'ResultNames = ["convolved"], group = 1')
        output = self.convert(source)
        self.assertIn('["convolved", ["Transpose", [1, 3, 3, 5], [0, 2, 3, 1], [1, 3, 5, 3]]]', output)

    def test_resize_layout_names(self):
        output = self.convert(resize(extra=', ResultNames = [["resized"]]'))
        self.assertIn('["resized", ["Transpose", [1, 2, 6, 8], [0, 2, 3, 1], [1, 6, 8, 2]]]', output)

    def test_lp_pool_preserved(self):
        for global_pool in (False, True):
            self.preserve(pooling(global_pool, 2), "hip.global_pool" if global_pool else "hip.pool")

    def test_max_pool_indices_preserved(self):
        text = module(
            "%input: tensor<1x2x4x4xf32>",
            "(tensor<1x2x2x2xf32>, tensor<1x2x2x2xi64>)",
            """%init = tensor.empty() : tensor<1x2x2x2xf32>
    %indices = tensor.empty() : tensor<1x2x2x2xi64>
    %values, %locations = hip.pool(%ctx) ins(%input : tensor<1x2x4x4xf32>)
      outs(%init, %indices : tensor<1x2x2x2xf32>, tensor<1x2x2x2xi64>)
      {pool_mode = 1 : i64, kernel_shape = [2, 2], strides = [2, 2],
       pads = [0, 0, 0, 0], dilations = [1, 1], ceil_mode = 0 : i64,
       storage_order = 0 : i64, count_include_pad = 0 : i64, p = 2 : i64}
      : tensor<1x2x2x2xf32>, tensor<1x2x2x2xi64>
    return %values, %locations : tensor<1x2x2x2xf32>, tensor<1x2x2x2xi64>""",
        )
        self.preserve(text, "hip.pool")

    def test_unsupported_pool_attributes_preserved(self):
        for original, replacement in (
            ("ceil_mode = 0", "ceil_mode = 1"),
            ("dilations = [1, 1]", "dilations = [2, 1]"),
            ("storage_order = 0", "storage_order = 1"),
        ):
            with self.subTest(attribute=original):
                self.preserve(pooling().replace(original, replacement), "hip.pool")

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

    def test_min(self):
        self.assertIn("xir.min", self.convert(binary("min")))

    def test_subtract(self):
        self.assertIn("xir.sub", self.convert(binary("sub")))

    def test_clip_from_max_min(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                output = self.convert(clipping(reverse=reverse))
                self.assertIn("xir.clamp", output)
                self.assertNotIn("xir.min", output)
                self.assertNotIn("xir.relu", output)
                self.assertIn("max = 6.000000e+00", output)
                self.assertIn("min = 0.000000e+00", output)

    def test_clip_nonzero_lower_bound(self):
        output = self.convert(clipping(lower="-1.0", upper="1.0"))
        self.assertIn("xir.clamp", output)
        self.assertNotIn("xir.max", output)
        self.assertNotIn("xir.min", output)
        self.assertIn("min = -1.000000e+00", output)

    def test_clip_unsupported_bounds_stay_binary(self):
        for lower, upper in (("2.0", "1.0"), ("0.0", "0x7FC00000")):
            with self.subTest(lower=lower, upper=upper):
                output = self.convert(clipping(lower=lower, upper=upper))
                self.assertIn("xir.min", output)
                self.assertNotIn("xir.clamp", output)

    def test_clip_keeps_shared_relu(self):
        text = clipping().replace(
            ") -> tensor<2x3xf32>", ") -> (tensor<2x3xf32>, tensor<2x3xf32>)", 1
        ).replace(
            "return %result : tensor<2x3xf32>",
            "return %result, %relu : tensor<2x3xf32>, tensor<2x3xf32>",
        )
        output = self.convert(text)
        self.assertIn("xir.clamp", output)
        self.assertIn("xir.relu", output)

    def test_integer_min(self):
        self.assertIn("xir.min", self.convert(binary("min", "i32")))

    def test_preserve_divide(self):
        self.preserve(binary("div"), '"hip.div"')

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
        output = self.partial(binary("div"))
        self.assertIn('"hip.div"', output)
        self.assertIn("!hip.context", output)
        self.assertIn('"tensor.empty"', output)

    def test_convert_both_sides_of_unsupported_unary(self):
        text = module(
            "%left: tensor<2x3xf32>, %right: tensor<2x3xf32>",
            "tensor<2x3xf32>",
            """%init = tensor.empty() : tensor<2x3xf32>
    %sum = hip.add(%ctx) ins(%left, %right : tensor<2x3xf32>, tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
    %unsupported = hip.erf(%ctx) ins(%sum : tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) : tensor<2x3xf32>
    %result = hip.mul(%ctx) ins(%unsupported, %left : tensor<2x3xf32>, tensor<2x3xf32>) outs(%init : tensor<2x3xf32>) -> tensor<2x3xf32>
    return %result : tensor<2x3xf32>""",
        )
        output = self.partial(text)
        self.assertIn('"xir.add"', output)
        self.assertIn('"hip.erf"', output)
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
