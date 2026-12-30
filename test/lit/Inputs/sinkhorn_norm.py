#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Emit explicit SSA chains for the Sinkhorn normalization matcher."""


def emit_chain(name: str, rounds: int, swap_last_axis: bool = False) -> None:
    matrix = "tensor<2x3x4x4xf16>"
    scalar = "tensor<f16>"
    index = "tensor<1xi64>"
    reduced = ("tensor<2x3x1x4xf16>", "tensor<2x3x4x1xf16>")

    print(f"func.func @{name}(%ctx: !hip.context, %input: {matrix}) -> {matrix} {{")
    print(f"  %eps = hip.constant {{value = dense<0.125> : {scalar}}} : {scalar}")
    for axis in (2, 3):
        print(
            f"  %axis{axis} = hip.constant "
            f"{{value = dense<{axis - 4}> : {index}}} : {index}"
        )
        print(f"  %reduced{axis} = tensor.empty() : {reduced[axis - 2]}")
    print(f"  %matrix = tensor.empty() : {matrix}")
    print(
        f"  %x0 = hip.add(%ctx) ins(%input, %eps : {matrix}, {scalar}) "
        f"outs(%matrix : {matrix}) -> {matrix}"
    )
    for i in range(rounds):
        parity = (i + int(swap_last_axis and i == rounds - 1)) % 2
        axis = parity + 2
        reduced_type = reduced[parity]
        print(
            f"  %sum{i} = hip.reduce_sum(%ctx) "
            f"ins(%x{i}, %axis{axis} : {matrix}, {index}) "
            f"outs(%reduced{axis} : {reduced_type}) "
            f"{{reduced_axes = array<i64: {axis}>}} : {reduced_type}"
        )
        print(
            f"  %denom{i} = hip.add(%ctx) "
            f"ins(%sum{i}, %eps : {reduced_type}, {scalar}) "
            f"outs(%reduced{axis} : {reduced_type}) -> {reduced_type}"
        )
        print(
            f"  %x{i + 1} = hip.div(%ctx) "
            f"ins(%x{i}, %denom{i} : {matrix}, {reduced_type}) "
            f"outs(%matrix : {matrix}) : {matrix}"
        )
    print(f"  return %x{rounds} : {matrix}")
    print("}")


if __name__ == "__main__":
    emit_chain("alternating", 39)
    emit_chain("too_short", 38)
    emit_chain("wrong_axis", 39, swap_last_axis=True)
