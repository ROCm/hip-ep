#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run one FP32 inference convolution through torch.compile(backend="hipep").

The batch size is dynamic: one compilation serves every batch size.
Convolution takes a dynamic batch only, so the channel and spatial extents stay
static.
"""

import torch


def main():
    model = torch.nn.Conv2d(2, 3, kernel_size=3, bias=False).eval()
    # Dynamo specializes a batch of 0 or 1, so the example batches are larger.
    x = torch.arange(256, dtype=torch.float32).reshape(2, 2, 8, 8) / 256
    larger = torch.cat([x, x[:1] * 0.5])
    with torch.inference_mode():
        model.weight.copy_(
            torch.arange(54, dtype=torch.float32).reshape(3, 2, 3, 3) / 54
        )
        expected = model(x)
        expected_larger = model(larger)
        # require_full_compilation turns a fallback to PyTorch into an error.
        compiled = torch.compile(
            model.to("cuda:0"),
            backend="hipep",
            fullgraph=True,
            # dynamic=True would also make the spatial extents symbolic, which
            # convolution does not accept; mark only the batch dimension.
            dynamic=None,
            options={"require_full_compilation": True},
        )
        x_gpu = x.to("cuda:0")
        torch._dynamo.mark_dynamic(x_gpu, 0)
        result = compiled(x_gpu)
        torch.testing.assert_close(result.cpu(), expected)
        # A new batch size reuses the compilation instead of recompiling.
        result_larger = compiled(larger.to("cuda:0"))
        torch.testing.assert_close(result_larger.cpu(), expected_larger)
    print(
        "Convolution matched eager PyTorch at batch sizes "
        f"{result.shape[0]} and {result_larger.shape[0]}."
    )


if __name__ == "__main__":
    main()
