#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run one FP32 inference convolution through torch.compile(backend="hipep")."""

import torch


def main():
    model = torch.nn.Conv2d(2, 3, kernel_size=3, bias=False).eval()
    x = torch.arange(128, dtype=torch.float32).reshape(1, 2, 8, 8) / 128
    with torch.inference_mode():
        model.weight.copy_(
            torch.arange(54, dtype=torch.float32).reshape(3, 2, 3, 3) / 54
        )
        expected = model(x)
        # require_full_compilation turns a fallback to PyTorch into an error.
        compiled = torch.compile(
            model.to("cuda:0"),
            backend="hipep",
            fullgraph=True,
            dynamic=False,
            options={"require_full_compilation": True},
        )
        result = compiled(x.to("cuda:0"))
        torch.testing.assert_close(result.cpu(), expected)
    print(f"Convolution matched eager PyTorch. Output shape {tuple(result.shape)}")


if __name__ == "__main__":
    main()
