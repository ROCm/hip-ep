#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Generate with Qwen3-0.6B in vLLM on hip-ep and compare with Transformers."""

import argparse
import time

import nonet  # isort: skip  first: blocks network use before vLLM loads

# Greedy FP16 output of Hugging Face Transformers for the same prompts.
EXPECTED = {
    "The capital of France is": [12095, 13, 576, 6722, 315, 15344, 374, 21718, 13, 576, 6722, 315, 17689, 374, 24081, 13],
    "def fibonacci(n):": [198, 262, 421, 308, 621, 220, 15, 510, 286, 470, 220, 15, 198, 262, 4409, 308],
    "Once upon a time, in a small village": [11, 1052, 572, 264, 3908, 3743, 6941, 444, 10524, 879, 12163, 304, 264, 11340, 14126, 22865],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="local directory of Qwen/Qwen3-0.6B")
    args = parser.parse_args()

    from vllm import LLM, SamplingParams

    llm = LLM(
        model=args.model,
        dtype="float16",
        max_model_len=512,
        max_num_seqs=4,
        gpu_memory_utilization=0.3,
        kv_cache_memory_bytes=256 * 2**20,
        async_scheduling=False,
        distributed_executor_backend="uni",
    )
    # seed: vLLM's default overflows NumPy's 32-bit integers on Windows.
    # ignore_eos, not min_tokens: the latter needs an op of vllm._C.
    sampling = SamplingParams(temperature=0, seed=0, max_tokens=16, ignore_eos=True)
    outputs = llm.generate(list(EXPECTED), sampling, use_tqdm=False)
    start = time.time()
    outputs = llm.generate(list(EXPECTED), sampling, use_tqdm=False)
    seconds = time.time() - start

    matches = 0
    for output in outputs:
        match = list(output.outputs[0].token_ids) == EXPECTED[output.prompt]
        matches += match
        print("MATCH" if match else "DIFF", repr(output.prompt + output.outputs[0].text))
    from hipep_windows import kernel_library
    from pytorch_hip.vllm.compiler import compile_stats

    stats = compile_stats()
    print(f"hip-ep {stats}, attention calls {kernel_library.LIBRARY.calls}")
    print(f"second pass {seconds:.2f} s, open network ports {nonet.open_ports()}")
    if matches != len(EXPECTED) or stats["fallbacks"]:
        raise SystemExit("the output or the compilation differs from the reference")


if __name__ == "__main__":
    main()
