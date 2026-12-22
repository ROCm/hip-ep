#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Compare CPU and GPU token selection on one loaded, packaged OGA model."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import statistics
import time


def generate(oga, model, inputs, prompt_ids, ceiling, enable, seed):
    params = oga.GeneratorParams(model)
    params.set_search_options(
        batch_size=1,
        random_seed=seed,
        min_length=len(prompt_ids) + 128,
        max_length=ceiling,
    )
    generator = oga.Generator(model, params)
    generator.set_runtime_option("device_token_selection", "1" if enable else "0")
    start = time.perf_counter()
    if inputs is None:
        generator.append_tokens(prompt_ids)
    else:
        generator.set_inputs(inputs)
    generator.generate_next_token()
    first = time.perf_counter()
    count = 1
    while count < 128 and not generator.is_done():
        generator.generate_next_token()
        count += 1
    end = time.perf_counter()
    sequence = generator.get_sequence(0).tolist()
    del generator
    if count != 128 or sequence[: len(prompt_ids)] != prompt_ids:
        raise RuntimeError(
            "Generation changed the prompt IDs or requested output length"
        )
    return dict(
        gpu=enable,
        seed=seed,
        input_tokens=len(prompt_ids),
        ttft_ms=(first - start) * 1000,
        decode_ms=(end - first) * 1000 / 127,
        output_ids=sequence[len(prompt_ids) :],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument(
        "--multimodal", action="store_true", help="Use the processor with zero images"
    )
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Prompt already includes chat formatting",
    )
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--max-length", type=int)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("at least one measured pair is required")

    package = Path(__file__).resolve().parent
    bins = package / "bin"
    os.environ.update(
        PATH=str(bins) + os.pathsep + os.environ["PATH"],
        AMDGPU_EP_PATH=str(bins / "amdgpu-ep.dll"),
        THEROCK_DIST=str(package),
        OGA_STRIX_SAMPLING_DIAGNOSTICS="1",
    )
    dll_path = os.add_dll_directory(str(bins))
    ort = ctypes.CDLL(str(bins / "onnxruntime.dll"))
    genai = ctypes.CDLL(str(bins / "onnxruntime-genai.dll"))
    import onnxruntime_genai as oga

    model_dir = args.model.resolve()
    model = oga.Model(str(model_dir))
    tokenizer = oga.Tokenizer(model)
    prompt = args.prompt_file.read_text(encoding="utf-8")
    if not args.raw_prompt:
        chat = model_dir / "chat_template.jinja"
        template = chat.read_text(encoding="utf-8") if chat.is_file() else None
        content = (
            [{"type": "image"}, {"type": "text", "text": prompt}]
            if args.image
            else prompt
        )
        prompt = tokenizer.apply_chat_template(
            json.dumps([{"role": "user", "content": content}]), template_str=template
        )
    inputs = None
    if args.multimodal or args.image:
        processor = model.create_multimodal_processor()
        inputs = (
            processor(prompt, images=oga.Images.open(str(args.image.resolve())))
            if args.image
            else processor(prompt)
        )
        prompt_ids = inputs["input_ids"].as_numpy().ravel().tolist()
    else:
        prompt_ids = tokenizer.encode(prompt).tolist()

    config = json.loads((model_dir / "genai_config.json").read_text(encoding="utf-8"))
    search = config.get("search", {})
    ceiling = args.max_length or max(
        len(prompt_ids) + 128,
        search.get("max_length", config["model"]["context_length"]),
    )
    if ceiling < len(prompt_ids) + 128:
        parser.error("max-length must fit the prepared prompt and 128 output tokens")
    greedy = not search.get("do_sample", False) or search.get("top_k") == 1
    gains = []
    for rep in range(args.pairs + 1):
        pair = {}
        for enable in (False, True) if rep % 2 else (True, False):
            print(f"SAMPLING_ARM rep={rep} gpu={int(enable)}", flush=True)
            row = generate(oga, model, inputs, prompt_ids, ceiling, enable, 1800 + rep)
            pair[enable] = row
            if rep:
                print("SAMPLING_PAIR " + json.dumps(dict(row, rep=rep)), flush=True)
        if rep:
            before, after = pair[False], pair[True]
            if greedy and before["output_ids"] != after["output_ids"]:
                raise RuntimeError(f"Greedy tokens differed in pair {rep}")
            gains.append(100 * (before["decode_ms"] / after["decode_ms"] - 1))
    print(f"Median paired tokens/s gain: {statistics.median(gains):+.2f}%")
    _ = dll_path, ort, genai  # Keep loader handles alive through both arms.


if __name__ == "__main__":
    main()
