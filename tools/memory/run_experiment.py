#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Run OGA requests with phase markers in the HIP EP memory event stream.

Set HIPDNN_EP_MEMORY_TRACE=1 before starting Python. Cases are JSON objects
with name, prompt, max_length, max_tokens; CI's {case, config: {...}} also works.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import time


def mark(name, tokens=-1):
    name = re.sub(r"[^a-zA-Z0-9_.-]", "_", name)
    print(
        f"[MEMORY] time_ns={time.monotonic_ns()} action=mark owner=python category={name} backing=none ptr=0 bytes=0 tokens={tokens}",
        file=sys.stderr,
        flush=True,
    )


def render_prompt(model_path, tokenizer, text, has_image):
    config = json.loads((model_path / "tokenizer_config.json").read_text())
    template = config.get("chat_template")
    if not template:
        template = (model_path / "chat_template.jinja").read_text()
    if not config.get("bos_token"):
        template = template.replace("{{ bos_token }}", "")
    content = ([{"type": "image"}] if has_image else []) + [
        {"type": "text", "text": text}
    ]
    return tokenizer.apply_chat_template(
        json.dumps([{"role": "user", "content": content}]),
        template_str=template,
        add_generation_prompt=True,
    )


def run(args):
    import onnxruntime_genai as og

    items = json.loads(args.cases.read_text())
    selected = {
        str(item.get("case", item.get("name"))): item.get("config", item)
        for item in items
    }
    order = args.order.split(",") if args.order else list(selected)
    for cycle in range(args.cycles):
        mark(f"cycle{cycle}.load_begin")
        model = og.Model(str(args.model))
        processor = model.create_multimodal_processor()
        tokenizer = og.Tokenizer(model)
        images = og.Images.open(str(args.image)) if args.image else None
        mark(f"cycle{cycle}.loaded")
        for key in order:
            case = selected[key]
            prompt = (
                render_prompt(args.model, tokenizer, case["prompt"], images is not None)
                if args.chat_template
                else case["prompt"]
            )
            for repeat in range(args.repeat):
                label = f"cycle{cycle}.{key}.repeat{repeat}"
                mark(f"{label}.begin")
                inputs = (
                    processor(prompt, images=images) if images else processor(prompt)
                )
                shape = inputs["input_ids"].shape()
                prompt_tokens = shape[-1]
                mark(f"{label}.inputs", prompt_tokens)
                params = og.GeneratorParams(model)
                params.set_search_options(max_length=case["max_length"])
                generator = og.Generator(model, params)
                generator.set_inputs(inputs)
                count = 0
                limit = args.max_tokens or case["max_tokens"]
                while count < limit and not generator.is_done():
                    generator.generate_next_token()
                    count += 1
                    if count == 1:
                        mark(f"{label}.first_token", count)
                mark(f"{label}.done", count)
                del generator, params, inputs
                gc.collect()
                mark(f"{label}.generator_destroyed")
        del images, tokenizer, processor, model
        gc.collect()
        mark(f"cycle{cycle}.model_destroyed")
    mark("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument(
        "--order", help="Comma separated case names; repeated names are allowed"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--max-tokens", type=int)
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        mark("failed")
        print(f"Experiment failed: {error}", file=sys.stderr, flush=True)
        # Some failed native prefill paths cannot safely resume or tear down.
        # Preserve the partial ledger and isolate the next experiment process.
        os._exit(2)


if __name__ == "__main__":
    main()
