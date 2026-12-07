#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Check the real export's state layout with deterministic test data on two physical GPUs."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from types import SimpleNamespace
import traceback

from probe import adapters


def exercise(conn, gpu, args, sender):
    os.environ["HIP_VISIBLE_DEVICES"] = str(gpu["ordinal"])
    os.environ["PATH"] = str(args.bin) + os.pathsep + os.environ["PATH"]
    memory = None
    try:
        import numpy as np
        import onnx
        import onnxruntime as ort
        from onnx import helper
        from decoder import DTYPES, Decoder, Device, state_bindings

        with os.add_dll_directory(str(args.bin)):
            visible = adapters(args.bin)
            assert len(visible) == 1 and visible[0]["pci"] == gpu["pci"]
            device = Device(args.bin, gpu["name"])
            # Activate the HIP provider in this process before using its shared allocator.
            x = helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])
            y = helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])
            model = helper.make_model(
                helper.make_graph(
                    [helper.make_node("Add", ["x", "x"], ["y"])], "initialize", [x], [y]
                ),
                opset_imports=[helper.make_opsetid("", 21)],
                ir_version=10,
            )
            opts = ort.SessionOptions()
            opts.add_provider_for_devices([device.adapter], {"profile": "hip"})
            opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            session = ort.InferenceSession(model.SerializeToString(), sess_options=opts)
            result = device.run(session, {"x": np.ones(1, np.float32)})
            np.testing.assert_array_equal(device.host(result["y"]), [2])
            graph = onnx.load(
                str(args.model / "text.onnx"), load_external_data=False
            ).graph
            config = json.loads((args.model / "genai_config.json").read_text())[
                "model"
            ]["decoder"]
            state = Decoder.__new__(Decoder)  # Only the state API is under test.
            state.device, state.capacity, state.head_size = (
                device,
                args.length + 256,
                config["head_size"],
            )
            state.bindings = state_bindings(
                [i.name for i in graph.input], {i.name for i in graph.output}
            )
            state.inputs = {}
            state.length, state.state = 0, {}
            dtypes = {
                onnx.TensorProto.FLOAT: "tensor(float)",
                onnx.TensorProto.FLOAT16: "tensor(float16)",
                onnx.TensorProto.INT64: "tensor(int64)",
                onnx.TensorProto.INT32: "tensor(int32)",
            }
            for i in graph.input:
                if i.name in state.bindings:
                    spec = i.type.tensor_type
                    state.inputs[i.name] = SimpleNamespace(
                        type=dtypes[spec.elem_type],
                        shape=[d.dim_param or d.dim_value for d in spec.shape.dim],
                    )
            if sender:
                symbols = dict(
                    batch_size=1,
                    past_sequence_length=state.capacity,
                    kv_cache_dim=state.head_size,
                    max_cache_length=state.capacity,
                )
                digest = hashlib.sha256()
                for index, (name, spec) in enumerate(state.inputs.items()):
                    shape = tuple(symbols.get(d, d) for d in spec.shape)
                    data = np.full(shape, index + 1, dtype=DTYPES[spec.type])
                    data.flat[-1] = -index - 1
                    digest.update(data)
                    state.state[name] = device.upload(data)
                state.length = args.length
                history = np.array([[4199, 1503]], dtype=np.int64)
                digest.update(history)
                gpu_history = device.upload(history)
                conn.send((True, None))
                conn.recv()
                memory, handle = state.snapshot(gpu_history)
                conn.send((True, (handle, digest.hexdigest())))
                conn.recv()  # The receiver now owns an independent GPU copy.
            else:
                conn.send((True, None))
                handle, expected = conn.recv()
                history = state.restore(handle)
                conn.send((True, None))
                digest = hashlib.sha256()
                for value in state.state.values():
                    digest.update(device.host(value))
                digest.update(device.host(history))
                actual = digest.hexdigest()
                if actual != expected or state.length != args.length:
                    raise ValueError("State checksum or sequence position mismatch")
                conn.send(
                    (
                        True,
                        dict(
                            prompt_length=args.length,
                            decoder_tensors=len(state.state),
                            engram_history_tensors=1,
                            tensors=len(state.state) + 1,
                            mapped_bytes=handle[2],
                            sha256=actual,
                            receiver=visible[0],
                        ),
                    )
                )
    except BaseException:
        conn.send((False, traceback.format_exc()))
    finally:
        if memory:
            memory.close()
            memory.unlink()
        conn.close()


def receive(conn):
    ok, data = conn.recv()
    if not ok:
        raise RuntimeError(data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.bin, args.model = args.bin.resolve(), args.model.resolve()
    if args.length < 1:
        p.error("length must be positive")
    os.environ["PATH"] = str(args.bin) + os.pathsep + os.environ["PATH"]
    with os.add_dll_directory(str(args.bin)):
        gpus = adapters(args.bin)
    ctx = mp.get_context("spawn")
    send, recv = (ctx.Pipe() for _ in range(2))
    workers = []
    try:
        for pipe, name, sender in ((send, "9070 XT", True), (recv, "8060S", False)):
            (gpu,) = [g for g in gpus if name in g["name"]]
            proc = ctx.Process(target=exercise, args=(pipe[1], gpu, args, sender))
            proc.start()
            pipe[1].close()
            workers.append(proc)
        receive(recv[0])
        receive(send[0])
        start = time.perf_counter()
        send[0].send(None)
        data = receive(send[0])
        recv[0].send(data)
        receive(recv[0])
        elapsed = time.perf_counter() - start
        report = receive(recv[0])
        send[0].send(None)
        report.update(
            sender=next(g for g in gpus if "9070 XT" in g["name"]),
            handoff_seconds=elapsed,
            data="deterministic test values",
        )
        args.output.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
    finally:
        for pipe in (send, recv):
            pipe[0].close()
        for proc in workers:
            proc.join(10)
            if proc.is_alive():
                proc.terminate()
                proc.join()


if __name__ == "__main__":
    main()
