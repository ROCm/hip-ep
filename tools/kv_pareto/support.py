#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#

"""Strict ORT GPU buffers, shader bandwidth reference and Linux telemetry."""

import ctypes as C
import glob
import os
import time
from pathlib import Path
import numpy as np
import onnxruntime as ort

_device = None


def session(path, profile=False, custom_ops_library=None, provider_options=None):
    global _device
    if _device is None:
        library = os.environ["HIPEP_EP_LIBRARY"]
        ort.capi._pybind_state.register_execution_provider_library("hipgpu", library)
        _device = next(
            d for d in ort.capi._pybind_state.get_ep_devices() if d.ep_name == "hipgpu"
        )
    so = ort.SessionOptions()
    if custom_ops_library is not None:
        so.register_custom_ops_library(str(custom_ops_library))
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options = {"artifact_format": os.getenv("HIPEP_ARTIFACT_FORMAT", "LLVM_IR")}
    options.update(provider_options or {})
    so.add_provider_for_devices([_device], options)
    so.enable_profiling = profile
    if profile:
        so.profile_file_prefix = str(Path.cwd() / "profile")
    return ort.InferenceSession(str(path), sess_options=so)


class Device:
    """Use the EP's advertised allocator, retaining its exact memory identity."""

    def __init__(self):
        self.memory = _device.memory_info(ort.OrtDeviceMemoryType.DEFAULT)
        self.hip = C.CDLL(str(Path(os.environ["HIP_PATH"]) / "lib/libamdhip64.so"))
        self.hip.hipMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
        self.hip.hipMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
        self.hip.hipDeviceSynchronize.argtypes = []

    def check(self, rc):
        if rc:
            raise RuntimeError(f"HIP call failed: {rc}")

    def empty(self, shape, dtype):
        return ort.OrtValue.ortvalue_from_shape_and_type(
            shape, np.dtype(dtype), memory_info=self.memory
        )

    def zeros(self, shape, dtype):
        v = self.empty(shape, dtype)
        self.check(
            self.hip.hipMemset(
                v.data_ptr(), 0, int(np.prod(shape)) * np.dtype(dtype).itemsize
            )
        )
        return v

    def upload(self, a, target=None):
        a = np.asarray(a)
        if not a.flags.c_contiguous:
            a = np.ascontiguousarray(a)
        target = self.empty(a.shape, a.dtype) if target is None else target
        assert tuple(target.shape()) == a.shape
        assert np.dtype(ort_dtype(target.data_type())) == a.dtype
        self.check(self.hip.hipMemcpy(target.data_ptr(), a.ctypes.data, a.nbytes, 1))
        return target

    def read(self, v):
        dtype = ort_dtype(v.data_type())
        a = np.zeros(v.shape(), dtype)
        self.check(self.hip.hipMemcpy(a.ctypes.data, v.data_ptr(), a.nbytes, 2))
        return a

    def sync(self):
        self.check(self.hip.hipDeviceSynchronize())


def ort_dtype(name):
    return {
        "tensor(float16)": np.float16,
        "tensor(float)": np.float32,
        "tensor(int32)": np.int32,
        "tensor(int64)": np.int64,
        "tensor(int8)": np.int8,
        "tensor(uint8)": np.uint8,
    }[name]


def gpu_state():
    """Cheap sysfs/proc snapshot; never read inside the timed interval."""
    state = {"loadavg": Path("/proc/loadavg").read_text().split()[:3]}
    for card in sorted(Path("/sys/class/drm").glob("card*/device")):
        if not (card / "pp_dpm_sclk").exists():
            continue
        for name in ["pp_dpm_sclk", "pp_dpm_mclk"]:
            current = [
                line.split(":")[1].strip(" *")
                for line in (card / name).read_text().splitlines()
                if line.endswith("*")
            ]
            state[name] = current[0] if current else None
        state["performance_level"] = (
            (card / "power_dpm_force_performance_level").read_text().strip()
        )
        hwmon = next(card.glob("hwmon/hwmon*"), None)
        if hwmon:
            state["temp_c"] = int((hwmon / "temp1_input").read_text()) / 1000
            for power in ["power1_average", "power1_input"]:
                if (hwmon / power).exists():
                    state["power_w"] = int((hwmon / power).read_text()) / 1e6
                    break
        break
    return state


class StreamReference:
    """Event-timed shader streaming kernel over EP-allocated buffers.

    Uses hip-ep's own hip_elementwise_add (reads two arrays, writes one) on the
    same allocator and HIP runtime as attention. hipMemcpy device-to-device is
    not used: on this APU it reaches only ~23-38 GB/s through the copy path,
    while shader kernels, including stock attention, reach ~155 GB/s.
    """

    def __init__(self, device, array_bytes):
        self.device, self.count = device, array_bytes // 2
        self.arrays = [device.zeros((self.count,), np.float16) for _ in range(3)]
        self.kernels = C.CDLL(os.environ["HIPEP_KERNEL_LIBRARY"])
        self.kernels.hip_elementwise_add.argtypes = [C.c_void_p] * 4 + [
            C.c_int64,
            C.c_int,
        ]
        hip = device.hip
        hip.hipEventCreate.argtypes = [C.POINTER(C.c_void_p)]
        hip.hipEventRecord.argtypes = [C.c_void_p, C.c_void_p]
        hip.hipEventSynchronize.argtypes = [C.c_void_p]
        hip.hipEventElapsedTime.argtypes = [
            C.POINTER(C.c_float),
            C.c_void_p,
            C.c_void_p,
        ]
        hip.hipEventDestroy.argtypes = [C.c_void_p]
        self.events = [C.c_void_p(), C.c_void_p()]
        for e in self.events:
            device.check(hip.hipEventCreate(C.byref(e)))

    def measure(self, reps=20, warm=3):
        hip, (start, stop) = self.device.hip, self.events
        a, b, out = (x.data_ptr() for x in self.arrays)
        times = []
        for i in range(warm + reps):
            self.device.check(hip.hipEventRecord(start, None))
            rc = self.kernels.hip_elementwise_add(None, a, b, out, self.count, 1)
            self.device.check(hip.hipEventRecord(stop, None))
            self.device.check(hip.hipEventSynchronize(stop))
            assert rc == 0, rc
            ms = C.c_float()
            self.device.check(hip.hipEventElapsedTime(C.byref(ms), start, stop))
            if i >= warm:
                times.append(ms.value)
        median = float(np.median(times))
        traffic = 3 * self.count * 2
        return {
            "traffic_bytes": traffic,
            "median_ms": median,
            "ms": times,
            "traffic_gbps": traffic / (median * 1e-3) / 1e9,
        }

    def close(self):
        for e in self.events:
            self.device.hip.hipEventDestroy(e)
        self.arrays.clear()


def gpu_sysfs():
    for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
        if os.path.exists(f"{dev}/mem_info_gtt_used"):
            return dev
    return None


def read_int(path):
    try:
        return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def gpu_snapshot(dev):
    snap = {"t": time.time()}
    if dev:
        snap["gtt_used"] = read_int(f"{dev}/mem_info_gtt_used")
        snap["vram_used"] = read_int(f"{dev}/mem_info_vram_used")
        snap["gpu_busy"] = read_int(f"{dev}/gpu_busy_percent")
        hw = glob.glob(f"{dev}/hwmon/hwmon*")
        if hw:
            snap["temp_c"] = (read_int(f"{hw[0]}/temp1_input") or 0) / 1000
            power = read_int(f"{hw[0]}/power1_average") or read_int(
                f"{hw[0]}/power1_input"
            )
            snap["power_w"] = power / 1e6 if power else None
            snap["sclk_hz"] = read_int(f"{hw[0]}/freq1_input")
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("MemAvailable", "MemTotal"):
            mem[key] = int(value.split()[0]) * 1024
    snap["mem_available"] = mem.get("MemAvailable")
    return snap


def tree_rss(pid):
    """RSS (bytes) of pid and its descendants."""
    total, todo = 0, [pid]
    while todo:
        p = todo.pop()
        try:
            for line in Path(f"/proc/{p}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
            for task in Path(f"/proc/{p}/task").iterdir():
                children = (task / "children").read_text().split()
                todo.extend(int(c) for c in children)
        except OSError:
            pass
    return total


def peaks(window, idle):
    def mx(key):
        values = [s[key] for s in window if s.get(key) is not None]
        return max(values) if values else None

    out = {k: mx(k) for k in ("gtt_used", "vram_used", "rss", "temp_c", "power_w")}
    avail = [s["mem_available"] for s in window if s.get("mem_available")]
    if avail and idle.get("mem_available"):
        out["system_mem_drop"] = idle["mem_available"] - min(avail)
    if out["gtt_used"] is not None and idle.get("gtt_used") is not None:
        out["gtt_over_idle"] = out["gtt_used"] - idle["gtt_used"]
    return out


def register_device():
    global _device
    if _device is None:
        ort.capi._pybind_state.register_execution_provider_library(
            "hipgpu", os.environ["HIPEP_EP_LIBRARY"]
        )
        _device = next(
            d for d in ort.capi._pybind_state.get_ep_devices() if d.ep_name == "hipgpu"
        )
