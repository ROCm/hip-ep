#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""A vLLM platform that needs only torch.cuda: no amdsmi, vllm._C or Triton."""

from functools import cache

import torch
from vllm.platforms.interface import DeviceCapability, Platform, PlatformEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

ATTENTION_BACKEND = "hipep_windows.attention.WindowsAttentionBackend"
register_backend(AttentionBackendEnum.CUSTOM, ATTENTION_BACKEND)


class WindowsPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "cuda"
    simple_compile_backend = "eager"
    device_type = "cuda"
    dispatch_key = "CUDA"
    ray_device_key = "GPU"
    dist_backend = "gloo"  # no RCCL on Windows; single process only needs a trivial group
    device_control_env_var = "HIP_VISIBLE_DEVICES"

    # Only the dtypes we validated on this GPU; FP16 first (task requirement).
    @property
    def supported_dtypes(self):
        return [torch.float16, torch.bfloat16, torch.float32]

    def is_cuda_alike(self) -> bool:  # many vLLM paths gate torch.cuda usage on this
        return True

    @classmethod
    def import_kernels(cls) -> None:
        pass  # no compiled extension

    @classmethod
    def set_device(cls, device):
        torch.cuda.set_device(device)
        _ = torch.zeros(1, device=device)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    @classmethod
    @cache
    def get_device_capability(cls, device_id: int = 0):
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.cuda.get_device_name(device_id)

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        return f"hip-{device_id}"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        return torch.cuda.get_device_properties(device_id).total_memory

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        return False

    @classmethod
    def get_current_memory_usage(cls, device=None) -> float:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.max_memory_allocated(device)

    @classmethod
    def get_compile_backend(cls) -> str:
        return "hipep_windows.compiler.WindowsCompiler"

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config):
        from vllm.config.kernel import IrOpPriorityConfig

        return IrOpPriorityConfig.with_default(["native"])

    @classmethod
    def check_and_update_config(cls, vllm_config) -> None:
        from vllm.config.compilation import CompilationMode, CUDAGraphMode

        # vllm._cpu_ops reads the current platform, so it cannot be imported
        # while this module still defines it.
        from . import cpu_ops

        cpu_ops.install()
        vllm_config.parallel_config.worker_cls = "hipep_windows.worker.WindowsWorker"
        config = vllm_config.compilation_config
        config.cudagraph_mode = CUDAGraphMode.NONE
        if config.mode == CompilationMode.VLLM_COMPILE:
            config.backend = cls.get_compile_backend()
            config.custom_ops = ["none"]
            config.inductor_compile_config["force_disable_caches"] = True
            # These passes look up ops of the missing vllm._C.
            for name in vars(config.pass_config):
                if name.startswith("fuse_"):
                    setattr(config.pass_config, name, False)

    @classmethod
    def get_attn_backend_cls(
        cls, selected_backend, attn_selector_config, num_heads=None
    ) -> str:
        return ATTENTION_BACKEND

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm.distributed.device_communicators.base_device_communicator.DeviceCommunicatorBase"

    @classmethod
    def inference_mode(cls):
        return torch.inference_mode(mode=True)

    @classmethod
    def device_count(cls) -> int:
        return torch.cuda.device_count()

    @classmethod
    def use_all_gather(cls) -> bool:
        return True

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        # False leaves compile_sizes unset, which vLLM's piecewise backend needs.
        return True

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True  # attention stays a torch.ops.vllm custom op => piecewise split point

    @classmethod
    def get_punica_wrapper(cls) -> str:
        raise NotImplementedError

    @classmethod
    def stateless_init_device_torch_dist_pg(cls, backend, prefix_store, group_rank, group_size, timeout):
        raise NotImplementedError

    @classmethod
    def uses_standalone_cpu_model_runner(cls) -> bool:
        # Selects the no-Triton MRV2 code paths (warmup, kernel-warmup) elsewhere in the engine.
        return True

    @classmethod
    def check_if_supports_dtype(cls, dtype) -> None:
        pass  # fp16/bf16/fp32 all run through rocBLAS/hipBLASLt on this device
