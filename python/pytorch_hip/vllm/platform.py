#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""The vLLM platform that routes compilation and attention to hip-ep."""

import torch
from vllm.platforms.rocm import RocmPlatform
from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

from . import PLUGIN_NAME

# vllm.config imports the current platform, which this module is being imported
# to define, so every vllm.config import below is made inside a method.
COMPILER_QUALNAME = "pytorch_hip.vllm.compiler.HipepCompiler"
ATTENTION_BACKEND_QUALNAME = "pytorch_hip.vllm.attention.HipepAttentionBackend"

# vLLM resolves AttentionBackendEnum[backend.get_name()] for every layer, and
# a backend outside the enum can only be CUSTOM. Every process imports this
# module when it resolves the platform, which is before any layer exists.
register_backend(AttentionBackendEnum.CUSTOM, ATTENTION_BACKEND_QUALNAME)


class HipepPlatform(RocmPlatform):
    """vLLM's ROCm platform with hip-ep as compiler and attention backend.

    ROCm keeps everything that is not compilation or attention: the worker,
    memory accounting, sampling and device handling.
    """

    # Only used for CustomOp.maybe_compile of ops vLLM hides from the model
    # compilation, and those must not need Triton, which Windows lacks.
    simple_compile_backend = "eager"

    @classmethod
    def get_compile_backend(cls) -> str:
        # vLLM instantiates this qualname as its CompilerInterface.
        return COMPILER_QUALNAME

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config) -> None:
        # ROCm's defaults turn on vLLM and AITER custom ops that hip-ep cannot
        # lower; check_and_update_config selects native ops only.
        pass

    @classmethod
    def check_and_update_config(cls, vllm_config) -> None:
        # vLLM runs this again on every VllmConfig.replace(), so it must stay
        # idempotent.
        from vllm.config.compilation import CompilationMode, CUDAGraphMode

        super().check_and_update_config(vllm_config)
        cls._check_supported(vllm_config)

        compilation_config = vllm_config.compilation_config
        # hip-ep refuses stream capture, and a compiled graph is not replayed.
        compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        if compilation_config.mode == CompilationMode.NONE:
            return
        if compilation_config.mode != CompilationMode.VLLM_COMPILE:
            raise ValueError(
                f"{PLUGIN_NAME} compiles through vLLM's piecewise compilation; "
                f"compilation mode {compilation_config.mode.name} is not supported"
            )
        if compilation_config.use_inductor_graph_partition:
            raise ValueError(
                f"{PLUGIN_NAME} splits the graph at attention itself; "
                "use_inductor_graph_partition is not supported"
            )
        compilation_config.use_inductor_graph_partition = False
        # CompilationConfig rejects a user-set backend other than inductor or
        # eager, so the platform sets it here, after that validation, and
        # CompilationConfig.__post_init__ is not run again on this object.
        compilation_config.backend = COMPILER_QUALNAME
        # hip-ep lowers aten ops, not vLLM's custom op kernels. ROCm's
        # default is "all" because the backend is not "inductor".
        compilation_config.custom_ops = [
            op for op in compilation_config.custom_ops if op != "all"
        ]
        if "none" not in compilation_config.custom_ops:
            compilation_config.custom_ops.append("none")
        # No cache handle is returned, so nothing may be cached.
        compilation_config.inductor_compile_config["force_disable_caches"] = True

    @classmethod
    def _check_supported(cls, vllm_config) -> None:
        if torch.version.hip is None:
            raise RuntimeError(f"{PLUGIN_NAME} requires a ROCm build of PyTorch")
        if vllm_config.parallel_config.world_size > 1:
            raise ValueError(f"{PLUGIN_NAME} supports a single GPU")
        if getattr(vllm_config, "lora_config", None) is not None:
            raise ValueError(f"{PLUGIN_NAME} does not support LoRA")
        model_config = vllm_config.model_config
        if model_config is not None and model_config.dtype != torch.float16:
            raise ValueError(
                f"{PLUGIN_NAME} supports FP16 only, but the model dtype is "
                f"{model_config.dtype}; pass --dtype float16"
            )

    @classmethod
    def get_default_ir_op_priority(cls, vllm_config):
        from vllm.config.kernel import IrOpPriorityConfig

        # Native implementations are plain aten ops, which hip-ep compiles.
        return IrOpPriorityConfig.with_default(["native"])

    @classmethod
    def get_attn_backend_cls(
        cls, selected_backend, attn_selector_config, num_heads=None
    ) -> str:
        from .attention import HipepAttentionBackend

        if selected_backend not in (None, AttentionBackendEnum.CUSTOM):
            raise ValueError(
                f"{PLUGIN_NAME} serves attention with its own backend; "
                f"--attention-backend {selected_backend.name} is not supported"
            )
        reasons = HipepAttentionBackend.validate_configuration(
            device_capability=cls.get_device_capability(),
            **attn_selector_config._asdict(),
        )
        if reasons:
            raise ValueError(
                f"{PLUGIN_NAME} attention cannot serve this model: "
                + "; ".join(reasons)
            )
        return ATTENTION_BACKEND_QUALNAME
