#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""vLLM platform plugin: hip-ep compiles the model, hip-ep attention serves it.

Installing the wheel registers the ``hipep`` entry point in vLLM's
``vllm.platform_plugins`` group. ``VLLM_PLUGINS=hipep`` activates it; see
``docs/pytorch_vllm.md``. This module imports neither vLLM nor torch, so vLLM
can read the entry point in every process without paying for either.
"""

import os

PLUGIN_NAME = "hipep"
PLATFORM_QUALNAME = "pytorch_hip.vllm.platform.HipepPlatform"

# The plugin owns vLLM's compilation and its compile cache; these are forced on
# activation because vLLM reads them lazily, in every process.
FORCED_ENVIRONMENT = {
    # hip-ep returns no cache handle, so vLLM must neither look one up nor
    # serialize an AOT artifact of callables that cannot be serialized.
    "VLLM_DISABLE_COMPILE_CACHE": "1",
    "VLLM_USE_AOT_COMPILE": "0",
    "VLLM_USE_MEGA_AOT_ARTIFACT": "0",
}


def explicitly_enabled(environ=None):
    """Whether ``VLLM_PLUGINS`` names this plugin.

    vLLM loads every installed plugin when ``VLLM_PLUGINS`` is unset, and a
    platform plugin that claims the device beats the built-in ROCm platform. An
    installed wheel must therefore not change a user's vLLM unless asked to.
    """
    value = (os.environ if environ is None else environ).get("VLLM_PLUGINS")
    if value is None:
        return False
    return PLUGIN_NAME in (name.strip() for name in value.split(","))


def register_platform():
    """The ``vllm.platform_plugins`` entry point.

    vLLM calls this in every process that resolves its platform, twice per
    process, so it must stay cheap and idempotent.
    """
    if not explicitly_enabled():
        return None
    os.environ.update(FORCED_ENVIRONMENT)
    return PLATFORM_QUALNAME
