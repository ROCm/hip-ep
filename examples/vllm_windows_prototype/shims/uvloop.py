#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Stub uvloop for Windows (uvloop has no Windows build): delegate to asyncio.
vllm.v1.utils imports it unconditionally; only server entrypoints actually call it."""
import asyncio
from asyncio import new_event_loop, run, Runner  # noqa: F401
EventLoopPolicy = asyncio.DefaultEventLoopPolicy if hasattr(asyncio, "DefaultEventLoopPolicy") else object
Loop = asyncio.AbstractEventLoop
def install():
    pass
