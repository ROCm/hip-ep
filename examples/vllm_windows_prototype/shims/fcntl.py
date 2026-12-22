#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Import-only stub of POSIX fcntl for Windows. vLLM's weight-cache / connector modules import it
at module level; none of those code paths (memfd, flock) run in the in-process offline setup."""
F_DUPFD_CLOEXEC = 1030
LOCK_EX, LOCK_SH, LOCK_UN, LOCK_NB = 2, 1, 8, 4
def fcntl(*a, **k): raise OSError("fcntl is not available on Windows")
def flock(*a, **k): raise OSError("fcntl is not available on Windows")
