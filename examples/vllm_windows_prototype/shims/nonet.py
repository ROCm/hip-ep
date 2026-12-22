#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Licensed under the MIT License.
#
"""Single-process runs only: no network. Import before vLLM.

torch.distributed uses the no-op "fake" group (world size 1 has no peers), and
anything that would bind, listen or connect beyond loopback raises.
"""
import os, socket, subprocess
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore  # also registers "fake"

def _deny(what):
    def f(*a, **k): raise PermissionError(f"network use is disabled: {what}")
    return f
def _local(addr):
    return not isinstance(addr, tuple) or addr[0] in ("127.0.0.1", "::1", "localhost")
for name in ("bind", "connect", "connect_ex"):
    def wrap(self, addr, _o=getattr(socket.socket, name), _n=name):
        if not _local(addr): raise PermissionError(f"network use is disabled: {_n} {addr}")
        return _o(self, addr)
    setattr(socket.socket, name, wrap)
socket.socket.sendto = _deny("sendto")

_init, _new = dist.init_process_group, dist.new_group
def init_process_group(*a, world_size=1, **k):
    assert world_size in (1, -1), world_size
    return _init(backend="fake", store=FakeStore(), rank=0, world_size=1)
def new_group(ranks=None, *a, **k):
    return _new(ranks, backend="fake")
dist.init_process_group = dist.distributed_c10d.init_process_group = init_process_group
dist.new_group = dist.distributed_c10d.new_group = new_group
dist.TCPStore = dist.distributed_c10d.TCPStore = _deny("TCPStore")
for n in ("create_device", "create_default_device"):
    if hasattr(getattr(dist, "ProcessGroupGloo", None), n):
        setattr(dist.ProcessGroupGloo, n, staticmethod(_deny("gloo")))
try:
    import zmq
    for n in ("bind", "connect"):
        def z(self, addr, *a, _o=getattr(zmq.Socket, n), **k):
            if not str(addr).startswith("inproc://"): raise PermissionError(f"network use is disabled: zmq {addr}")
            return _o(self, addr, *a, **k)
        setattr(zmq.Socket, n, z)
except ImportError:
    pass

def open_ports():
    """This process's sockets that are not loopback only."""
    out = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout.splitlines()
    mine = [l.split() for l in out if l.split() and l.split()[-1] == str(os.getpid())]
    return [l for l in mine if not l[1].startswith(("127.0.0.1:", "[::1]:"))]
