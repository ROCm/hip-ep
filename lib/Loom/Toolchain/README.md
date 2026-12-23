<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Loom toolchain

The Loom backend (`HIP_EP_ENABLE_LOOM=ON`) compiles packed matmuls with Loom
tools built from one pinned hrx-system commit. The source is the
`third_party/hrx-system` submodule, and its gitlink is the pin. Only Loom
builds need it; builds without Loom never read it.

```sh
git submodule update --init --depth 1 third_party/hrx-system
python3 lib/Loom/Toolchain/build_toolchain.py \
  --work /path/to/new/build-dir --prefix /path/to/toolchain --jobs 8 -- \
  -DCMAKE_C_COMPILER=<clang> -DCMAKE_CXX_COMPILER=<clang++> -DIREE_ROCM_PATH=<rocm>
```

hrx-system's code generators need Python 3.12 or newer on every platform.

On Windows, run it from an x64 Native Tools prompt with MSVC as the compiler,
TheRock's Windows SDK as `IREE_ROCM_PATH`, and CMake 4.2 or newer, which
hrx-system requires there (`pip install cmake==4.4.4` gives the version its
Windows CI uses). The tools are installed as `.exe` files. PowerShell splits
an unquoted `-D` argument at `.` and `:`, so quote each one:

```powershell
python lib/Loom/Toolchain/build_toolchain.py `
  --work C:\path\to\new\build-dir --prefix C:\path\to\toolchain --jobs 8 -- `
  '-DCMAKE_C_COMPILER=cl.exe' '-DCMAKE_CXX_COMPILER=cl.exe' '-DIREE_ROCM_PATH=C:/path/to/therock'
```

A Windows checkout made before `.gitattributes` kept Loom's files LF has CRLF
copies of them, so its `prepare_sources` and package hashes differ from a
Linux checkout of the same commit. Refresh those files, which discards local
changes to them, and then rebuild the toolchain. From Git Bash:

```sh
git ls-files -z -- lib/Loom test/unit/loom test/lit/Loom | xargs -0 rm -f
git checkout -- lib/Loom test/unit/loom test/lit/Loom
```

`--depth 1` fetches only the pinned commit; without it, Git also fetches the
commit's whole history. `build.py` runs that command itself for a Loom build
(`--cmake_extra_defines HIP_EP_ENABLE_LOOM=ON`) when the submodule is not
initialized.
The builder fetches nothing. It builds the submodule checkout and refuses one
that is not at the gitlink's commit or has local changes. `--source <checkout>`
builds another hrx-system checkout under the same check, such as an existing
clone during development.
`--targets` lists the AMDGPU processors the tools can generate code for
(default `gfx1151;gfx1201`, the boards the recipes are qualified on); the
backend compiles packed matmuls only for those processors.
The builder installs the tools under `<prefix>/bin` and writes
`<prefix>/toolchain.json` with the checkout's revision and tree, the targets
and each tool's SHA-256.
Configure hip-ep with `-DHIP_EP_ENABLE_LOOM=ON -DHIP_EP_LOOM_TOOLCHAIN=<prefix>`.
Configuration fails early, with the command above, when the submodule is not
initialized. It also fails when the checkout is not at the gitlink's commit,
when the manifest names another revision or tree, or when a tool's hash
differs. Only model compilation runs the tools; inference does not need them.

**Moving the pin.** Fetch and check out the new commit in the submodule
(`git -C third_party/hrx-system fetch --depth 1 origin <commit>`, then
`git -C third_party/hrx-system checkout <commit>`), commit the gitlink with
`git add third_party/hrx-system`, and rebuild the toolchain.

**Required Loom change.** Packed matmuls need ROCm/hrx-system#3770 (issue-time
scalars for compiled commands), which is not merged yet. The pin is therefore
ROCm/hrx-system `main` at `4736594d` (which already has ROCm/hrx-system#3802,
keeping compile time low for kernels that specialize many inlined branches on
a launch parameter) plus #3770 rebased as one commit, published as the tag
`hip-ep-pin-4` of the public fork https://github.com/fhanuman/hrx-system,
which `.gitmodules` names. When #3770 merges, a follow-up points the
submodule's URL in `.gitmodules` at ROCm/hrx-system and moves the gitlink to
the merged commit.

**hip-loom-prepare.** The builder also builds `hip-loom-prepare` from
`lib/Loom/Tools/prepare` inside the Loom build and records a hash of
those sources in `toolchain.json` (`prepare_sources`); configuration fails
when the tree's sources differ, so an edited tool needs a rebuilt toolchain.
The tool uses Loom internals (IR, value facts, command programs) rather than a
public Loom interface, so a pin move can require changes to it; the goal is to
move what it needs behind Loom's `loomc` API.
