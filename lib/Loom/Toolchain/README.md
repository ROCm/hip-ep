<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Loom toolchain

The Loom backend (`HIP_EP_ENABLE_LOOM=ON`) compiles packed matmuls with Loom
tools built from one pinned [ROCm/hrx-system](https://github.com/ROCm/hrx-system)
commit. [pin.json](pin.json) records the repository, the revision and its Git
tree; the build checks all three.

```sh
python3 lib/Loom/Toolchain/build_toolchain.py \
  --work /path/to/new/work-dir --prefix /path/to/toolchain --jobs 8 -- \
  -DCMAKE_C_COMPILER=<clang> -DCMAKE_CXX_COMPILER=<clang++> -DIREE_ROCM_PATH=<rocm>
```

`--repository <URL or local mirror>` fetches the same revision from elsewhere.
`--targets` lists the AMDGPU processors the tools can generate code for
(default `gfx1151;gfx1201`, the boards the recipes are qualified on); the
backend compiles packed matmuls only for those processors.
The builder installs the tools under `<prefix>/bin` and writes
`<prefix>/toolchain.json` with the revision, tree, targets and each tool's
SHA-256.
Configure hip-ep with `-DHIP_EP_ENABLE_LOOM=ON -DHIP_EP_LOOM_TOOLCHAIN=<prefix>`;
configuration fails if the manifest does not match `pin.json` or a tool's hash.
Only model compilation runs the tools; inference does not need them.

**Required Loom change.** Packed matmuls need ROCm/hrx-system#3770 (issue-time
scalars for compiled commands), which is not merged yet. The pin is therefore
ROCm/hrx-system `main` at `4736594d` (which already has ROCm/hrx-system#3802,
keeping compile time low for kernels that specialize many inlined branches on
a launch parameter) plus #3770 rebased as one commit, published as the tag
`hip-ep-pin-4` of the public fork https://github.com/fhanuman/hrx-system. When
#3770 merges, a one-line change moves `pin.json` to that ROCm/hrx-system
commit.

**hip-loom-prepare.** The builder also builds `hip-loom-prepare` from
`lib/Loom/Tools/prepare` inside the Loom build and records a hash of
those sources in `toolchain.json` (`prepare_sources`); configuration fails
when the tree's sources differ, so an edited tool needs a rebuilt toolchain.
The tool uses Loom internals (IR, value facts, command programs) rather than a
public Loom interface, so a pin move can require changes to it; the goal is to
move what it needs behind Loom's `loomc` API.
