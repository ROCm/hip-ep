#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd "$(dirname "$0")" && pwd)
output_dir=${1:?Pass an output directory}
mkdir -p "$output_dir"
output_dir=$(cd "$output_dir" && pwd)
python_bin=$(command -v "${AIE_PYTHON:-python3}")
mlir_dir=$("$python_bin" -c 'import importlib.metadata as m; print(m.distribution("mlir-aie").locate_file("mlir_aie"))')
peano_dir=$("$python_bin" -c 'import importlib.metadata as m; print(m.distribution("llvm-aie").locate_file("llvm-aie"))')
aiecc_bin=$(dirname "$python_bin")/aiecc
cd "$output_dir"
"$peano_dir/bin/clang++" -O2 -std=c++20 --target=aie2p-none-unknown-elf \
  -D__AIE_API_AIE_ADF_HPP__ -DDIM_M=128 -DDIM_N=128 \
  -I"$mlir_dir/include" -I"$mlir_dir/include/aie_kernels" \
  -c "$source_dir/mm_direct.cc" -o mm_128x64x128.o
"$python_bin" "$source_dir/direct_graph.py" -M 4096 -K 5120 -N 1024 -m 128 -k 64 -n 128 > direct.mlir
"$aiecc_bin" --peano="$peano_dir" --alloc-scheme=basic-sequential \
  --no-xchesscc --no-compile-host --aie-generate-xclbin --aie-generate-npu-insts \
  --unified --dynamic-objFifos --xclbin-name=direct.xclbin \
  --npu-insts-name=direct.txt direct.mlir
