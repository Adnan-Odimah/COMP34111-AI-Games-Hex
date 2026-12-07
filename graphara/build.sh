#!/usr/bin/env bash
set -euo pipefail

if (( $# != 3 )); then
  echo "Usage: $0 GRAPHARA_SOURCE BLAZE_SOURCE BUILD_DIRECTORY" >&2
  exit 2
fi

script_directory=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
graphara_source=$(realpath "$1")
export BLAZE_PATH
BLAZE_PATH=$(realpath "$2")
build_directory=$(realpath -m "$3")
torch_root=$(python -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
torch_cxx11_abi=$(python -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')

cmake -S "$graphara_source/cpp_hex" -B "$build_directory" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$torch_root/share/cmake" -DWITH_CUDA=OFF
cmake --build "$build_directory" --parallel "${GRAPHARA_BUILD_JOBS:-2}"

mapfile -d '' objects < <(
  find "$build_directory/CMakeFiles/HexAra.dir" -name '*.cpp.o' ! -name main.cpp.o -print0
)
"${CXX:-c++}" -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI="$torch_cxx11_abi" \
  -I"$graphara_source/cpp_hex/hex_graph_game" \
  -I"$torch_root/include" -I"$torch_root/include/torch/csrc/api/include" -I"$BLAZE_PATH" \
  "$script_directory/convert.cpp" "${objects[@]}" \
  -L"$torch_root/lib" -Wl,-rpath,"$torch_root/lib" \
  -ltorch -ltorch_cpu -lc10 -pthread -o "$build_directory/graphara-corpus"
