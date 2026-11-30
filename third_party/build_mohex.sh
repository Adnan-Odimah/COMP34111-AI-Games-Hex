#!/usr/bin/env bash
# Build the pinned MoHex source used to generate the team's dataset.
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
path=third_party/mohex
source_dir=$repo/$path
bundle=$repo/third_party/mohex-corpus-source.bundle
build_dir=${1:-$repo/build/mohex}
revision=$(git -C "$repo" ls-files --stage -- "$path" | awk '$1 == "160000" && $3 == "0" {print $2}')
if [[ -z "$revision" ]]; then
    printf 'Could not resolve the MoHex submodule pin.\n' >&2
    exit 1
fi

git -C "$repo" submodule init -- "$path"
if [[ ! -e "$source_dir/.git" ]]; then
    url=$(git -C "$repo" config --get submodule.mohex.url)
    git clone -- "$url" "$source_dir"
    git -C "$repo" submodule absorbgitdirs -- "$path"
fi

if [[ -n "$(git -C "$source_dir" status --porcelain)" ]]; then
    printf 'MoHex source has local changes. Use a clean submodule checkout.\n' >&2
    exit 1
fi

# The bundle supplies the dataset revision on top of the public history.
if ! git -C "$source_dir" cat-file -e "$revision^{commit}" 2>/dev/null; then
    git -C "$source_dir" fetch --no-tags "$bundle" refs/heads/mohex-corpus-source
fi
git -C "$repo" submodule update --checkout --no-fetch -- "$path"

cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build_dir" --target mohex --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
