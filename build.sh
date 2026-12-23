#!/usr/bin/env bash
# Build inside a private work directory. Never modify an existing Strata installation.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
src="$root/work/Strata"
base=5e99cab09deed62e2628d2b5a710dfe99cee9ab8
case ${1:-} in ""|--prepare) ;; *) echo "Usage: bash build.sh [--prepare]" >&2; exit 2 ;; esac
if [[ ! -d "$src/.git" ]]; then
    mkdir -p work
    git clone --depth 1 --branch v0.2.36.1 https://github.com/Niko1221/Strata.git "$src"
fi
[[ $(git -C "$src" rev-parse HEAD) == "$base" ]] || { echo "Unexpected upstream revision" >&2; exit 1; }
if git -C "$src" apply --check "$root/atlas.patch" 2>/dev/null; then
    git -C "$src" apply "$root/atlas.patch"
elif ! git -C "$src" apply --reverse --check "$root/atlas.patch"; then
    echo "Patch conflict. Keep local edits and use a clean checkout." >&2
    exit 1
fi
while IFS= read -r -d '' file; do
    dest="$src/${file#src/}"
    mkdir -p "$(dirname "$dest")"
    if [[ -e "$dest" ]]; then
        cmp "$file" "$dest" || { echo "Refusing to overwrite $dest" >&2; exit 1; }
    else
        cp "$file" "$dest"
    fi
done < <(find src -type f ! -path '*/__pycache__/*' -print0)
python3 -m py_compile "$src/terminal/serve/"{aux19,server}.py
if [[ ${1:-} == --prepare ]]; then exit 0; fi
cmake -G Ninja -S "$src/engine/src/nemochonk" -B work/build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DNCX_FLEET_RPATH=OFF \
    '-DCMAKE_BUILD_RPATH=$ORIGIN' '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON
cmake --build work/build --target ncx atlas_vision --parallel "${JOBS:-3}"
install -m 755 work/build/ncx work/strata-nemochonk
