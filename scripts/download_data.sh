#!/usr/bin/env bash
set -euo pipefail

url=${1:-${DATA_URL:-'https://github.com/g1239/DeepSink/releases/download/data-v1'}}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ "$url" == '<DATA_URL>' ]]; then
    printf '%s\n' 'Set DATA_URL to the directory URL hosting coco-96.npz and parti-96.npz.' >&2
    exit 2
fi
dest="$root/data/head_stats"
mkdir -p -- "$dest"
for file in coco-96.npz parti-96.npz; do
    curl --fail --location --retry 2 --output "$dest/$file.part" "${url%/}/$file"
    mv -- "$dest/$file.part" "$dest/$file"
done
