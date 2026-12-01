#!/usr/bin/env bash
# Compress folder_* split directories into tar.zst archives with sha256 files.
set -euo pipefail

BASE_DIR="${1:-${BASE_DIR:-}}"
if [ -z "$BASE_DIR" ]; then
    echo "usage: $0 <base_dir>" >&2
    echo "env: OUT_PREFIX=archive NPROC=8" >&2
    exit 2
fi

OUT_PREFIX="${OUT_PREFIX:-archive}"
NPROC="${NPROC:-$(nproc 2>/dev/null || echo 8)}"
command -v zstd >/dev/null 2>&1 || { echo "zstd not found" >&2; exit 1; }

export BASE_DIR OUT_PREFIX NPROC
mkdir -p "$BASE_DIR/compressed"

compress_folder() {
    folder="$1"
    name=$(basename "$folder")
    out_dir="$BASE_DIR/compressed"
    out_file="$out_dir/${OUT_PREFIX}_${name}.tar.zst"

    echo "Compressing $name -> $out_file"
    tar -cf - -C "$(dirname "$folder")" "$name" | zstd -T"$NPROC" -19 -o "$out_file"
    sha256sum "$out_file" > "$out_file.sha256"
    echo "Done: $out_file"
}

export -f compress_folder

find "$BASE_DIR" -maxdepth 1 -type d -name "folder_*" \
    | xargs -P"$NPROC" -I{} bash -c 'compress_folder "$@"' _ {}
