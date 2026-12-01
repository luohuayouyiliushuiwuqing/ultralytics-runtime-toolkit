#!/usr/bin/env bash
# Verify, extract and merge dataset archives.
# usage: extract_archives.sh <compressed_dir> <dest_dir> <merged_dir> [--cleanup]
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "usage: $0 <compressed_dir> <dest_dir> <merged_dir> [--cleanup]" >&2
    exit 2
fi

COMPRESSED_DIR="$1"
DEST_DIR="$2"
MERGED_DIR="$3"
DEST_DIR="${DEST_DIR%/}"
MERGED_DIR="${MERGED_DIR%/}"
shift 3
CLEANUP=0
for arg in "$@"; do
    case "$arg" in
        -c|--cleanup) CLEANUP=1 ;;
        -h|--help)
            echo "usage: $0 <compressed_dir> <dest_dir> <merged_dir> [--cleanup]"
            exit 0
            ;;
        *) echo "unknown option: $arg" >&2; exit 2 ;;
    esac
done

mkdir -p "$COMPRESSED_DIR" "$DEST_DIR" "$MERGED_DIR"

found=0
for archive in "$COMPRESSED_DIR"/*.tar.zst "$COMPRESSED_DIR"/*.tar.xz "$COMPRESSED_DIR"/*.tar.gz; do
    [ -e "$archive" ] || continue
    found=$((found + 1))
    name=$(basename "$archive")
    sha_file="$archive.sha256"
    if [ -f "$sha_file" ]; then
        echo "verifying $name"
        ( cd "$(dirname "$archive")" && sha256sum -c "$(basename "$sha_file")" ) \
            || { echo "checksum failed, skipping $name" >&2; continue; }
    else
        echo "no checksum for $name, continuing without verification" >&2
    fi
    echo "extracting $name"
    case "$archive" in
        *.tar.zst) zstd -d -c "$archive" | tar -x -C "$DEST_DIR" ;;
        *.tar.xz) tar -xJf "$archive" -C "$DEST_DIR" ;;
        *.tar.gz) tar -xzf "$archive" -C "$DEST_DIR" ;;
        *) echo "unsupported archive: $name" >&2 ;;
    esac
done

if [ "$found" -eq 0 ]; then
    echo "no .tar.* archives in $COMPRESSED_DIR" >&2
    exit 1
fi

echo "merging into $MERGED_DIR"
find "$DEST_DIR" -type d -print0 | while IFS= read -r -d '' dir; do
    [ "$dir" = "$DEST_DIR" ] && continue
    rel="${dir#$DEST_DIR/}"
    mkdir -p "$MERGED_DIR/$rel"
done

find "$DEST_DIR" -type f -print0 | while IFS= read -r -d '' file; do
    rel="${file#$DEST_DIR/}"
    target="$MERGED_DIR/$rel"
    if [ -f "$target" ]; then
        base=$(basename "$target")
        dir=$(dirname "$target")
        ext="${base##*.}"
        stem="${base%.*}"
        counter=1
        while [ -f "$dir/$stem-$counter.$ext" ]; do
            counter=$((counter + 1))
        done
        target="$dir/$stem-$counter.$ext"
        echo "conflict: $rel -> $target" >&2
    fi
    mv "$file" "$target"
done

find "$DEST_DIR" -type d -empty -delete 2>/dev/null || true

if [ "$CLEANUP" -eq 1 ]; then
    echo "cleaning up $DEST_DIR"
    rm -rf "$DEST_DIR"
fi

echo "merged files: $(find "$MERGED_DIR" -type f | wc -l)"
echo "merged size: $(du -sh "$MERGED_DIR" | awk '{print $1}')"
