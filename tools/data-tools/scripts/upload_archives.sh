#!/usr/bin/env bash
# Upload archives with rsync, retrying until each file succeeds.
set -euo pipefail

LOCAL_DIR="${1:-${LOCAL_DIR:-}}"
REMOTE="${2:-${REMOTE:-}}"
REMOTE_DIR="${3:-${REMOTE_DIR:-/data}}"
PATTERN="${PATTERN:-archive_*.tar.zst*}"
TIMEOUT="${TIMEOUT:-1000}"

if [ -z "$LOCAL_DIR" ] || [ -z "$REMOTE" ]; then
    echo "usage: $0 <local_dir> <user@host> [remote_dir]" >&2
    echo "env: PATTERN=archive_*.tar.zst* TIMEOUT=1000" >&2
    exit 2
fi

upload_file() {
    local file="$1"
    echo "==== upload to server: $file ===="
    until timeout "$TIMEOUT" rsync -avP --append-verify "$file" "${REMOTE}:${REMOTE_DIR}/"; do
        echo "$file interrupted or timed out, retrying in 5s..."
        sleep 5
    done
    echo "$file upload completed"
}

found=0
for file in "$LOCAL_DIR"/$PATTERN; do
    if [ -f "$file" ]; then
        upload_file "$file"
        found=$((found + 1))
    fi
done

if [ "$found" -eq 0 ]; then
    echo "no files matched $LOCAL_DIR/$PATTERN" >&2
    exit 1
fi
echo "all files uploaded successfully"
