#!/usr/bin/env bash
# Remove uniform-flow wakeref runs (funif_wakeref_*) from Lustre and local symlinks.
# Usage:
#   bash tools/cleanup_funif_wakeref.sh --dry-run
#   bash tools/cleanup_funif_wakeref.sh
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

LUSTRE_RUNS="/lustre/storeB/users/ansju8054/Projects/01-Active/2026-havvind-mix/mixtest_1d/runs"
LOCAL_RUNS="$(cd "$(dirname "$0")/.." && pwd)/runs"

for base in "$LUSTRE_RUNS" "$LOCAL_RUNS"; do
    if [[ ! -d "$base" ]]; then
        echo "Skipping missing directory: $base"
        continue
    fi
    shopt -s nullglob
    targets=("$base"/funif_wakeref_*)
    shopt -u nullglob
    echo "Found ${#targets[@]} funif_wakeref_* entries in $base"
    for t in "${targets[@]}"; do
        if [[ $DRY_RUN -eq 1 ]]; then
            echo "[dry-run] rm -rf $t"
        else
            rm -rf "$t"
        fi
    done
done
