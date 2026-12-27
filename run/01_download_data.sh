#!/usr/bin/env bash
# Download DSEC into $DATA. Safe to re-run; finished recordings are skipped.
# Usage: bash run/01_download_data.sh [train night test]
source "$(dirname "$0")/common.sh"
activate
for part in ${@:-train night test}; do bash scripts/data/download_dsec.sh "$DATA" "$part"; done
