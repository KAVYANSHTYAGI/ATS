#!/usr/bin/env bash
# Resumable DSEC download of exactly what is used.   scripts/data/download_dsec.sh ROOT {train|test|all}
# train: left events + image timestamps for the 24 training and 2 validation sequences (flow only for validation)
# test:  left events of the 7 benchmark sequences; their window CSVs are in scripts/data/test_timestamps
# Stops (exit 2) when free space would drop below MIN_FREE_GB (default 20).
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,5p "$0"; exit 1; }
ROOT=$(realpath -m "$1"); WHAT=$2; MIN=${MIN_FREE_GB:-20}
BASE=https://download.ifi.uzh.ch/rpg/DSEC
HERE=$(cd "$(dirname "$0")" && pwd)
seqs() { (cd "$HERE/../.." && python -c "from atl.data.dsec import $1; print(' '.join($1))"); }
VAL="zurich_city_05_b zurich_city_11_c"
TRAIN24=$(cat "$HERE/official_train_seqs.txt")

room() { local free; free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
         [ "$free" -ge "$MIN" ] || { echo "low disk: ${free} GB free (< ${MIN})"; exit 2; }; }
zipped() {  # url  destination-dir
  room; mkdir -p "$2"; wget -q -c -O "$2.zip" "$1"; unzip -q -o "$2.zip" -d "$2"; rm -f "$2.zip"; }

mkdir -p "$ROOT"
if [ "$WHAT" = train ] || [ "$WHAT" = all ]; then
  for s in $TRAIN24 $VAL; do
    d="$ROOT/train/$s"; [ -f "$d/.done" ] && { echo "skip $s"; continue; }; mkdir -p "$d"
    wget -q -c -O "$d/${s}_image_timestamps.txt" "$BASE/train/$s/${s}_image_timestamps.txt"
    zipped "$BASE/train/$s/${s}_events_left.zip" "$d/${s}_events_left"
    if [[ " $VAL " == *" $s "* ]]; then
      wget -q -c -O "$d/${s}_optical_flow_forward_timestamps.txt" "$BASE/train/$s/${s}_optical_flow_forward_timestamps.txt"
      zipped "$BASE/train/$s/${s}_optical_flow_forward_event.zip" "$d/${s}_optical_flow_forward_event"
    fi
    touch "$d/.done"; echo "done $s"
  done
fi
if [ "$WHAT" = test ] || [ "$WHAT" = all ]; then
  for s in $(seqs TEST_SEQS); do
    d="$ROOT/test/$s"; [ -f "$d/.done" ] && { echo "skip $s"; continue; }; mkdir -p "$d"
    zipped "$BASE/test/$s/${s}_events_left.zip" "$d/${s}_events_left"
    touch "$d/.done"; echo "done $s"
  done
fi
echo ALL_DONE
