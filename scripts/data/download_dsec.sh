#!/usr/bin/env bash
# Resumable DSEC download of exactly what is used.   scripts/data/download_dsec.sh ROOT {train|night|test|all}
# train: left events + image timestamps for the 24 training and 2 validation sequences (flow only for validation)
# night: the night / flicker sequences used for the second evaluation split and for adaptation (flow where DSEC has it)
# test:  left events of the 7 benchmark sequences; their window CSVs are in scripts/data/test_timestamps
# Stops (exit 2) when free space would drop below MIN_FREE_GB (default 20).
set -euo pipefail
[ $# -eq 2 ] || { sed -n 2,6p "$0"; exit 1; }
ROOT=$(realpath -m "$1"); WHAT=$2; MIN=${MIN_FREE_GB:-20}
BASE=https://download.ifi.uzh.ch/rpg/DSEC
HERE=$(cd "$(dirname "$0")" && pwd)
seqs() { (cd "$HERE/../.." && python -c "from atl.data.dsec import $1; print(' '.join($1))"); }
VAL="zurich_city_05_b zurich_city_11_c"
TRAIN24=$(cat "$HERE/official_train_seqs.txt")
NIGHT_EVAL="zurich_city_01_a zurich_city_09_a zurich_city_10_a zurich_city_10_b"       # with flow ground truth
NIGHT_ADAPT="zurich_city_09_b zurich_city_09_c zurich_city_09_d zurich_city_09_e"      # events only, no labels used

room() { local free; free=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
         [ "$free" -ge "$MIN" ] || { echo "low disk: ${free} GB free (< ${MIN})"; exit 2; }; }
zipped() {  # url  destination-dir
  room; mkdir -p "$2"; wget -q -c -O "$2.zip" "$1"; unzip -q -o "$2.zip" -d "$2"; rm -f "$2.zip"; }

# one train-split sequence: events + image timestamps, and flow ground truth if the second argument is "flow"
train_seq() {
  local s=$1 d="$ROOT/train/$1"; [ -f "$d/.done" ] && { echo "skip $s"; return 0; }; mkdir -p "$d"
  wget -q -c -O "$d/${s}_image_timestamps.txt" "$BASE/train/$s/${s}_image_timestamps.txt"
  zipped "$BASE/train/$s/${s}_events_left.zip" "$d/${s}_events_left"
  if [ "${2:-}" = flow ]; then
    wget -q -c -O "$d/${s}_optical_flow_forward_timestamps.txt" "$BASE/train/$s/${s}_optical_flow_forward_timestamps.txt"
    zipped "$BASE/train/$s/${s}_optical_flow_forward_event.zip" "$d/${s}_optical_flow_forward_event"
  fi
  touch "$d/.done"; echo "done $s"
}

case $WHAT in train|night|test|all) ;; *) echo "what: train, night, test or all"; exit 1 ;; esac
mkdir -p "$ROOT"
if [ "$WHAT" = train ] || [ "$WHAT" = all ]; then
  for s in $TRAIN24; do train_seq "$s"; done
  for s in $VAL; do train_seq "$s" flow; done
fi
if [ "$WHAT" = night ] || [ "$WHAT" = all ]; then
  for s in $NIGHT_EVAL; do train_seq "$s" flow; done
  for s in $NIGHT_ADAPT; do train_seq "$s"; done
fi
if [ "$WHAT" = test ] || [ "$WHAT" = all ]; then
  for s in $(seqs TEST_SEQS); do
    d="$ROOT/test/$s"; [ -f "$d/.done" ] && { echo "skip $s"; continue; }; mkdir -p "$d"
    zipped "$BASE/test/$s/${s}_events_left.zip" "$d/${s}_events_left"
    touch "$d/.done"; echo "done $s"
  done
fi
echo ALL_DONE
