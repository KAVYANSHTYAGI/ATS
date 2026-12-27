#!/usr/bin/env bash
# Check the data before using GPU time. (No preprocessing step: it happens while loading.)
# Usage: bash run/02_check_data.sh
source "$(dirname "$0")/common.sh"
activate
need_dir "$DATA/train"
python scripts/data/check_dataset.py "$DATA/train" --config configs/dsec_ours_full.yaml
for s in zurich_city_01_a zurich_city_09_a zurich_city_09_b zurich_city_09_c zurich_city_09_d zurich_city_09_e zurich_city_10_a zurich_city_10_b; do
  need_dir "$DATA/train/$s"; done
echo "night recordings: present"
if [ -d "$DATA/test" ]; then echo "test recordings: $(find "$DATA/test" -maxdepth 2 -name .done | wc -l) of 7"
else echo "test recordings: none (only needed for step 09)"; fi
