#!/usr/bin/env bash
set -euo pipefail

# 1) cd into your folder
cd /nethome/zchen959/great-explosion-murder-god-dynamight/temp/logs/exp_dynamight/

# 2) loop over any dirs matching *_s32_M_s[0-9]
for dir in *_s*_M; do
  # skip if not a directory
  [ -d "$dir" ] || continue

  # construct new name by appending "0"
  new="${dir}_s11"

  # rename
  mv -- "$dir" "$new"
  echo "Renamed: $dir → $new"
done
