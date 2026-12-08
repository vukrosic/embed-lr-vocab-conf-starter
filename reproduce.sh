#!/bin/sh
# Main protocol: grid.jsonl (8 runs of 2-7 s each on a laptop CPU). At width 48, 200 steps, the embedding rate
# 0.16 beats the Muon rate 0.01 by 0.114 loss at vocabulary 8192 and loses 0.037 at vocabulary 512; the head-rate
# control rows show the output head does not want the same rise.
set -e
cd "$(dirname "$0")"
for v in 512 8192; do
  [ -d data/fineweb_v$v ] || python3 -I testbed/prepare_data.py --vocab $v
done
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
