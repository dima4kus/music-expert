#!/bin/bash
# Keep measured artifacts untouched. Pass "train" to fit a new seed-42 checkpoint.
set -eu
dest=$(mktemp -d)
echo "Run directory $dest"
cp -R src data scripts tests report "$dest/"
mkdir -p "$dest/results/v2" "$dest/models"
cp models/{main,typed}.pt "$dest/models/"
for base in bert qwen; do
 if [ -d "models/$base" ]; then ln -s "$PWD/models/$base" "$dest/models/$base"; fi
done
cd "$dest"
bash scripts/download.sh
export PYTHONPATH=src HF_HUB_OFFLINE=1
python scripts/build_v2.py
python scripts/audit_v2.py
if [ "${1:-}" = train ]; then python src/train_typed.py typed typed 42; fi
for name in candidate grammar typed; do
 python src/bench_v2.py "$name" validation diagnostic test transfer
done
for name in candidate grammar typed rules main svm hybrid; do
 python src/bench_v2.py "$name" school challenge
done
python src/bench_v2.py qwen school
python src/score_v2.py
python scripts/robustness.py
python scripts/stages.py
python scripts/tables_v2.py
python -m unittest discover -s tests
echo "See $dest/results/v2/scores.csv"
