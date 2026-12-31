#!/bin/bash
# Run in a fresh checkout. Preserve the recorded reference predictions.
set -eu
dest=$(mktemp -d)
echo "Run directory $dest"
cp -R src data scripts report tests "$dest/"
mkdir -p "$dest/results" "$dest/models"
for base in bert qwen; do
 if [ -d "models/$base" ]; then ln -s "$PWD/models/$base" "$dest/models/$base"; fi
done
cd "$dest"
bash scripts/download.sh
export HF_HUB_OFFLINE=1
python src/corpus.py
python -m unittest discover -s tests -p "test_[dlmp]*.py"
python tests/check_gold.py
python src/joint.py main fit 42
python src/joint.py half half 42
python src/joint.py real real 42
python src/joint.py seed7 fit 7
python src/joint.py seed99 fit 99
python src/bench.py qwen validation
for name in rules main hybrid svm half real seed7 seed99; do
 python src/bench.py "$name" validation diagnostic
done
python src/bench.py qwen test
for name in rules main hybrid svm half real seed7 seed99; do
 python src/bench.py "$name" test transfer
done
python src/score.py
python scripts/tables.py
echo "See $dest/results/scores.csv"
