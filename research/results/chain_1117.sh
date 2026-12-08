#!/bin/sh
# 2026-11-17 (user: "đồng ý cả 2"): I62b permuted MNIST + SI, then I59 wider network on permuted MNIST
cd "$(dirname "$0")/.."
LOG=results/chain_1117.log
echo "start $(date +%H:%M)" > $LOG
.venv/bin/python -m experiments.ei54 --phase-lr --mnist-si --seeds 10 --workers 10 --out results/ei62b/run1 > results/ei62b/run1.log 2>&1
echo "I62b exit $? $(date +%H:%M)" >> $LOG
.venv/bin/python -m experiments.ei54 --phase-lr --mnist --hidden 120 --seeds 10 --workers 10 --out results/ei59/run1 > results/ei59/run1.log 2>&1
echo "I59 exit $? $(date +%H:%M)" >> $LOG
