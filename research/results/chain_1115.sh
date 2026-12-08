#!/bin/sh
# 2026-11-15 chain approved by the user: I54g -> I46c -> I47c (one question each; predictions in PROJECT-STATUS.md)
cd "$(dirname "$0")/.."
.venv/bin/python -m experiments.ei54 --phase-lr --fw-ratio --workers 10 --out results/ei54g/run1 > results/ei54g/run1.log 2>&1
echo "I54g exit $? $(date +%H:%M)" >> results/chain_1115.log
.venv/bin/python -m experiments.ei46c --run --workers 10 --out results/ei46c/run1 > results/ei46c/run1.log 2>&1
echo "I46c exit $? $(date +%H:%M)" >> results/chain_1115.log
.venv/bin/python -m experiments.ei47c --pilot --workers 10 --out results/ei47c/pilot > results/ei47c/pilot.log 2>&1
echo "I47c exit $? $(date +%H:%M)" >> results/chain_1115.log
