#!/usr/bin/env bash
# The two-dimensional model: SLCF, the oracle stopping time and the exact solution. CPU only.
cd "$(dirname "$0")/.."
mkdir -p runs/toy
python tasks/toy/exp.py --eps 0.1 --exact --out runs/toy/exp.json
python tasks/toy/figs_exp.py --res runs/toy/exp.json --eps 0.1 --out runs/toy/figs
echo "[toy] -> runs/toy"
