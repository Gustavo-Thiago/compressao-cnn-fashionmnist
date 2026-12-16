#!/usr/bin/env bash
# Reproduz todo o projeto do zero (CPU). Tempo aproximado em CPU de 2 núcleos: ~75 min.
set -euo pipefail
cd "$(dirname "$0")"
python src/train_baseline.py --epocas 15   # 1. baseline FP32          (~20 min)
python src/compress.py                       # 2. poda + quantização     (~50 min)
python src/benchmark.py                      # 3. benchmark isolado      (~5 min)
python src/make_figures.py                   # 4. figuras e tabelas
python src/demo.py                           # 5. demonstração
