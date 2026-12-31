#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs/training
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MPLBACKEND=Agg

if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    echo '请通过 CUDA_VISIBLE_DEVICES 指定一张当前获准使用的 GPU，再运行脚本。'
    exit 2
fi

python scripts/check_environment.py --require-single-cuda --output logs/training/single-gpu.json
python -u -m src.deep_learning.train_cnn --variant both --device cuda --amp 2>&1 | tee logs/training/cnn.log
python -u -m src.deep_learning.train_beats --variant both --device cuda --amp 2>&1 | tee logs/training/beats.log
python -u -m src.deep_learning.train_beats --variant full --device cuda --amp --full-batch-size 16 \
    2>&1 | tee logs/training/beats_full.log
