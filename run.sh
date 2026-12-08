#!/usr/bin/env bash

SEEDS=(1 2 3 4 5)
SIZE="${SIZE:-big}"
# SIZE=small
ENSEMBLE_SIZE=10
DEVICE="${DEVICE:-cuda:0}"
PYTHON="${PYTHON:-python}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

for seed in "${SEEDS[@]}"; do
    options=(--size "$SIZE" --seed "$seed" --device "$DEVICE")
    # options+=(--members "$ENSEMBLE_SIZE")

    # Preprocessing
    # Run the notebooks first to generate the datasets

    # Forecasting
    # "$PYTHON" -m src.train --task forecast --dataset mimic3 "${options[@]}"
    "$PYTHON" -m src.train --task forecast --dataset physionet "${options[@]}"
    "$PYTHON" -m src.train --task forecast --dataset ushcn     "${options[@]}"
    "$PYTHON" -m src.train --task forecast --dataset activity  "${options[@]}"

    # Classification
    # "$PYTHON" -m src.train --task mortality --dataset mimic3 "${options[@]}"
    "$PYTHON" -m src.train --task mortality --dataset physionet "${options[@]}"
    "$PYTHON" -m src.train --task los_gt3   --dataset physionet "${options[@]}"
done
