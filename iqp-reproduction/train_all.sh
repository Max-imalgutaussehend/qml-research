#!/bin/sh
# Retrain all four models on both 16-bit datasets. Usage: ./train_all.sh [seed]
cd "$(dirname "$0")" || exit 1
seed=${1:-0}
mkdir -p outputs/logs
for job in RestrictedBoltzmannMachine:2D_ising RestrictedBoltzmannMachine:8_blobs \
           DeepEBM:2D_ising DeepEBM:8_blobs IqpSimulator:2D_ising \
           IqpSimulatorBitflip:8_blobs IqpSimulator:8_blobs IqpSimulatorBitflip:2D_ising; do
    model=${job%:*}; dataset=${job#*:}
    echo "$(date '+%F %T') $model $dataset"
    uv run iqp-reproduction train --model "$model" --dataset "$dataset" --seed "$seed" \
        > "outputs/logs/${model}_${dataset}_seed${seed}.log" 2>&1 || echo "FAILED $model $dataset"
done
