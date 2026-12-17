#!/usr/bin/env bash
set -euo pipefail

methods=(fedavg_ignore fediot_mask pmmfl_fa pmcmfl pmcmfl_diffusion)
rates=(0.1 0.2 0.3 0.4 0.5)
seed=1

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
for method in "${methods[@]}"; do
    for rate in "${rates[@]}"; do
        bash scripts/train.sh n24news "$method" "$rate" "$seed"
    done
done
