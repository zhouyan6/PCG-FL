#!/usr/bin/env bash
set -euo pipefail

variant=${1:-}
case "$variant" in
    noise99) flags=(--diff_no_proto_condition) ;;
    noise50) flags=(--diff_sample_noise_start) ;;
    bidirectional) flags=(--diffusion_direction both) ;;
    prior-direct) flags=(--diff_prior_direct --diff_weight 0.0) ;;
    light-generator) flags=(--diff_light_mlp) ;;
    pcg-fl|hard-prototype) flags=() ;;
    *)
        echo 'Usage: bash scripts/run_vqav2_table4.sh <noise99|noise50|bidirectional|prior-direct|hard-prototype|light-generator|pcg-fl>'
        if [[ "$variant" == --help ]]; then exit 0; fi
        exit 2
        ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
output="output/vqav2/table4/$variant/seed1"

if [[ "$variant" == hard-prototype ]]; then
    exec "${PYTHON:-python}" -m experiment.vqav2.train_beit3_baselines \
        --method pmcmfl_diffusion --seed 1 --num_classes 310 \
        --data_root "${DATA_ROOT:?Set DATA_ROOT to the dataset path}" --dataset_subdir tiny \
        --pretrained "${BEIT3_WEIGHTS:?Set BEIT3_WEIGHTS to the pretrained checkpoint}" \
        --spm_model "${BEIT3_SPM:?Set BEIT3_SPM to the tokenizer model}" \
        --output_dir "$output" --modal_missing --modal_missing_rate 0.5 \
        --gamma 0.01 --layer_decay 1.0 --n_clients 30 --selected_client_nums 5 \
        --local_epochs 3 --regularization_start_round 2 --communication_rounds 30 \
        --batch_size 8 --accum_steps 6 --clip_grad 1.0 --loss_log_interval 0 --num_workers 4 \
        --use_diffusion false --diff_weight 0.0 --disable_dynamic_attribution
fi

exec bash scripts/train.sh vqav2 pmcmfl_diffusion 0.5 1 \
    --output_dir "$output" "${flags[@]}"
