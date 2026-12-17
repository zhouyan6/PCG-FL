#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} == --help || $# -lt 4 ]]; then
    echo "Usage: bash scripts/train.sh <vqav2|food101|n24news> <method> <rate> <seed> [training flags...]"
    echo "Set DATA_ROOT, BEIT3_WEIGHTS and BEIT3_SPM to absolute paths."
    if [[ ${1:-} == --help ]]; then exit 0; fi
    exit 2
fi

dataset=$1
method=$2
rate=$3
seed=$4
shift 4

case "$rate" in
    0.1|0.2|0.3|0.4|0.5) split="tiny-p${rate/./}" ;;
    *) echo "Expected a missing rate from 0.1 to 0.5." >&2; exit 2 ;;
esac

classes=310
dataset_args=()
case "$dataset" in
    vqav2) if [[ "$rate" == 0.5 ]]; then split=tiny; fi ;;
    food101) classes=101 ;;
    n24news)
        classes=24
        dataset_args=(--alpha 0.2 --no_checkpoint)
        ;;
    *) echo "Expected vqav2, food101, or n24news." >&2; exit 2 ;;
esac

batch=(--batch_size 8 --accum_steps 6)
method_args=()
if [[ "$method" == pmcmfl_diffusion ]]; then
    method_args=(
        --diff_weight 1.0 --generator_lr_mult 10.0
        --diffusion_noise_only --diffusion_direction i2t
        --diffusion_unimodal_features --diffusion_detach_features
        --diff_condition_concat --diff_noise_skip
        --diff_condition_contrast_weight 1.0 --diff_condition_contrast_margin 0.05
        --diff_condition_recon_weight 1.0 --diff_feature_norm layernorm
        --diff_train_t_max 50 --strict_prior_timestep --diff_prior_start_t 50
        --diff_sample_clip 0
        --lambda_anchor 0.0 --lambda_cycle 0.0 --lambda_gen_answer 0.0
        --lambda_intent 0.0 --lambda_intent_align 0.0 --lambda_disc_kd 0.0
        --lambda_text_match 0.0
    )
elif [[ "$dataset" == food101 ]]; then
    batch=(--batch_size 12 --accum_steps 4)
fi

exec "${PYTHON:-python}" -m experiment.vqav2.train_beit3_baselines \
    --method "$method" --seed "$seed" \
    --data_root "${DATA_ROOT:?Set DATA_ROOT to the dataset path}" --dataset_subdir "$split" \
    --pretrained "${BEIT3_WEIGHTS:?Set BEIT3_WEIGHTS to the pretrained checkpoint}" \
    --spm_model "${BEIT3_SPM:?Set BEIT3_SPM to the tokenizer model}" \
    --output_dir "output/$dataset/$method/rate$rate/seed$seed" \
    --num_classes "$classes" --modal_missing --modal_missing_rate "$rate" \
    --gamma 0.01 --layer_decay 1.0 --n_clients 30 --selected_client_nums 5 \
    --local_epochs 3 --regularization_start_round 2 --communication_rounds 30 \
    --clip_grad 1.0 --loss_log_interval 0 --num_workers 4 \
    "${batch[@]}" "${method_args[@]}" "${dataset_args[@]}" \
    "$@"
