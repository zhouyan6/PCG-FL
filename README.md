# PCG-FL

Code for *Prototype-Guided Conditional Generation for Missing-Modality Federated VQA*. PCG-FL uses class prototypes to construct a semantic prior for conditional diffusion in federated learning.

## Setup

Use Python 3.10 or 3.11 and an NVIDIA GPU. Install a compatible pair of [PyTorch and torchvision](https://pytorch.org/get-started/locally/), then install the remaining dependencies from the repository root.

~~~bash
python -m pip install -r requirements.txt
~~~

Download the pretrained `beit3_base_patch16_224.pth` checkpoint and `beit3.spm` tokenizer from the [official BEiT-3 release](https://github.com/microsoft/unilm/tree/master/beit3).

~~~bash
export BEIT3_WEIGHTS=/path/to/beit3_base_patch16_224.pth
export BEIT3_SPM=/path/to/beit3.spm
export CUDA_VISIBLE_DEVICES=0
~~~

## VQAv2

Place the [VQAv2](https://visualqa.org/download.html) training and validation annotations and questions in the dataset root, alongside the COCO `train2014/` and `val2014/` image directories.

~~~bash
export DATA_ROOT=/path/to/vqav2
for rate in 0.1 0.2 0.3 0.4 0.5; do
    split="tiny-p${rate/./}"
    if [[ "$rate" == 0.5 ]]; then split=tiny; fi
    PYTHONHASHSEED=42 python -m dataloader.vqav2_build \
        --data_root "$DATA_ROOT" --output_dir "$DATA_ROOT/$split" \
        --num_classes 310 --alpha 0.1 --n_clients 30 \
        --modal_missing_rate "$rate" --seed 42
done

for seed in 1 2 3 4; do
    for rate in 0.1 0.2 0.3 0.4 0.5; do
        bash scripts/train.sh vqav2 pmcmfl_diffusion "$rate" "$seed"
    done
done
~~~

The launcher uses `tiny-p03` at 0.3 and `tiny` at 0.5. Each run writes the effective settings to `config.json`. In `result.json`, `final_score` and `final_round` record the peak complete-pair score and its round over rounds 20–29 of a 30-round run. Use `round_scores` to check the selection.

### Completion ablations

Use VQAv2 at rate 0.5 with seed 1. Add the relevant flags and set a separate output directory for each variant.

| Variant | Training flags |
| --- | --- |
| Generator without the prototype prior | `--diff_no_proto_condition` |
| Retrieved prior without a generator | `--diff_prior_direct --diff_weight 0.0` |
| Label-indexed hard prototype control | `--use_diffusion false --diff_weight 0.0 --disable_dynamic_attribution` |
| Lightweight regression head | `--diff_light_mlp` |

~~~bash
bash scripts/train.sh vqav2 pmcmfl_diffusion 0.5 1 \
    --diff_no_proto_condition --output_dir output/ablation/no-prior
~~~

### Evaluation with text fully missing

Use a trained checkpoint, its training configuration and the corresponding dataset split.

~~~bash
run=output/vqav2/pmcmfl_diffusion/rate0.5/seed1
python -m experiment.vqav2.evaluate_inference_missing \
    --method pmcmfl_diffusion \
    --checkpoint /path/to/checkpoint.pt --config "$run/config.json" \
    --data_root "$DATA_ROOT" --dataset_subdir tiny --spm_model "$BEIT3_SPM" \
    --seed 1 --output "$run/inference_missing.json"
~~~

The primary image-only score is `text_missing_v`. The JSON also reports `vl_score` for complete pairs and `image_missing_l` for text-only inference.

## UPMC-Food101

Unpack the UPMC-Food101 images and title CSV files. The builder uses stratified sampling and shares a client partition across missing rates.

~~~bash
export DATA_ROOT=/path/to/food101-partitions
python -m dataloader.food101_build \
    --data_root /path/to/unpacked-upmc-food101 --output_dir "$DATA_ROOT" \
    --train_size 11000 --test_size 909 --alpha 0.1 --n_clients 30 \
    --modal_missing_rates 0.1 0.3 0.5 --seed 42

for seed in 1 2 3 4; do
    for rate in 0.1 0.3 0.5; do
        bash scripts/train.sh food101 pmcmfl "$rate" "$seed"
        bash scripts/train.sh food101 pmcmfl_diffusion "$rate" "$seed"
    done
done
~~~

The class quotas target approximately 10.9K training examples and 909 test examples. The builder prints the actual sample counts for the images found. Use `fedavg_ignore` and `fedmultimodal` with seed 1 for the ignore and zero-mask controls. The included `fedpac_mask` uses a random mask. The historical Food101 FedPAC prototype-mask recipe is unavailable in this release.

## Acknowledgments

The implementation builds on [PmcmFL](https://github.com/Noirebao/Multimodal_Federated) and uses [BEiT-3](https://github.com/microsoft/unilm/tree/master/beit3) via [TorchScale](https://github.com/microsoft/torchscale).
