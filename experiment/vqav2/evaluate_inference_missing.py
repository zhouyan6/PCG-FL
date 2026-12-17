#!/usr/bin/env python3
"""Table 3 — Inference with 100% missing modality.

Loads a trained checkpoint, then evaluates VQAScore under four settings:
  - vl: both modalities available (sanity check, matches training eval)
  - v : strict image only, text/question missing
  - v_question: image plus real question as diffusion condition
  - l : text only, image missing  (Table 3 "Image 100% Missing")

For pmcmfl_diffusion, the v/l modes invoke DDIM sampling at inference
(plus dynamic prior). For pmcmfl_dynamic, only the dynamic prior is used.
Evaluation never passes gold labels to the model. The strict ``v`` setting
removes both text and question; ``v_question`` keeps the real question only
as an explicit diffusion condition, providing the requested information
upper bound for question-conditioned completion.

Table II protocol (paper "inference with random missing modality"):
pass ``--random_missing_eval`` to additionally evaluate a per-sample random
missing pass that mirrors the training-time simulation (independent
Bernoulli with the same per-modality rate q): each sample keeps both
modalities, loses text (strict ``v``, no question), or loses image (``l``);
both-missing samples are discarded, as in training data building. Reports
the mixed VQAScore plus per-state sub-scores. The per-sample assignment is
deterministic given the eval seed (val loader is not shuffled).

Usage:
  python -m experiment.vqav2.evaluate_inference_missing \
      --checkpoint output/rate05/pmcmfl_diffusion/seed1/checkpoints/.../best_model.pt \
      --method pmcmfl_diffusion \
      --data_root /path/to/data/vqav2 \
      --dataset_subdir tiny \
      --output evaluation_table3.json
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from model.beit3_wrapper import BEiT3PmcmflWrapper
from dataloader.vqav2_dataset import (
    VQAv2Dataset, build_transform, get_beit3_tokenizer, vqa_collate_fn,
)

# Reuse the canonical method config table from training entrypoint.
from experiment.vqav2.train_beit3_baselines import METHOD_CONFIG


MODEL_CONFIG_KEYS = (
    'method',
    'img_size',
    'patch_size',
    'vocab_size',
    'num_classes',
    'max_token_length',
    'correlation_tau',
    'diff_timesteps',
    'ddim_steps',
    'diff_condition_concat',
    'diff_noise_skip',
    'diff_condition_contrast_weight',
    'diff_condition_contrast_margin',
    'diff_condition_recon_weight',
    'diff_feature_norm',
    'diff_train_t_max',
    'strict_prior_timestep',
    'diff_prior_start_t',
    'diff_sample_clip',
    'diff_prior_direct',
    'diff_no_proto_condition',
    'diff_light_mlp',
    'diff_sample_noise_start',
    'diffusion_direction',
    'disable_dynamic_attribution',
    'disable_adaptive_gating',
    'lambda_anchor',
    'use_diffusion',
    'use_flow_matching',
    'fm_steps',
    'use_bridge_flow',
    'bridge_noise_scale',
    'img_to_text_hidden_dim',
    'text_to_img_hidden_dim',
    'use_multi_proto_prior',
    'multi_proto_k',
    'multi_proto_inference_only',
    'multi_proto_direction',
    'use_proto_reliability',
    'proto_prior_tau',
    'proto_reliability_beta',
    'use_ddim_proto_correction',
    'ddim_proto_eta',
    'ddim_proto_eta_mode',
    'proto_guidance_warmup_rounds',
    'proto_guidance_start_round',
    'use_label_semantic_anchor',
    'proto_label_weight',
    'label_anchor_max_length',
    'use_question_intent_latent',
    'intent_tau',
    'lambda_gen_answer',
    'lambda_intent',
    'use_intent_film',
    'intent_ablation',
    'intent_dropout_prob',
    'use_proto_intent_teacher',
    'lambda_intent_align',
    'intent_teacher_tau',
    'use_missing_guided_generation',
    'missing_guided_steps',
    'lambda_disc_kd',
    'lambda_text_match',
    'disc_start_round',
    'kd_temperature',
    'a1_staged',
    'a1_question_condition',
    'use_matched_prior',
    'lambda_match',
    'a1_text_mask_prob',
    'a1_mask_token_id',
)


def parse_args():
    ap = argparse.ArgumentParser(description='Table 3 inference evaluation')
    ap.add_argument('--checkpoint', required=True,
                    help='Path to best_model.pt or global_model-30.pth')
    ap.add_argument('--method', required=True,
                    choices=list(METHOD_CONFIG.keys()),
                    help='Must match the method used to produce the checkpoint')
    ap.add_argument('--config', default=None,
                    help='Training config.json. If omitted, infer from checkpoint path.')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--dataset_subdir', default='tiny')
    ap.add_argument('--output', default='evaluation_table3.json')
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--img_size', type=int, default=480)
    ap.add_argument('--patch_size', type=int, default=16)
    ap.add_argument('--vocab_size', type=int, default=64010)
    ap.add_argument('--num_classes', type=int, default=310)
    ap.add_argument('--max_token_length', type=int, default=64)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=1,
                    help='Training seed; evaluation uses seed + 100003.')
    ap.add_argument('--spm_model', default=None,
                    help='BEiT3 sentencepiece 模型路径(默认自动查找)')
    # Table II random-missing protocol
    ap.add_argument('--random_missing_eval', action='store_true',
                    help='Run the Table II per-sample random-missing pass')
    ap.add_argument('--random_missing_rate', type=float, default=None,
                    help='Per-modality missing probability q, applied '
                         'independently to image and text (default: training '
                         'config modal_missing_rate, else 0.3)')
    # Method kwargs (must match training; defaults are safe)
    ap.add_argument('--correlation_tau', type=float, default=0.1)
    ap.add_argument('--diff_timesteps', type=int, default=100)
    ap.add_argument('--ddim_steps', type=int, default=20)
    ap.add_argument('--diff_condition_concat', action='store_true')
    ap.add_argument('--diff_noise_skip', action='store_true')
    ap.add_argument('--diff_prior_direct', action='store_true')
    ap.add_argument('--diff_no_proto_condition', action='store_true')
    ap.add_argument('--diff_light_mlp', action='store_true')
    ap.add_argument('--diff_sample_noise_start', action='store_true')
    ap.add_argument('--diff_condition_contrast_weight', type=float, default=0.0)
    ap.add_argument('--diff_condition_contrast_margin', type=float, default=0.02)
    ap.add_argument('--diff_condition_recon_weight', type=float, default=0.0)
    ap.add_argument('--diff_feature_norm', type=str, default='none',
                    choices=['none', 'layernorm', 'l2'])
    ap.add_argument('--diff_train_t_max', type=int, default=-1)
    ap.add_argument('--strict_prior_timestep', action='store_true')
    ap.add_argument('--diff_prior_start_t', type=int, default=-1)
    ap.add_argument('--diff_sample_clip', type=float, default=1.0)
    ap.add_argument('--diffusion_direction', type=str, default='both',
                    choices=['both', 'i2t', 't2i'])
    # Ablation switches (pass the same flags used during training)
    ap.add_argument('--disable_dynamic_attribution', action='store_true')
    ap.add_argument('--disable_adaptive_gating', action='store_true')
    ap.add_argument('--lambda_anchor', type=float, default=1.0)
    ap.add_argument('--use_diffusion', type=lambda x: str(x).lower() != 'false',
                    default=True)
    ap.add_argument('--use_flow_matching', action='store_true')
    ap.add_argument('--fm_steps', type=int, default=4)
    ap.add_argument('--use_bridge_flow', action='store_true')
    ap.add_argument('--bridge_noise_scale', type=float, default=0.0)
    ap.add_argument('--img_to_text_hidden_dim', type=int, default=1024)
    ap.add_argument('--text_to_img_hidden_dim', type=int, default=1024)
    ap.add_argument('--use_multi_proto_prior', action='store_true')
    ap.add_argument('--multi_proto_k', type=int, default=3)
    ap.add_argument('--multi_proto_inference_only', action='store_true')
    ap.add_argument('--multi_proto_direction', type=str, default='both',
                    choices=['both', 'i2t', 't2i'])
    ap.add_argument('--use_proto_reliability', action='store_true')
    ap.add_argument('--proto_prior_tau', type=float, default=0.1)
    ap.add_argument('--proto_reliability_beta', type=float, default=0.5)
    ap.add_argument('--use_ddim_proto_correction', action='store_true')
    ap.add_argument('--ddim_proto_eta', type=float, default=0.25)
    ap.add_argument('--ddim_proto_eta_mode', type=str, default='entropy',
                    choices=['fixed', 'entropy'])
    ap.add_argument('--proto_guidance_warmup_rounds', type=int, default=0)
    ap.add_argument('--proto_guidance_start_round', type=int, default=0)
    ap.add_argument('--use_label_semantic_anchor', action='store_true')
    ap.add_argument('--proto_label_weight', type=float, default=0.0)
    ap.add_argument('--label_anchor_max_length', type=int, default=8)
    ap.add_argument('--use_question_intent_latent', action='store_true')
    ap.add_argument('--intent_tau', type=float, default=0.2)
    ap.add_argument('--lambda_gen_answer', type=float, default=0.0)
    ap.add_argument('--lambda_intent', type=float, default=0.0)
    ap.add_argument('--use_intent_film', action='store_true')
    ap.add_argument('--intent_ablation', type=str, default='none',
                    choices=['none', 'zero', 'random', 'shuffle'])
    ap.add_argument('--intent_dropout_prob', type=float, default=0.0)
    ap.add_argument('--use_proto_intent_teacher', action='store_true')
    ap.add_argument('--lambda_intent_align', type=float, default=0.0)
    ap.add_argument('--intent_teacher_tau', type=float, default=0.2)
    ap.add_argument('--use_missing_guided_generation', action='store_true')
    ap.add_argument('--missing_guided_steps', type=int, default=5)
    ap.add_argument('--lambda_disc_kd', type=float, default=0.0)
    ap.add_argument('--lambda_text_match', type=float, default=0.0)
    ap.add_argument('--disc_start_round', type=int, default=5)
    ap.add_argument('--kd_temperature', type=float, default=4.0)
    ap.add_argument('--a1_staged', action='store_true')
    ap.add_argument('--a1_question_condition', action='store_true')
    ap.add_argument('--use_matched_prior', action='store_true')
    ap.add_argument('--lambda_match', type=float, default=0.1)
    ap.add_argument('--a1_text_mask_prob', type=float, default=0.5)
    ap.add_argument('--a1_mask_token_id', type=int, default=64001)
    return ap.parse_args()


def infer_config_path(checkpoint):
    """Find the training config saved next to an output_dir.

    A best checkpoint is saved as:
      <output_dir>/checkpoints/<model_setting>/best_model.pt
    while train_beit3_baselines.py saves:
      <output_dir>/config.json
    """
    ckpt_path = Path(checkpoint).expanduser()
    try:
        ckpt_path = ckpt_path.resolve()
    except OSError:
        ckpt_path = ckpt_path.absolute()

    for parent in [ckpt_path.parent, *ckpt_path.parents]:
        candidate = parent / 'config.json'
        if candidate.exists():
            return candidate
    return None


def load_training_config(args):
    """Load training config and copy model-shape flags into eval args."""
    config_path = Path(args.config).expanduser() if args.config else infer_config_path(args.checkpoint)
    if config_path is None:
        print('  [WARN] training config.json not found; using CLI/default eval args.')
        return None, None
    if not config_path.exists():
        raise FileNotFoundError(f'Config not found: {config_path}')

    with open(config_path, 'r') as f:
        config = json.load(f)

    for key in MODEL_CONFIG_KEYS:
        if key in config:
            setattr(args, key, config[key])

    print(f'Loaded training config: {config_path}')
    print(
        '  eval model flags: '
        f'use_flow_matching={args.use_flow_matching}, '
        f'fm_steps={args.fm_steps}, '
        f'use_bridge_flow={args.use_bridge_flow}, '
        f'diff_condition_concat={args.diff_condition_concat}, '
        f'diff_noise_skip={args.diff_noise_skip}, '
        f'diff_condition_contrast_weight='
        f'{args.diff_condition_contrast_weight}, '
        f'diff_condition_contrast_margin='
        f'{args.diff_condition_contrast_margin}, '
        f'diff_condition_recon_weight='
        f'{args.diff_condition_recon_weight}, '
        f'diff_feature_norm={args.diff_feature_norm}, '
        f'strict_prior_timestep={args.strict_prior_timestep}, '
        f'diff_prior_start_t={args.diff_prior_start_t}, '
        f'diff_sample_clip={args.diff_sample_clip}, '
        f'diffusion_direction={args.diffusion_direction}, '
        f'img_to_text_hidden_dim={args.img_to_text_hidden_dim}, '
        f'text_to_img_hidden_dim={args.text_to_img_hidden_dim}, '
        f'lambda_anchor={args.lambda_anchor}, '
        f'use_diffusion={args.use_diffusion}, '
        f'use_multi_proto_prior={args.use_multi_proto_prior}, '
        f'multi_proto_inference_only={args.multi_proto_inference_only}, '
        f'multi_proto_direction={args.multi_proto_direction}, '
        f'use_proto_reliability={args.use_proto_reliability}, '
        f'use_ddim_proto_correction={args.use_ddim_proto_correction}, '
        f'use_label_semantic_anchor={args.use_label_semantic_anchor}, '
        f'proto_label_weight={args.proto_label_weight}, '
        f'use_question_intent_latent={args.use_question_intent_latent}, '
        f'use_intent_film={args.use_intent_film}, '
        f'intent_ablation={args.intent_ablation}, '
        f'intent_dropout_prob={args.intent_dropout_prob}, '
        f'lambda_gen_answer={args.lambda_gen_answer}, '
        f'lambda_intent={args.lambda_intent}, '
        f'use_proto_intent_teacher={args.use_proto_intent_teacher}, '
        f'lambda_intent_align={args.lambda_intent_align}, '
        f'use_missing_guided_generation={args.use_missing_guided_generation}, '
        f'missing_guided_steps={args.missing_guided_steps}, '
        f'lambda_disc_kd={args.lambda_disc_kd}, '
        f'lambda_text_match={args.lambda_text_match}, '
        f'disc_start_round={args.disc_start_round}, '
        f'kd_temperature={args.kd_temperature}'
    )
    return config, str(config_path)


def build_model(args, method_config):
    """Reconstruct the model with the same config used during training."""
    from model.beit3.config import get_beit3_base_config
    model_args = get_beit3_base_config(
        img_size=args.img_size,
        patch_size=args.patch_size,
        drop_path_rate=0.0,           # eval: no drop path
        vocab_size=args.vocab_size,
    )
    model_args.num_classes = args.num_classes
    model = BEiT3PmcmflWrapper(
        model_args,
        num_classes=args.num_classes,
        mode='vl',
        missing_strategy=method_config['missing'],
        use_contrastive=method_config['contrastive'],
        use_recovery=method_config['recovery'],
        diff_timesteps=args.diff_timesteps,
        ddim_steps=args.ddim_steps,
        correlation_tau=args.correlation_tau,
        disable_dynamic_attribution=args.disable_dynamic_attribution,
        disable_adaptive_gating=args.disable_adaptive_gating,
        use_diffusion=args.use_diffusion,
        use_flow_matching=args.use_flow_matching,
        fm_steps=args.fm_steps,
        use_bridge_flow=args.use_bridge_flow,
        bridge_noise_scale=args.bridge_noise_scale,
        lambda_anchor=args.lambda_anchor,
        use_multi_proto_prior=args.use_multi_proto_prior,
        multi_proto_k=args.multi_proto_k,
        multi_proto_inference_only=args.multi_proto_inference_only,
        multi_proto_direction=args.multi_proto_direction,
        use_proto_reliability=args.use_proto_reliability,
        proto_prior_tau=args.proto_prior_tau,
        proto_reliability_beta=args.proto_reliability_beta,
        use_ddim_proto_correction=args.use_ddim_proto_correction,
        ddim_proto_eta=args.ddim_proto_eta,
        ddim_proto_eta_mode=args.ddim_proto_eta_mode,
        proto_guidance_warmup_rounds=args.proto_guidance_warmup_rounds,
        proto_guidance_start_round=args.proto_guidance_start_round,
        current_round=(
            args.proto_guidance_start_round
            + max(args.proto_guidance_warmup_rounds, 1) - 1
        ),
        use_question_intent_latent=args.use_question_intent_latent,
        intent_tau=args.intent_tau,
        lambda_gen_answer=args.lambda_gen_answer,
        lambda_intent=args.lambda_intent,
        use_intent_film=args.use_intent_film,
        intent_ablation=args.intent_ablation,
        intent_dropout_prob=args.intent_dropout_prob,
        use_proto_intent_teacher=args.use_proto_intent_teacher,
        intent_teacher_tau=args.intent_teacher_tau,
        use_missing_guided_generation=args.use_missing_guided_generation,
        missing_guided_steps=args.missing_guided_steps,
        lambda_disc_kd=args.lambda_disc_kd,
        lambda_text_match=args.lambda_text_match,
        kd_temperature=args.kd_temperature,
        disc_start_round=args.disc_start_round,
        img_to_text_hidden_dim=args.img_to_text_hidden_dim,
        text_to_img_hidden_dim=args.text_to_img_hidden_dim,
        diff_condition_concat=args.diff_condition_concat,
        diff_noise_skip=args.diff_noise_skip,
        diff_condition_contrast_weight=args.diff_condition_contrast_weight,
        diff_condition_contrast_margin=args.diff_condition_contrast_margin,
        diff_condition_recon_weight=args.diff_condition_recon_weight,
        diff_feature_norm=args.diff_feature_norm,
        diff_train_t_max=args.diff_train_t_max,
        strict_prior_timestep=args.strict_prior_timestep,
        diff_prior_start_t=args.diff_prior_start_t,
        diff_sample_clip=args.diff_sample_clip,
        diff_prior_direct=args.diff_prior_direct,
        diff_no_proto_condition=args.diff_no_proto_condition,
        diff_light_mlp=args.diff_light_mlp,
        diff_sample_noise_start=args.diff_sample_noise_start,
        diffusion_noise_only=True,
        diffusion_direction=args.diffusion_direction,
        a1_staged=args.a1_staged,
        a1_question_condition=args.a1_question_condition,
        use_matched_prior=args.use_matched_prior,
        a1_text_mask_prob=args.a1_text_mask_prob,
        a1_mask_token_id=args.a1_mask_token_id,
    )
    return model


def vqa_score(logits, labels):
    """Official VQAScore: soft-label mass at predicted class.

    logits: (B, C), labels: (B, C) soft multi-hot.
    Returns: scalar summed score (caller divides by sample count).
    """
    preds = logits.argmax(dim=1)
    one_hots = torch.zeros_like(labels)
    one_hots.scatter_(1, preds.view(-1, 1), 1)
    return (one_hots * labels).sum().item()


def evaluate_mode(model, val_loader, mode, device):
    """Run one evaluation pass under a given missing-modality mode.

    mode: 'vl', 'v', 'v_question', or 'l'.
       - vl: pass image and text (no missing)
       - v : pass image only with no question and no labels
       - v_question : pass image plus real question as diffusion condition,
         still without labels
       - l : pass text only (image missing), without labels
    """
    model.eval()
    model.set_mode('v' if mode == 'v_question' else mode)
    total_score = 0.0
    total = 0

    with torch.no_grad():
        for image, lang_tokens, pad_mask, labels in val_loader:
            labels_dev = labels.to(device)
            if mode == 'vl':
                image = image.to(device)
                lang_tokens = lang_tokens.to(device)
                pad_mask = pad_mask.to(device)
                with torch.cuda.amp.autocast():
                    result = model(image, lang_tokens, pad_mask, labels=None)
            elif mode in ('v', 'v_question'):
                image = image.to(device)
                if mode == 'v_question':
                    lang_tokens = lang_tokens.to(device)
                    pad_mask = pad_mask.to(device)
                else:
                    lang_tokens = None
                    pad_mask = None
                with torch.cuda.amp.autocast():
                    result = model(
                        image,
                        lang_tokens,
                        pad_mask,
                        labels=None,
                    )
            elif mode == 'l':
                lang_tokens = lang_tokens.to(device)
                pad_mask = pad_mask.to(device)
                with torch.cuda.amp.autocast():
                    result = model(None, lang_tokens, pad_mask, labels=None)
            else:
                raise ValueError(f'Unknown mode: {mode}')

            total_score += vqa_score(result['logits'].float(), labels_dev)
            total += labels.size(0)

    return total_score / max(total, 1) * 100.0


def evaluate_random(model, val_loader, device, missing_rate, seed):
    """Table II protocol: per-sample random missing modality at inference.

    Mirrors the training-time simulation in ``dataloader/vqav2_build.py``
    (independent Bernoulli with the same rate q for each modality):
    each sample independently loses image with prob q and text with prob q.
    States: 'vl' complete, 'v' text missing (strict, no question),
    'l' image missing; 'both' samples (prob q^2) are discarded from
    scoring, exactly as they are discarded during training data building.
    The val loader must not be shuffled; the per-sample assignment is drawn
    once from a seeded RNG for determinism.
    Returns (mixed_score, {'vl'/'v'/'l'/'both': {'score', 'count'}}).
    """
    rng = np.random.default_rng(seed)
    model.eval()
    totals = {'vl': [0.0, 0], 'v': [0.0, 0], 'l': [0.0, 0], 'both': [0.0, 0]}

    with torch.no_grad():
        for image, lang_tokens, pad_mask, labels in val_loader:
            labels_dev = labels.to(device)
            n = labels.size(0)
            r_img = rng.random(n)    # image missing if r_img < q
            r_text = rng.random(n)   # text missing  if r_text < q
            state = np.where(
                (r_img < missing_rate) & (r_text < missing_rate), 'both',
                np.where(r_img < missing_rate, 'l',
                np.where(r_text < missing_rate, 'v', 'vl')),
            )

            for st in np.unique(state):
                # torch.from_numpy breaks under numpy 2.x + older torch
                # ("expected np.ndarray (got numpy.ndarray)"); build via
                # torch.tensor instead.
                idx = torch.tensor(
                    np.nonzero(state == st)[0], dtype=torch.long)
                sub_labels = labels_dev[idx]
                if st == 'both':
                    # discarded both-missing samples (training protocol)
                    totals[st][1] += int(idx.numel())
                    continue
                if st == 'vl':
                    model.set_mode('vl')
                    with torch.cuda.amp.autocast():
                        result = model(
                            image[idx].to(device),
                            lang_tokens[idx].to(device),
                            pad_mask[idx].to(device),
                            labels=None,
                        )
                elif st == 'v':
                    model.set_mode('v')
                    with torch.cuda.amp.autocast():
                        result = model(
                            image[idx].to(device), None, None, labels=None)
                else:  # 'l'
                    model.set_mode('l')
                    with torch.cuda.amp.autocast():
                        result = model(
                            None,
                            lang_tokens[idx].to(device),
                            pad_mask[idx].to(device),
                            labels=None,
                        )
                totals[st][0] += vqa_score(result['logits'].float(), sub_labels)
                totals[st][1] += int(idx.numel())

    total_score = sum(s for st, (s, c) in totals.items() if st != 'both')
    total_n = sum(c for st, (s, c) in totals.items() if st != 'both')
    mixed = total_score / max(total_n, 1) * 100.0
    subscores = {
        st: {'score': s / max(c, 1) * 100.0, 'count': c}
        for st, (s, c) in totals.items()
    }
    return mixed, subscores


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    eval_seed = int(args.seed) + 100003
    random.seed(eval_seed)
    np.random.seed(eval_seed)
    torch.manual_seed(eval_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(eval_seed)

    training_config, config_path = load_training_config(args)
    method_config = None
    if training_config is not None:
        method_config = training_config.get('method_config')
    if method_config is None:
        method_config = METHOD_CONFIG[args.method]
    print(f'Method: {args.method} | missing_strategy: {method_config["missing"]}')

    # Build and load model
    print(f'Loading checkpoint: {args.checkpoint}')
    model = build_model(args, method_config)
    state_dict = torch.load(args.checkpoint, map_location='cpu')
    if 'state_dict' in state_dict:
        state_dict = state_dict['state_dict']
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'  [WARN] missing keys: {len(missing)} (first 5: {missing[:5]})')
    if unexpected:
        print(f'  [WARN] unexpected keys: {len(unexpected)} (first 5: {unexpected[:5]})')
    model = model.to(device)
    print(f'  loaded.')

    # Build val loader (vqa.rest_val.jsonl)
    tiny_dir = os.path.join(args.data_root, args.dataset_subdir)
    val_path = os.path.join(tiny_dir, 'vqa.rest_val.jsonl')
    if not os.path.exists(val_path):
        raise FileNotFoundError(f'Val set not found: {val_path}')

    # An explicit tokenizer path takes precedence over local defaults.
    if args.spm_model:
        spm_path = args.spm_model
    else:
        candidates = [
            Path(__file__).parents[2] / 'constants' / 'beit3.spm',
            Path(__file__).parents[3] / 'constants' / 'beit3.spm',
            Path(__file__).parents[3] / 'pretrained' / 'beit3' / 'beit3.spm',
        ]
        spm_path = next((str(p) for p in candidates if p.exists()), None)
        if spm_path is None:
            raise FileNotFoundError(
                f'beit3.spm 未找到。已尝试: {[str(p) for p in candidates]}'
            )
    print(f'SPM: {spm_path}')
    tokenizer = get_beit3_tokenizer(spm_path)
    val_transform = build_transform(is_train=False, input_size=args.img_size)
    val_dataset = VQAv2Dataset(
        val_path, tokenizer, val_transform,
        max_length=args.max_token_length, num_classes=args.num_classes,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=vqa_collate_fn, pin_memory=True,
    )
    print(f'Val samples: {len(val_dataset)}')

    # Evaluate four protocol conditions
    results = {}
    for mode in ['vl', 'v', 'v_question', 'l']:
        score = evaluate_mode(model, val_loader, mode, device)
        label = {
            'vl': 'Both (sanity)',
            'v':  'Image only  — text 100% missing, no question (strict)',
            'v_question': 'Image + real question  — text feature missing (upper bound)',
            'l':  'Text only  — image 100% missing  (Table 3)',
        }[mode]
        print(f'  [{mode}] VQAScore = {score:.4f}   ({label})')
        results[mode] = {'score': score, 'desc': label}

    # Table II: per-sample random missing at inference
    random_missing = None
    if args.random_missing_eval:
        if args.random_missing_rate is not None:
            rate = args.random_missing_rate
        elif training_config is not None and 'modal_missing_rate' in training_config:
            rate = float(training_config['modal_missing_rate'])
        else:
            rate = 0.3
        mixed, subscores = evaluate_random(
            model, val_loader, device,
            missing_rate=rate,
            seed=eval_seed + 7,
        )
        random_missing = {
            'missing_rate': rate,
            'protocol': 'independent per-modality Bernoulli (matches training '
                        'simulation); both-missing samples discarded',
            'mixed_score': mixed,
            'by_state': subscores,
        }
        print(f'  [random@q={rate:.2f}] mixed VQAScore = {mixed:.4f} '
              f"(vl n={subscores['vl']['count']}, v n={subscores['v']['count']}, "
              f"l n={subscores['l']['count']}, both n={subscores['both']['count']})")

    # Save
    output = {
        'checkpoint': args.checkpoint,
        'config': config_path,
        'method': args.method,
        'eval_seed': eval_seed,
        'model_flags': {
            'use_flow_matching': args.use_flow_matching,
            'fm_steps': args.fm_steps,
            'use_bridge_flow': args.use_bridge_flow,
            'bridge_noise_scale': args.bridge_noise_scale,
            'img_to_text_hidden_dim': args.img_to_text_hidden_dim,
            'text_to_img_hidden_dim': args.text_to_img_hidden_dim,
            'lambda_anchor': args.lambda_anchor,
            'use_diffusion': args.use_diffusion,
            'use_multi_proto_prior': args.use_multi_proto_prior,
            'multi_proto_k': args.multi_proto_k,
            'multi_proto_inference_only': args.multi_proto_inference_only,
            'multi_proto_direction': args.multi_proto_direction,
            'use_proto_reliability': args.use_proto_reliability,
            'proto_prior_tau': args.proto_prior_tau,
            'proto_reliability_beta': args.proto_reliability_beta,
            'use_ddim_proto_correction': args.use_ddim_proto_correction,
            'ddim_proto_eta': args.ddim_proto_eta,
            'ddim_proto_eta_mode': args.ddim_proto_eta_mode,
            'proto_guidance_warmup_rounds': args.proto_guidance_warmup_rounds,
            'proto_guidance_start_round': args.proto_guidance_start_round,
            'use_label_semantic_anchor': args.use_label_semantic_anchor,
            'proto_label_weight': args.proto_label_weight,
            'label_anchor_max_length': args.label_anchor_max_length,
            'use_question_intent_latent': args.use_question_intent_latent,
            'intent_tau': args.intent_tau,
            'lambda_gen_answer': args.lambda_gen_answer,
            'lambda_intent': args.lambda_intent,
            'use_intent_film': args.use_intent_film,
            'intent_ablation': args.intent_ablation,
            'intent_dropout_prob': args.intent_dropout_prob,
            'use_proto_intent_teacher': args.use_proto_intent_teacher,
            'lambda_intent_align': args.lambda_intent_align,
            'intent_teacher_tau': args.intent_teacher_tau,
            'use_missing_guided_generation': args.use_missing_guided_generation,
            'missing_guided_steps': args.missing_guided_steps,
            'lambda_disc_kd': args.lambda_disc_kd,
            'lambda_text_match': args.lambda_text_match,
            'disc_start_round': args.disc_start_round,
            'kd_temperature': args.kd_temperature,
            'a1_staged': args.a1_staged,
            'a1_question_condition': args.a1_question_condition,
            'use_matched_prior': args.use_matched_prior,
            'lambda_match': args.lambda_match,
            'a1_text_mask_prob': args.a1_text_mask_prob,
            'a1_mask_token_id': args.a1_mask_token_id,
        },
        'dataset_subdir': args.dataset_subdir,
        'num_val_samples': len(val_dataset),
        'scores': results,
        'vl_score': results['vl']['score'],
        'text_missing_v': results['v']['score'],
        'image_missing_l': results['l']['score'],
        'image_question_upper_bound': results['v_question']['score'],
    }
    if random_missing is not None:
        output['random_missing'] = random_missing
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f'\nSaved to {args.output}')

    # Pretty one-line summary
    print('\n=== Summary ===')
    print(f'  Both       : {results["vl"]["score"]:.4f}')
    print(f'  Text miss  : {results["v"]["score"]:.4f}')
    print(f'  Image+Q    : {results["v_question"]["score"]:.4f}')
    print(f'  Image miss : {results["l"]["score"]:.4f}')
    if random_missing is not None:
        print(f'  Random mix : {random_missing["mixed_score"]:.4f} '
              f'(q={random_missing["missing_rate"]:.2f}, '
              f'vl/v/l={random_missing["by_state"]["vl"]["score"]:.2f}/'
              f'{random_missing["by_state"]["v"]["score"]:.2f}/'
              f'{random_missing["by_state"]["l"]["score"]:.2f})')


if __name__ == '__main__':
    main()
