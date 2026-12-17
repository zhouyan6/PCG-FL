"""Unified BEiT3 training for all Table 1 methods.

Supports 10 methods from the PmcmFL paper:
  fedavg_ignore, fedmultimodal, fedmultimodal_rm,
  fedprox_mask, fediot_mask, fedpac_mask, fedhkd_mask,
  pmmfl_fa, pmmfl_hkd, pmcmfl

Usage:
    python -m experiment.vqav2.train_beit3_baselines \
        --method pmcmfl \
        --data_root /path/to/data/vqav2 \
        --pretrained /path/to/beit3_base_patch16_224.pth \
        --spm_model /path/to/beit3.spm \
        --modal_missing \
        --modal_missing_rate 0.3
"""

import argparse
import json
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from model.beit3_wrapper import BEiT3PmcmflWrapper
from trainers.beit3_unified_server import BEiT3UnifiedServer
from dataloader.vqav2_dataset import (
    VQAv2Dataset, build_transform, get_beit3_tokenizer, vqa_collate_fn,
)

logging.basicConfig(
    format='%(asctime)s %(levelname)-3s ==> %(message)s',
    level=logging.INFO,
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

# Method -> config mapping (Table 1)
# Paper Appendix F.2: all baselines except FedMultimodal use Random Mask.
# FedMultimodal uses Zero Mask. FedProx mu=1.0. FedHKD kd_alpha=0.05.
METHOD_CONFIG = {
    'fedavg_ignore': {
        'missing': 'ignore', 'agg': 'fedavg',
        'contrastive': False, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'fedmultimodal': {
        # Paper: FedMultimodal uses Zero Mask (mask), no other losses
        'missing': 'mask', 'agg': 'fedavg',
        'contrastive': False, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'fedmultimodal_rm': {
        # Paper: FedMultimodal + Recovery Module (MSE auxiliary)
        'missing': 'recovery', 'agg': 'fedavg',
        'contrastive': False, 'prototypes': False, 'recovery': True,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'fedprox_mask': {
        # Paper Appendix F.2: mu=1.0, Random Mask
        'missing': 'random_mask', 'agg': 'fedprox',
        'contrastive': False, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 1.0, 'kd_alpha': 0.0,
    },
    'fediot_mask': {
        # Paper: 100x aggregation weight for vl clients, Random Mask
        'missing': 'random_mask', 'agg': 'fediot',
        'contrastive': False, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'fedpac_mask': {
        # Paper: Feature Alignment loss (MSE, weight=1.0), Random Mask
        'missing': 'random_mask', 'agg': 'fedpac',
        'contrastive': False, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': True, 'fa_weight': 1.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'fedhkd_mask': {
        # Paper Appendix F.2: HKD weight=0.05, temperature=4, Random Mask
        'missing': 'random_mask', 'agg': 'fedhkd',
        'contrastive': False, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': True, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.05,
    },
    'pmmfl_fa': {
        # Paper: Prototype Mask + Feature Alignment (MSE, weight=1.0)
        'missing': 'prototype', 'agg': 'fedavg',
        'contrastive': False, 'prototypes': True, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': True, 'fa_weight': 1.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'pmmfl_hkd': {
        # Paper: Prototype Mask + HKD (weight=0.05, temperature=4)
        'missing': 'prototype', 'agg': 'fedhkd',
        'contrastive': False, 'prototypes': True, 'recovery': False,
        'use_hkd_loss': True, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.05,
    },
    'pmcmfl': {
        # Paper: Prototype Mask + Contrastive loss (gamma on fusion)
        'missing': 'prototype', 'agg': 'fedavg',
        'contrastive': True, 'prototypes': True, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'pmcmfl_dynamic': {
        # Improvement: Correlation matrix + dynamic prototype attribution
        'missing': 'dynamic', 'agg': 'fedavg',
        'contrastive': True, 'prototypes': True, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'pmcmfl_diffusion': {
        # Diffusion generation + correlation matrix guided prior
        'missing': 'diffusion', 'agg': 'fedavg',
        'contrastive': True, 'prototypes': True, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
}

# Table 2 ablation configs (paper Sec 4.3)
ABLATION_CONFIG = {
    'ablation_nopc_nopm': {
        # noPC/noPM: Random Mask, no contrastive, no prototypes
        'missing': 'random_mask', 'agg': 'fedavg',
        'contrastive': False, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'ablation_pc_nopm': {
        # PC/noPM: Random Mask + contrastive loss, no prototypes
        'missing': 'random_mask', 'agg': 'fedavg',
        'contrastive': True, 'prototypes': False, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
    'ablation_nopc_pm': {
        # noPC/PM: Prototype Mask, no contrastive, prototypes (PmmFL)
        'missing': 'prototype', 'agg': 'fedavg',
        'contrastive': False, 'prototypes': True, 'recovery': False,
        'use_hkd_loss': False, 'use_fa': False, 'fa_weight': 0.0,
        'mu': 0.0, 'kd_alpha': 0.0,
    },
}


def set_seed(seed):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description='BEiT3 VQAv2 — All Table 1 Methods'
    )

    # Method
    parser.add_argument('--method', type=str, default='pmcmfl',
                        choices=list(METHOD_CONFIG.keys()) + list(ABLATION_CONFIG.keys()),
                        help='Training method (Table 1 or Table 2 ablation)')

    # Data
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--dataset_subdir', type=str, default='tiny',
                        help='Subdir under data_root (tiny, tiny-p01, tiny-p04, etc.)')
    parser.add_argument('--output_dir', type=str, default='output')
    parser.add_argument('--pretrained', type=str, default=None)
    parser.add_argument('--spm_model', type=str, default=None)

    # Model
    parser.add_argument('--img_size', type=int, default=480)
    parser.add_argument('--patch_size', type=int, default=16)
    parser.add_argument('--drop_path_rate', type=float, default=0.1)
    parser.add_argument('--vocab_size', type=int, default=64010)
    parser.add_argument('--num_classes', type=int, default=310)

    # Federated learning
    parser.add_argument('--n_clients', type=int, default=30)
    parser.add_argument('--selected_client_nums', type=int, default=5)
    parser.add_argument('--communication_rounds', type=int, default=30)
    parser.add_argument('--local_epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--accum_steps', type=int, default=6,
                        help='Gradient accumulation steps (effective batch = batch_size * accum_steps)')
    parser.add_argument('--alpha', type=float, default=0.1)
    parser.add_argument('--modal_missing', action='store_true')
    parser.add_argument('--modal_missing_rate', type=float, default=0.3)
    parser.add_argument('--no_checkpoint', action='store_true',
                        help='Keep round scores and results without saving model weights.')

    # Optimizer
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--min_lr', type=float, default=3e-5)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--generator_lr_mult', type=float, default=1.0,
                        help='LR multiplier for diffusion generator (default 1.0; '
                             'e.g. 10.0 gives generator 10x the base LR without '
                             'increasing diff_weight)')
    parser.add_argument(
        '--head_lr_mult', type=float, default=1.0,
        help='LR multiplier for VQA head.* parameters. The official PmcmFL '
             'implementation uses 20.0.',
    )
    parser.add_argument(
        '--unimodal_lr_mult', type=float, default=1.0,
        help='LR multiplier used only for image-only/text-only client modes. '
             'The paired vl mode and diffusion generator keep the base LR.',
    )
    parser.add_argument(
        '--generator_only_adapt', action='store_true',
        help='Freeze the BEiT3 backbone, fusion, VQA head, prototypes and the '
             't2i generator; train only img_to_text_diff on paired vl data. '
             'Intended for adapting an i2t generator to a fixed checkpoint '
             'feature space.',
    )
    parser.add_argument(
        '--afs_alternating', action='store_true',
        help='FedDISC-style alternating freeze schedule: recovery rounds '
             'train only diffusion generators on paired vl data, while task '
             'rounds freeze generators and train the VQA model.',
    )
    parser.add_argument(
        '--afs_recovery_rounds', type=int, default=1,
        help='Number of consecutive recovery rounds in one AFS cycle.',
    )
    parser.add_argument(
        '--afs_task_rounds', type=int, default=1,
        help='Number of consecutive task rounds in one AFS cycle.',
    )
    parser.add_argument('--warmup_epochs', type=float, default=0)
    parser.add_argument('--clip_grad', type=float, default=None,
                        help='Max gradient norm for clipping (None=off)')
    parser.add_argument(
        '--amp_init_scale', type=float, default=65536.0,
        help='Initial CUDA AMP loss scale. Lower values avoid repeatedly '
             'overflowing at the start of every client/mode.',
    )
    parser.add_argument(
        '--amp_growth_interval', type=int, default=2000,
        help='Successful optimizer steps before AMP increases its scale.',
    )
    parser.add_argument(
        '--reuse_client_optimizer_scaler', action='store_true',
        help='Create one optimizer and AMP scaler per selected client and '
             'reuse their state across all interleaved vl/v/l local epochs. '
             'The default preserves the legacy per-mode-call reset behavior.',
    )
    parser.add_argument(
        '--vl_replay_fraction', type=float, default=0.0,
        help='Fraction of paired vl batches replayed after every interleaved '
             'local epoch. Replay is task-only and skips diffusion auxiliary '
             'losses. Must be in [0, 1].',
    )
    parser.add_argument('--layer_decay', type=float, default=1.0,
                        help='BEiT layer-wise LR decay rate (default: 1.0; '
                             'previous BEiT base setting was 0.65). '
                             'Layer d gets lr * '
                             'layer_decay^(depth-1-d); head gets full lr.')

    # Loss
    parser.add_argument('--gamma', type=float, default=0.01)
    parser.add_argument('--v_loss_weight', type=float, default=1e-8,
                        help='Contrastive loss weight for image modality (official: 1e-8)')
    parser.add_argument('--l_loss_weight', type=float, default=1e-8,
                        help='Contrastive loss weight for text modality (official: 1e-8)')
    parser.add_argument('--f_loss_weight', type=float, default=0.01,
                        help='Contrastive loss weight for fusion (official: 0.01)')
    parser.add_argument('--regularization_start_round', type=int, default=2)
    parser.add_argument('--correlation_tau', type=float, default=0.1,
                        help='Temperature for cross-modal correlation matrix softmax')
    parser.add_argument('--use_semantic_orthogonal_prototypes', action='store_true',
                        help='Refine aggregated class-mean prototypes with answer-head '
                             'semantic anchoring, cross-modal consistency, and '
                             'inter-class orthogonality before broadcasting them.')
    parser.add_argument('--proto_refine_steps', type=int, default=3,
                        help='Server-side optimization steps for semantic prototype refinement.')
    parser.add_argument('--proto_refine_lr', type=float, default=0.02,
                        help='Learning rate for semantic prototype refinement.')
    parser.add_argument('--proto_fit_weight', type=float, default=1.0,
                        help='Keep refined prototypes close to aggregated class means.')
    parser.add_argument('--proto_align_weight', type=float, default=0.05,
                        help='Same-class image/text/fusion prototype consistency weight.')
    parser.add_argument('--proto_orth_weight', type=float, default=0.01,
                        help='Different-class orthogonality weight.')
    parser.add_argument('--proto_answer_weight', type=float, default=0.02,
                        help='Answer semantic anchor weight via the global VQA head.')
    parser.add_argument('--use_label_semantic_anchor', action='store_true',
                        help='Anchor fusion prototypes to BEiT3 text embeddings '
                             'of answer words from answer2label.txt.')
    parser.add_argument('--proto_label_weight', type=float, default=0.0,
                        help='Weight for answer-word label semantic anchor loss.')
    parser.add_argument('--answer2label_path', type=str, default=None,
                        help='Optional path to answer2label.txt. Defaults to '
                             '<data_root>/<dataset_subdir>/answer2label.txt.')
    parser.add_argument('--label_anchor_max_length', type=int, default=8,
                        help='Token length for answer-word label anchor encoding.')
    parser.add_argument('--proto_refine_ema', type=float, default=0.0,
                        help='Optional EMA from previous refined prototype bank for stability.')
    parser.add_argument('--use_multi_proto_prior', action='store_true',
                        help='Use top-K client prototypes per class as a soft DDPM prior.')
    parser.add_argument('--multi_proto_k', type=int, default=3,
                        help='Number of client prototypes kept per class.')
    parser.add_argument(
        '--multi_proto_inference_only', action='store_true',
        help='Build/checkpoint the multi-prototype bank during training, but '
             'use it only after model.eval(); client optimization falls back '
             'to the stable single-prototype prior.',
    )
    parser.add_argument(
        '--multi_proto_direction', type=str, default='both',
        choices=['both', 'i2t', 't2i'],
        help='Directions allowed to use the multi-prototype prior.',
    )
    parser.add_argument('--use_proto_reliability', action='store_true',
                        help='Weight multi-prototype prior by count, compactness and consistency.')
    parser.add_argument('--proto_prior_tau', type=float, default=0.1,
                        help='Softmax temperature for multi-prototype prior selection.')
    parser.add_argument('--proto_reliability_beta', type=float, default=0.5,
                        help='Log-reliability weight in multi-prototype selection.')
    parser.add_argument('--use_ddim_proto_correction', action='store_true',
                        help='Apply entropy-aware prototype consistency correction in DDIM.')
    parser.add_argument('--ddim_proto_eta', type=float, default=0.25,
                        help='Maximum DDIM prototype correction strength.')
    parser.add_argument(
        '--ddim_proto_eta_mode', type=str, default='entropy',
        choices=['fixed', 'entropy'],
        help='Use a fixed correction strength or scale it by prototype entropy.',
    )
    parser.add_argument(
        '--proto_guidance_warmup_rounds', type=int, default=0,
        help='Linearly warm up multi-prototype/DDIM guidance over rounds; 0 disables warm-up.',
    )
    parser.add_argument(
        '--proto_guidance_start_round', type=int, default=0,
        help='Round at which prototype guidance warm-up starts.',
    )

    # Diffusion generation (pmcmfl_diffusion)
    parser.add_argument('--diff_weight', type=float, default=0.1)
    parser.add_argument('--cycle_weight', type=float, default=0.1,
                        help='[Deprecated alias of --lambda_cycle] Cycle consistency weight')
    parser.add_argument('--diff_timesteps', type=int, default=100)
    parser.add_argument('--ddim_steps', type=int, default=20)
    parser.add_argument(
        '--diff_condition_concat', action='store_true',
        help='Keep noisy target and condition separable by concatenating them '
             'at the denoiser input. Default keeps the legacy additive path.',
    )
    parser.add_argument(
        '--diff_noise_skip', action='store_true',
        help='Initialize DDPM prediction with the schedule-aware Gaussian '
             'baseline sqrt(1-alpha_bar_t)*x_t and learn a residual.',
    )
    parser.add_argument(
        '--diff_condition_contrast_weight', type=float, default=0.0,
        help='Weight for paired-vs-mismatched condition denoising margin loss.',
    )
    parser.add_argument(
        '--diff_condition_contrast_margin', type=float, default=0.02,
        help='Required per-sample noise-MSE advantage of the paired condition.',
    )
    parser.add_argument(
        '--diff_condition_recon_weight', type=float, default=0.0,
        help='Weight for direct available-to-target condition reconstruction.',
    )
    parser.add_argument(
        '--diff_feature_norm', type=str, default='none',
        choices=['none', 'layernorm', 'l2'],
        help='Feature normalization used consistently by DDPM train/sample.',
    )
    parser.add_argument(
        '--diff_train_t_max', type=int, default=-1,
        help='Maximum DDPM timestep sampled during noise training. -1 uses '
             'all timesteps; use 50 with a prototype prior starting at t=50.',
    )
    parser.add_argument(
        '--strict_prior_timestep', action='store_true',
        help='Make DDIM start at the exact timestep used to noise the prior '
             'and finish at the clean endpoint.',
    )
    parser.add_argument(
        '--diff_prior_start_t', type=int, default=-1,
        help='Timestep used to partially noise a prototype prior. -1 keeps '
             'the legacy midpoint behavior.',
    )
    parser.add_argument(
        '--diff_sample_clip', type=float, default=1.0,
        help='Absolute x0 clipping value during DDIM. Set 0 to disable.',
    )
    parser.add_argument(
        '--diff_prior_direct', action='store_true',
        help='Ablation: fill the missing feature with the retrieval prior '
             'directly and never invoke the generator.',
    )
    parser.add_argument(
        '--diff_no_proto_condition', action='store_true',
        help='Ablation: drop the prototype prior and zero the prototype bank '
             'inside the generator condition.',
    )
    parser.add_argument(
        '--diff_light_mlp', action='store_true',
        help='Ablation: replace the DDPM with a light MLP regression head on '
             'the same gated condition (MSE training).',
    )
    parser.add_argument(
        '--diff_sample_noise_start', action='store_true',
        help='Initialize DDIM completion from Gaussian noise at the prior start timestep.',
    )
    parser.add_argument(
        '--diffusion_noise_only', action='store_true',
        help='Use the lightweight DDPM path: skip anchor, cycle, intent and '
             'discriminative losses. Generated-answer supervision remains '
             'available when --lambda_gen_answer is positive.',
    )
    parser.add_argument(
        '--diffusion_direction', type=str, default='both',
        choices=['both', 'i2t', 't2i'],
        help='Diffusion direction. Single-direction mode requires '
             '--diffusion_noise_only.',
    )
    parser.add_argument(
        '--diffusion_unimodal_features', action='store_true',
        help='Train diffusion from image-only/text-only BEiT3 features rather '
             'than joint vl features, matching Table 3 inference.',
    )
    parser.add_argument(
        '--diffusion_detach_features', action='store_true',
        help='Detach diffusion inputs/targets so auxiliary gradients update '
             'the generator without perturbing the shared BEiT3 encoder.',
    )
    parser.add_argument('--use_flow_matching', action='store_true',
                        help='Use Flow Matching (straight-line interpolation + '
                             'Euler sampling) instead of DDPM/DDIM. Requires '
                             'fewer inference steps (4-8 vs 20).')
    parser.add_argument('--fm_steps', type=int, default=4,
                        help='Number of Euler sampling steps for Flow Matching '
                             '(default: 4). Ignored when --use_flow_matching is off.')
    parser.add_argument('--use_bridge_flow', action='store_true',
                        help='Use Prototype-anchored Bridge Flow: train and '
                             'sample from dynamic prototype prior to target '
                             'modality feature. Requires --use_flow_matching.')
    parser.add_argument('--bridge_noise_scale', type=float, default=0.0,
                        help='Optional zero-endpoint noise scale for bridge '
                             'flow trajectories.')
    parser.add_argument('--img_to_text_hidden_dim', type=int, default=1024,
                        help='Stage3/asymmetric denoiser hidden size for '
                             'image-to-text generation.')
    parser.add_argument('--text_to_img_hidden_dim', type=int, default=1024,
                        help='Stage3/asymmetric denoiser hidden size for '
                             'text-to-image generation.')
    parser.add_argument('--use_question_intent_latent', action='store_true',
                        help='Infer a question/answer intent latent from the '
                             'available modality and inject it into diffusion '
                             'conditioning.')
    parser.add_argument('--intent_tau', type=float, default=0.2,
                        help='Temperature for soft answer-intent distribution.')
    parser.add_argument('--lambda_gen_answer', type=float, default=0.0,
                        help='Answer-aware generation loss weight: generated '
                             'missing feature + available feature must predict '
                             'the VQA answer.')
    parser.add_argument(
        '--gen_answer_steps', type=int, default=3,
        help='Differentiable DDIM steps used by generated-answer supervision.',
    )
    parser.add_argument(
        '--gen_answer_start_round', type=int, default=3,
        help='First federated round that applies generated-answer supervision.',
    )
    parser.add_argument('--lambda_intent', type=float, default=0.0,
                        help='Auxiliary answer-intent predictor loss weight.')
    parser.add_argument('--use_intent_film', action='store_true',
                        help='Inject inferred intent into the denoiser via '
                             'zero-initialized residual FiLM modulation.')
    parser.add_argument('--intent_ablation', type=str, default='none',
                        choices=['none', 'zero', 'random', 'shuffle'],
                        help='Forward-only intent ablation for diagnostics.')
    parser.add_argument('--intent_dropout_prob', type=float, default=0.0,
                        help='Training-only probability of zeroing inferred '
                             'intent before FiLM conditioning.')
    parser.add_argument('--use_proto_intent_teacher', action='store_true',
                        help='Use target-modality prototype similarities as a '
                             'soft teacher for intent logits.')
    parser.add_argument('--lambda_intent_align', type=float, default=0.0,
                        help='Weight for prototype-level intent teacher KL loss.')
    parser.add_argument('--intent_teacher_tau', type=float, default=0.2,
                        help='Temperature for prototype-level intent teacher.')
    parser.add_argument('--use_missing_guided_generation', action='store_true',
                        help='In v/l missing-modality training, use '
                             'differentiable DDIM sampling so the VQA task loss '
                             'directly updates the cross-modal generator.')
    parser.add_argument('--missing_guided_steps', type=int, default=5,
                        help='DDIM steps for differentiable missing-mode '
                             'generation during v/l training.')
    parser.add_argument('--lambda_disc_kd', type=float, default=0.0,
                        help='Weight for delayed VQA-head KL distillation on '
                             'generated missing features.')
    parser.add_argument('--lambda_text_match', type=float, default=0.0,
                        help='Weight for cosine matching between generated '
                             'missing features and paired real features.')
    parser.add_argument('--disc_start_round', type=int, default=5,
                        help='Communication round to start discriminative '
                        'diffusion distillation.')

    # A1: staged question-conditioned diffusion completion
    parser.add_argument(
        '--a1_staged', action='store_true',
        help='Run the three-stage A1 schedule: i2t recovery, frozen-recovery '
             'VQA training, then low-LR joint fine-tuning.',
    )
    parser.add_argument('--a1_stage1_rounds', type=int, default=8)
    parser.add_argument('--a1_stage2_rounds', type=int, default=8)
    parser.add_argument('--a1_stage3_rounds', type=int, default=14)
    parser.add_argument(
        '--a1_joint_lr_mult', type=float, default=0.2,
        help='Global LR multiplier during A1 stage 3 joint fine-tuning.',
    )
    parser.add_argument(
        '--a1_joint_lr_decay', type=float, default=0.0,
        help='Cosine-decay floor for the A1 joint LR multiplier: over the '
             'joint rounds the effective multiplier decays from '
             'a1_joint_lr_mult to a1_joint_lr_mult * a1_joint_lr_decay. '
             '0 disables decay (constant multiplier, legacy behavior).',
    )
    parser.add_argument(
        '--server_ema', type=float, default=0.0,
        help='Server-side EMA beta applied to the aggregated global model '
             'each round (G_t = beta*G_{t-1} + (1-beta)*A_t). Smooths '
             '5-client FedAvg round-to-round oscillation. 0 disables EMA.',
    )
    parser.add_argument(
        '--a1_question_condition', action='store_true',
        help='Use an explicitly encoded question vector as diffusion condition.',
    )
    parser.add_argument(
        '--use_matched_prior', action='store_true',
        help='Use the trained img->answer matching classifier to build the '
             'text-prototype prior for i2t DDPM generation (matched-prior '
             'DDPM). Default off keeps the model byte-identical.',
    )
    parser.add_argument(
        '--lambda_match', type=float, default=0.1,
        help='Weight of the matching-classifier BCE loss (L_match).',
    )
    parser.add_argument(
        '--a1_text_mask_prob', type=float, default=0.5,
        help='Probability of masking non-padding question tokens for A1.',
    )
    parser.add_argument(
        '--a1_mask_token_id', type=int, default=64001,
        help='Tokenizer mask id used for A1 question masking.',
    )

    # ===== Ablation switches (Table 2, paper Sec 4.3) =====
    # All flags apply only to pmcmfl_dynamic / pmcmfl_diffusion.
    parser.add_argument('--disable_dynamic_attribution', action='store_true',
                        help='Ablation: skip dynamic attribution in v/l forward; '
                             'fall back to hard prototype lookup (training & inference).')
    parser.add_argument('--disable_adaptive_gating', action='store_true',
                        help='Ablation: fix diffusion condition gate alpha=0.5 instead '
                             'of learning it from h_local.')
    parser.add_argument('--lambda_cycle', type=float, default=None,
                        help='Cycle consistency loss weight. If unset, falls back to '
                             '--cycle_weight (default 0.1). Set 0 to disable cycle loss.')
    parser.add_argument('--lambda_anchor', type=float, default=1.0,
                        help='Prototype anchor loss weight inside diffusion_losses '
                             '(anchor pulls generated features toward dynamic prior). '
                             'Default 1.0; set 0 to disable anchor loss.')
    parser.add_argument(
        '--use_asymmetric_cycle', action='store_true',
        help='Enable image-to-generated-text-to-image cosine cycle in i2t '
             'noise-only training. The inverse generator is frozen on the '
             'cycle forward path.',
    )
    parser.add_argument(
        '--asymmetric_cycle_start_round', type=int, default=5,
        help='Communication round to start the asymmetric cycle loss.',
    )
    parser.add_argument(
        '--asymmetric_cycle_warmup_rounds', type=int, default=3,
        help='Rounds used to linearly ramp the asymmetric cycle loss.',
    )
    parser.add_argument(
        '--asymmetric_cycle_inverse_weight', type=float, default=0.1,
        help='Weight of paired real text-to-image DDPM training used to keep '
             'the frozen inverse cycle generator meaningful.',
    )
    parser.add_argument('--use_diffusion', type=lambda x: str(x).lower() != 'false',
                        default=True,
                        help='Ablation: when False, diffusion method uses dynamic prior '
                             'directly at inference (skips DDIM sampling). Training still '
                             'optimizes diffusion generators. Pass --use_diffusion false.')

    # FedProx (paper Appendix F.2: mu=1.0)
    parser.add_argument('--mu', type=float, default=1.0,
                        help='FedProx proximal term coefficient')

    # FedHKD (paper Appendix F.2: kd_alpha=0.05)
    parser.add_argument('--kd_alpha', type=float, default=0.05,
                        help='FedHKD distillation weight')
    parser.add_argument('--kd_temperature', type=float, default=4.0,
                        help='FedHKD temperature')

    # Misc
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--test_frequency', type=int, default=1)
    parser.add_argument(
        '--checkpoint_metric_mode', type=str, default='vl',
        choices=['vl', 'v', 'l'],
        help='Validation modality used to select best_model.pt. Use v for '
             'image-only/Table-3 text-missing diagnostics.',
    )
    parser.add_argument(
        '--save_best_vl_v', action='store_true',
        help='Also evaluate and save independent best_vl_model.pt and '
             'best_v_model.pt checkpoints each validation round.',
    )
    parser.add_argument(
        '--loss_log_interval', type=int, default=0,
        help='Print averaged component losses every N optimizer steps. '
             'Set 0 to keep only per-epoch and per-round summaries.',
    )
    parser.add_argument('--max_token_length', type=int, default=64)

    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if torch.cuda.is_available():
        logger.info(f'GPU available: {torch.cuda.device_count()} GPUs')

    # Resolve method config (Table 1 or Table 2 ablation)
    config = METHOD_CONFIG.get(args.method) or ABLATION_CONFIG.get(args.method)
    if config is None:
        logger.error(f"Unknown method: {args.method}")
        return
    logger.info(f"Method: {args.method}")
    logger.info(f"  Config: {config}")

    # Output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Data paths
    tiny_dir = os.path.join(args.data_root, args.dataset_subdir)
    if not Path(tiny_dir).exists():
        logger.error(
            f"Tiny VQA data not found at {tiny_dir}. Run vqav2_build.py first."
        )
        return

    # Tokenizer
    spm_path = args.spm_model
    if spm_path is None:
        spm_path = str(
            Path(__file__).parents[3] / 'pretrained' / 'beit3' / 'beit3.spm'
        )
    if not Path(spm_path).exists():
        logger.error(f"Sentencepiece model not found at {spm_path}")
        return
    tokenizer = get_beit3_tokenizer(spm_path)
    logger.info(f"Tokenizer loaded from {spm_path}")

    # Transforms
    train_transform = build_transform(
        is_train=True, input_size=args.img_size
    )
    val_transform = build_transform(
        is_train=False, input_size=args.img_size
    )

    # Build dataloaders
    logger.info("Building client dataloaders...")
    dataloader_dict = {}
    client_ids = []

    # Validation set
    val_data_path = os.path.join(tiny_dir, 'vqa.rest_val.jsonl')
    if os.path.exists(val_data_path):
        val_dataset = VQAv2Dataset(
            val_data_path, tokenizer, val_transform,
            max_length=args.max_token_length, num_classes=args.num_classes,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size,
            shuffle=False, num_workers=args.num_workers,
            collate_fn=vqa_collate_fn, pin_memory=True,
        )
        dataloader_dict['val'] = val_loader
        logger.info(f"Val set: {len(val_dataset)} samples")

    # Client splits
    noniid_dir = os.path.join(tiny_dir, 'non-iid')
    mm_dir = os.path.join(tiny_dir, 'modal-missing-non-iid')

    for client_id in range(args.n_clients):
        cid = f'client{client_id}'
        client_ids.append(cid)
        client_loaders = {}

        # For 'ignore' strategy: only use img-text (vl) data
        # v-only and l-only samples still need separate files
        if args.modal_missing:
            img_text_path = os.path.join(mm_dir, f'{cid}-img-text.jsonl')
        else:
            img_text_path = os.path.join(noniid_dir, f'{cid}.jsonl')

        if os.path.exists(img_text_path):
            ds = VQAv2Dataset(
                img_text_path, tokenizer, train_transform,
                max_length=args.max_token_length, num_classes=args.num_classes,
            )
            if len(ds) > 0:
                client_loaders['img-text'] = DataLoader(
                    ds, batch_size=args.batch_size,
                    shuffle=True, num_workers=args.num_workers,
                    collate_fn=vqa_collate_fn, pin_memory=True,
                )

        # v/l modes for modal_missing
        if args.modal_missing:
            img_only_path = os.path.join(mm_dir, f'{cid}-img-only.jsonl')
            if os.path.exists(img_only_path):
                ds = VQAv2Dataset(
                    img_only_path, tokenizer, train_transform,
                    max_length=args.max_token_length,
                    num_classes=args.num_classes,
                )
                if len(ds) > 0:
                    client_loaders['img-only'] = DataLoader(
                        ds, batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers,
                        collate_fn=vqa_collate_fn, pin_memory=True,
                    )

            text_only_path = os.path.join(mm_dir, f'{cid}-text-only.jsonl')
            if os.path.exists(text_only_path):
                ds = VQAv2Dataset(
                    text_only_path, tokenizer, train_transform,
                    max_length=args.max_token_length,
                    num_classes=args.num_classes,
                )
                if len(ds) > 0:
                    client_loaders['text-only'] = DataLoader(
                        ds, batch_size=args.batch_size,
                        shuffle=True, num_workers=args.num_workers,
                        collate_fn=vqa_collate_fn, pin_memory=True,
                    )

        if client_loaders:
            dataloader_dict[cid] = client_loaders

    logger.info(f"Total clients with data: {len(dataloader_dict)}")

    # Build model config
    from model.beit3.config import get_beit3_base_config
    model_args = get_beit3_base_config(
        img_size=args.img_size,
        patch_size=args.patch_size,
        drop_path_rate=args.drop_path_rate,
        vocab_size=args.vocab_size,
    )

    # Set training attributes on model_args
    # Use method-specific hyperparams from config, CLI args as overrides
    method_mu = config.get('mu', args.mu)
    method_kd_alpha = config.get('kd_alpha', args.kd_alpha)
    for k, v in {
        'num_classes': args.num_classes,
        'alpha': args.alpha,
        'data_root': args.data_root,
        'dataset_subdir': args.dataset_subdir,
        'spm_model': args.spm_model,
        'modal_missing_rate': args.modal_missing_rate,
        'no_checkpoint': args.no_checkpoint,
        'lr': args.lr,
        'min_lr': args.min_lr,
        'weight_decay': args.weight_decay,
        'warmup_epochs': args.warmup_epochs,
        'layer_decay': args.layer_decay,
        'head_lr_mult': args.head_lr_mult,
        'gamma': args.gamma,
        'v_loss_weight': args.v_loss_weight,
        'l_loss_weight': args.l_loss_weight,
        'f_loss_weight': args.f_loss_weight,
        'regularization_start_round': args.regularization_start_round,
        'correlation_tau': args.correlation_tau,
        'use_semantic_orthogonal_prototypes': args.use_semantic_orthogonal_prototypes,
        'proto_refine_steps': args.proto_refine_steps,
        'proto_refine_lr': args.proto_refine_lr,
        'proto_fit_weight': args.proto_fit_weight,
        'proto_align_weight': args.proto_align_weight,
        'proto_orth_weight': args.proto_orth_weight,
        'proto_answer_weight': args.proto_answer_weight,
        'use_label_semantic_anchor': args.use_label_semantic_anchor,
        'proto_label_weight': args.proto_label_weight,
        'answer2label_path': args.answer2label_path,
        'label_anchor_max_length': args.label_anchor_max_length,
        'proto_refine_ema': args.proto_refine_ema,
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
        'use_question_intent_latent': args.use_question_intent_latent,
        'intent_tau': args.intent_tau,
        'lambda_gen_answer': args.lambda_gen_answer,
        'gen_answer_steps': args.gen_answer_steps,
        'gen_answer_start_round': args.gen_answer_start_round,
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
        'a1_staged': args.a1_staged,
        'a1_stage1_rounds': args.a1_stage1_rounds,
        'a1_stage2_rounds': args.a1_stage2_rounds,
        'a1_stage3_rounds': args.a1_stage3_rounds,
        'a1_joint_lr_mult': args.a1_joint_lr_mult,
        'a1_joint_lr_decay': args.a1_joint_lr_decay,
        'server_ema': args.server_ema,
        'a1_question_condition': args.a1_question_condition,
        'use_matched_prior': args.use_matched_prior,
        'lambda_match': args.lambda_match,
        'a1_text_mask_prob': args.a1_text_mask_prob,
        'a1_mask_token_id': args.a1_mask_token_id,
        'communication_rounds': args.communication_rounds,
        'local_epochs': args.local_epochs,
        'batch_size': args.batch_size,
        'selected_client_nums': args.selected_client_nums,
        'modal_missing': args.modal_missing,
        'test_frequency': args.test_frequency,
        'checkpoint_metric_mode': args.checkpoint_metric_mode,
        'save_best_vl_v': args.save_best_vl_v,
        'loss_log_interval': args.loss_log_interval,
        'output_dir': str(output_dir),
        # Method config
        'method': args.method,
        'agg': config['agg'],
        'missing': config['missing'],
        'use_contrastive': config['contrastive'],
        'use_prototypes': config['prototypes'],
        'use_recovery': config['recovery'],
        'use_hkd_loss': config.get('use_hkd_loss', False),
        'use_fa': config.get('use_fa', False),
        'fa_weight': config.get('fa_weight', 0.0),
        'mu': method_mu,
        'kd_alpha': method_kd_alpha,
        'kd_temperature': args.kd_temperature,
        'diff_weight': args.diff_weight,
        'cycle_weight': args.cycle_weight if args.lambda_cycle is None else args.lambda_cycle,
        'lambda_cycle': args.lambda_cycle if args.lambda_cycle is not None else args.cycle_weight,
        'lambda_anchor': args.lambda_anchor,
        'disable_dynamic_attribution': args.disable_dynamic_attribution,
        'disable_adaptive_gating': args.disable_adaptive_gating,
        'use_diffusion': args.use_diffusion,
        'use_flow_matching': args.use_flow_matching,
        'fm_steps': args.fm_steps,
        'use_bridge_flow': args.use_bridge_flow,
        'bridge_noise_scale': args.bridge_noise_scale,
        'img_to_text_hidden_dim': args.img_to_text_hidden_dim,
        'text_to_img_hidden_dim': args.text_to_img_hidden_dim,
        'diff_timesteps': args.diff_timesteps,
        'ddim_steps': args.ddim_steps,
        'diff_condition_concat': args.diff_condition_concat,
        'diff_noise_skip': args.diff_noise_skip,
        'diff_condition_contrast_weight': (
            args.diff_condition_contrast_weight
        ),
        'diff_condition_contrast_margin': (
            args.diff_condition_contrast_margin
        ),
        'diff_condition_recon_weight': args.diff_condition_recon_weight,
        'diff_feature_norm': args.diff_feature_norm,
        'diff_train_t_max': args.diff_train_t_max,
        'strict_prior_timestep': args.strict_prior_timestep,
        'diff_prior_start_t': args.diff_prior_start_t,
        'diff_sample_clip': args.diff_sample_clip,
        'diffusion_noise_only': args.diffusion_noise_only,
        'diffusion_direction': args.diffusion_direction,
        'diffusion_unimodal_features': args.diffusion_unimodal_features,
        'diffusion_detach_features': args.diffusion_detach_features,
        'clip_grad': args.clip_grad,
        'amp_init_scale': args.amp_init_scale,
        'amp_growth_interval': args.amp_growth_interval,
        'reuse_client_optimizer_scaler': (
            args.reuse_client_optimizer_scaler
        ),
        'vl_replay_fraction': args.vl_replay_fraction,
        'use_asymmetric_cycle': args.use_asymmetric_cycle,
        'asymmetric_cycle_start_round': (
            args.asymmetric_cycle_start_round
        ),
        'asymmetric_cycle_warmup_rounds': (
            args.asymmetric_cycle_warmup_rounds
        ),
        'asymmetric_cycle_inverse_weight': (
            args.asymmetric_cycle_inverse_weight
        ),
        'unimodal_lr_mult': args.unimodal_lr_mult,
        'generator_only_adapt': args.generator_only_adapt,
        'afs_alternating': args.afs_alternating,
        'afs_recovery_rounds': args.afs_recovery_rounds,
        'afs_task_rounds': args.afs_task_rounds,
    }.items():
        setattr(model_args, k, v)

    # Build model
    model = BEiT3PmcmflWrapper(
        model_args,
        num_classes=args.num_classes,
        mode='vl',
        missing_strategy=config['missing'],
        use_contrastive=config['contrastive'],
        use_recovery=config['recovery'],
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
        use_question_intent_latent=args.use_question_intent_latent,
        intent_tau=args.intent_tau,
        lambda_gen_answer=args.lambda_gen_answer,
        gen_answer_steps=args.gen_answer_steps,
        gen_answer_start_round=args.gen_answer_start_round,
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
        a1_staged=args.a1_staged,
        a1_question_condition=args.a1_question_condition,
        use_matched_prior=args.use_matched_prior,
        a1_text_mask_prob=args.a1_text_mask_prob,
        a1_mask_token_id=args.a1_mask_token_id,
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
        diffusion_noise_only=args.diffusion_noise_only,
        diffusion_direction=args.diffusion_direction,
        diffusion_detach_features=args.diffusion_detach_features,
        use_asymmetric_cycle=args.use_asymmetric_cycle,
        asymmetric_cycle_start_round=args.asymmetric_cycle_start_round,
        asymmetric_cycle_warmup_rounds=(
            args.asymmetric_cycle_warmup_rounds
        ),
        asymmetric_cycle_inverse_weight=(
            args.asymmetric_cycle_inverse_weight
        ),
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"Model params: {total_params:.1f}M")

    # Server
    server = BEiT3UnifiedServer(
        model_args, model, device, client_ids,
        pretrained_path=args.pretrained,
    )

    # Save config
    config_path = output_dir / 'config.json'
    with open(config_path, 'w') as f:
        json.dump({**vars(args), 'method_config': config}, f, indent=2)
    logger.info(f"Config saved to {config_path}")

    # Train
    server.train(dataloader_dict)

    # Save results
    result = {
        'method': args.method,
        'method_config': config,
        'checkpoint_metric_mode': args.checkpoint_metric_mode,
        'best_val_score': server.best_score,
        'best_round': server.best_round,
        'final_score': getattr(server, 'final_score', server.best_score),
        'final_round': getattr(server, 'final_round', server.best_round),
        'loss_history': str(server.loss_history_path),
        'round_scores': [
            (int(r), float(s)) for r, s in server.round_scores
        ],
        'best_scores': {
            key: float(value) for key, value in server.best_scores.items()
        },
        'best_rounds': {
            key: int(value) for key, value in server.best_rounds.items()
        },
    }
    result_path = output_dir / 'result.json'
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    logger.info(
        f"Results: final_score={result['final_score']:.4f} "
        f"(best of last 10 rounds) at round {result['final_round']}"
    )
    logger.info(f"Results saved to {result_path}")


if __name__ == '__main__':
    main()
