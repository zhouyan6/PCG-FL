"""Unified BEiT3 Server: All Table 1 methods in one server.

Supports 10 methods from the PmcmFL paper via orthogonal parameters:
- Missing strategy: ignore / mask / prototype / recovery
- Aggregation: fedavg / fedprox / fedhkd / fedpac / fediot
- Contrastive loss: on (PmcmFL) / off (all others)
- Prototype management: on (PmmFL, PmcmFL) / off (baselines)
- Feature Alignment loss: on (FedPAC, PmmFL+FA) / off (others)
- HKD loss: on (FedHKD+Mask, PmmFL+HKD) / off (others)
"""

import copy
import gc
import json
import logging
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .beit3_optimizer import (
    create_optimizer,
    NativeScalerWithGradNormCount,
)

logger = logging.getLogger(__name__)


class BEiT3UnifiedServer:
    """Unified server for all Table 1 methods.

    Args:
        args: Experiment configuration (must include method_config attrs).
        model: BEiT3PmcmflWrapper (global model).
        device: Primary torch device.
        client_ids: List of client ID strings.
        pretrained_path: Path to BEiT3 pretrained weights (.pth).
    """

    def __init__(self, args, model, device, client_ids, pretrained_path=None):
        self.args = args
        self.device = device
        self.model = model
        self.client_ids = client_ids

        # Method configuration
        self.method = getattr(args, 'method', 'pmcmfl')
        self.agg = getattr(args, 'agg', 'fedavg')
        self.missing = getattr(args, 'missing', 'prototype')
        self.use_contrastive = getattr(args, 'use_contrastive', False)
        self.use_prototypes = getattr(args, 'use_prototypes', False)
        self.use_recovery = getattr(args, 'use_recovery', False)

        # HKD and FA loss flags
        self.use_hkd_loss = getattr(args, 'use_hkd_loss', False)
        self.use_fa = getattr(args, 'use_fa', False)
        self.fa_weight = getattr(args, 'fa_weight', 1.0)

        # Load pretrained weights
        if pretrained_path and Path(pretrained_path).exists():
            self._load_pretrained(pretrained_path)

        # Loss hyperparameters (official PmcmFL defaults)
        self.gamma = getattr(args, 'gamma', 0.01)
        self.v_loss_weight = getattr(args, 'v_loss_weight', 1e-8)
        self.l_loss_weight = getattr(args, 'l_loss_weight', 1e-8)
        self.f_loss_weight = getattr(args, 'f_loss_weight', 0.01)
        self.mu = getattr(args, 'mu', 0.01)  # FedProx
        self.kd_alpha = getattr(args, 'kd_alpha', 0.05)  # FedHKD (paper: 0.05)
        self.kd_temperature = getattr(args, 'kd_temperature', 4.0)
        self.regularization_start_round = getattr(
            args, 'regularization_start_round', 2
        )
        self.diff_weight = getattr(args, 'diff_weight', 0.1)
        # Prefer --lambda_cycle when provided (ablation override); else fall
        # back to legacy --cycle_weight. Both default to 0.1.
        self.cycle_weight = getattr(
            args, 'lambda_cycle', getattr(args, 'cycle_weight', 0.1)
        )
        self.lambda_gen_answer = getattr(args, 'lambda_gen_answer', 0.0)
        self.lambda_match = getattr(args, 'lambda_match', 0.0)
        self.gen_answer_steps = getattr(args, 'gen_answer_steps', 3)
        self.gen_answer_start_round = getattr(
            args, 'gen_answer_start_round', 3
        )
        self.lambda_intent = getattr(args, 'lambda_intent', 0.0)
        self.lambda_intent_align = getattr(args, 'lambda_intent_align', 0.0)
        self.lambda_disc_kd = getattr(args, 'lambda_disc_kd', 0.0)
        self.lambda_text_match = getattr(args, 'lambda_text_match', 0.0)
        self.disc_start_round = getattr(args, 'disc_start_round', 5)
        self.use_question_intent_latent = getattr(
            args, 'use_question_intent_latent', False
        )
        self.use_missing_guided_generation = getattr(
            args, 'use_missing_guided_generation', False
        )
        self.missing_guided_steps = getattr(args, 'missing_guided_steps', 5)
        self.diffusion_direction = getattr(args, 'diffusion_direction', 'both')
        self.diffusion_unimodal_features = getattr(
            args, 'diffusion_unimodal_features', False
        )
        self.diffusion_detach_features = getattr(
            args, 'diffusion_detach_features', False
        )
        self.generator_only_adapt = bool(
            getattr(args, 'generator_only_adapt', False)
        )
        self.afs_alternating = bool(
            getattr(args, 'afs_alternating', False)
        )
        self.afs_recovery_rounds = int(
            getattr(args, 'afs_recovery_rounds', 1)
        )
        self.afs_task_rounds = int(
            getattr(args, 'afs_task_rounds', 1)
        )
        if self.afs_recovery_rounds <= 0 or self.afs_task_rounds <= 0:
            raise ValueError(
                'afs_recovery_rounds and afs_task_rounds must be positive'
            )
        if self.afs_alternating and self.generator_only_adapt:
            raise ValueError(
                'afs_alternating and generator_only_adapt are mutually exclusive'
            )
        self._afs_trainable_logged = set()
        self._generator_adapt_trainable_logged = False
        self.a1_staged = bool(getattr(args, 'a1_staged', False))
        self.a1_stage1_rounds = max(
            1, int(getattr(args, 'a1_stage1_rounds', 8))
        )
        self.a1_stage2_rounds = max(
            1, int(getattr(args, 'a1_stage2_rounds', 8))
        )
        self.a1_stage3_rounds = max(
            1, int(getattr(args, 'a1_stage3_rounds', 14))
        )
        self.a1_joint_lr_mult = float(
            getattr(args, 'a1_joint_lr_mult', 0.2)
        )
        self.a1_joint_lr_decay = float(
            getattr(args, 'a1_joint_lr_decay', 0.0)
        )
        self.server_ema_beta = float(
            getattr(args, 'server_ema', 0.0)
        )
        self._ema_state = None
        self.a1_question_condition = bool(
            getattr(args, 'a1_question_condition', False)
        )
        self.a1_text_mask_prob = float(
            getattr(args, 'a1_text_mask_prob', 0.5)
        )
        self.a1_mask_token_id = int(
            getattr(args, 'a1_mask_token_id', -1)
        )
        if self.a1_staged:
            if self.missing != 'diffusion':
                raise ValueError('a1_staged requires missing=diffusion')
            if self.a1_stage1_rounds + self.a1_stage2_rounds + self.a1_stage3_rounds <= 0:
                raise ValueError('A1 stage lengths must be positive')
            if not 0.0 <= self.a1_text_mask_prob <= 1.0:
                raise ValueError('a1_text_mask_prob must be in [0, 1]')
            if self.a1_joint_lr_mult <= 0:
                raise ValueError('a1_joint_lr_mult must be positive')
            logger.info(
                'A1 staged question-conditioned training enabled: '
                f'stage1={self.a1_stage1_rounds}, '
                f'stage2={self.a1_stage2_rounds}, '
                f'stage3={self.a1_stage3_rounds}, '
                f'joint_lr_mult={self.a1_joint_lr_mult}, '
                f'mask_prob={self.a1_text_mask_prob}'
            )
        self.checkpoint_metric_mode = getattr(
            args, 'checkpoint_metric_mode', 'vl'
        )
        self.save_best_vl_v = bool(getattr(args, 'save_best_vl_v', False))
        self.checkpoint_eval_seed = int(getattr(args, 'seed', 42)) + 100003
        if self.use_question_intent_latent:
            logger.info(
                "Question-intent answer-aware generation enabled: "
                f"lambda_gen_answer={self.lambda_gen_answer}, "
                f"lambda_intent={self.lambda_intent}, "
                f"lambda_intent_align={self.lambda_intent_align}"
            )
        if self.lambda_gen_answer > 0:
            logger.info(
                "Generated-feature VQA supervision enabled: "
                f"lambda_gen_answer={self.lambda_gen_answer}, "
                f"steps={self.gen_answer_steps}, "
                f"start_round={self.gen_answer_start_round}"
            )
        if self.use_missing_guided_generation:
            logger.info(
                "Missing-mode answer-guided generation enabled: "
                f"steps={self.missing_guided_steps}"
            )
        if self.diffusion_unimodal_features or self.diffusion_detach_features:
            logger.info(
                "Diffusion feature training path: "
                f"unimodal={self.diffusion_unimodal_features}, "
                f"detach={self.diffusion_detach_features}"
            )
        if self.generator_only_adapt:
            if self.missing != 'diffusion':
                raise ValueError(
                    'generator_only_adapt requires missing=diffusion'
                )
            diffusion_direction = getattr(args, 'diffusion_direction', 'both')
            if diffusion_direction not in ('both', 'i2t'):
                raise ValueError(
                    'generator_only_adapt requires diffusion_direction i2t '
                    'or both'
                )
            if self.checkpoint_metric_mode != 'v':
                logger.warning(
                    'generator_only_adapt is normally selected with '
                    'checkpoint_metric_mode=v'
                )
            logger.info(
                'Generator-only adaptation enabled: trainable='
                'img_to_text_diff, training_modes=vl, prototypes=fixed'
            )
        if self.afs_alternating:
            logger.info(
                'AFS alternating freeze enabled: '
                f'recovery_rounds={self.afs_recovery_rounds}, '
                f'task_rounds={self.afs_task_rounds}'
            )
        if self.lambda_disc_kd > 0 or self.lambda_text_match > 0:
            logger.info(
                "Discriminative diffusion distillation enabled: "
                f"lambda_disc_kd={self.lambda_disc_kd}, "
                f"lambda_text_match={self.lambda_text_match}, "
                f"kd_temperature={self.kd_temperature}, "
                f"disc_start_round={self.disc_start_round}"
            )

        # VQA criterion: BCEWithLogitsLoss * num_classes (official code)
        # BCE handles soft labels from 10 annotators; *C restores loss magnitude
        # (PyTorch BCE 'mean' divides by B*C, so *C gives mean over B)
        self.criterion = nn.BCEWithLogitsLoss(reduction='mean')
        self.num_classes = getattr(args, 'num_classes', 310)

        # Gradient clipping and explicit AMP scale.
        self.clip_grad = getattr(args, 'clip_grad', None)
        self.amp_init_scale = float(
            getattr(args, 'amp_init_scale', 2.0 ** 16)
        )
        self.amp_growth_interval = int(
            getattr(args, 'amp_growth_interval', 2000)
        )
        self.reuse_client_optimizer_scaler = bool(
            getattr(args, 'reuse_client_optimizer_scaler', False)
        )
        self.vl_replay_fraction = float(
            getattr(args, 'vl_replay_fraction', 0.0)
        )
        if not 0.0 <= self.vl_replay_fraction <= 1.0:
            raise ValueError('vl_replay_fraction must be in [0, 1]')
        logger.info(
            'Client optimizer/scaler lifecycle: '
            + (
                'persistent across all interleaved local modes/epochs'
                if self.reuse_client_optimizer_scaler
                else 'legacy reset on every mode/epoch call'
            )
        )
        logger.info(
            'Optimizer protocol: '
            f"head_lr_mult={getattr(args, 'head_lr_mult', 1.0)}, "
            f'clip_grad={self.clip_grad}'
        )
        if self.vl_replay_fraction > 0:
            logger.info(
                'Paired vl replay enabled after each local epoch: '
                f'fraction={self.vl_replay_fraction:.3f}, '
                'diffusion_aux=False'
            )
        self.unimodal_lr_mult = float(
            getattr(args, 'unimodal_lr_mult', 1.0)
        )
        if self.unimodal_lr_mult <= 0:
            raise ValueError('unimodal_lr_mult must be positive')
        if self.unimodal_lr_mult != 1.0:
            logger.info(
                'Mode-specific local LR enabled: '
                f'vl=1.0, v/l={self.unimodal_lr_mult}'
            )

        # Loss observability. Epoch and round summaries are always emitted;
        # loss_log_interval controls additional optimizer-step window averages.
        self.loss_log_interval = max(
            0, int(getattr(args, 'loss_log_interval', 0))
        )
        output_dir = Path(getattr(args, 'output_dir', 'output'))
        output_dir.mkdir(parents=True, exist_ok=True)
        self.loss_history_path = output_dir / 'loss_history.jsonl'
        self.loss_history_path.write_text('', encoding='utf-8')
        logger.info(
            "Loss tracking enabled: epoch/round summaries, "
            f"step_interval={self.loss_log_interval}, "
            f"history={self.loss_history_path}"
        )

        # Global prototypes (only for PmmFL/PmcmFL)
        embed_dim = args.encoder_embed_dim
        num_classes = getattr(args, 'num_classes', 310)
        self.global_prototypes = {
            'img': torch.zeros(num_classes, embed_dim, device=device),
            'text': torch.zeros(num_classes, embed_dim, device=device),
            'fusion': torch.zeros(num_classes, embed_dim, device=device),
        }
        self.correlation_tau = getattr(args, 'correlation_tau', 0.1)
        self.use_multi_proto_prior = getattr(args, 'use_multi_proto_prior', False)
        self.multi_proto_k = getattr(args, 'multi_proto_k', 3)
        self.use_proto_reliability = getattr(args, 'use_proto_reliability', False)
        self.proto_prior_tau = getattr(args, 'proto_prior_tau', 0.1)
        self.proto_reliability_beta = getattr(
            args, 'proto_reliability_beta', 0.5
        )
        self.use_ddim_proto_correction = getattr(
            args, 'use_ddim_proto_correction', False
        )
        self.ddim_proto_eta = getattr(args, 'ddim_proto_eta', 0.25)
        self.ddim_proto_eta_mode = getattr(
            args, 'ddim_proto_eta_mode', 'entropy'
        )
        self.proto_guidance_warmup_rounds = max(
            0, int(getattr(args, 'proto_guidance_warmup_rounds', 0))
        )
        self.proto_guidance_start_round = max(
            0, int(getattr(args, 'proto_guidance_start_round', 0))
        )
        for ptype in ('img', 'text', 'fusion'):
            self.global_prototypes[f'{ptype}_multi'] = torch.zeros(
                num_classes, self.multi_proto_k, embed_dim, device=device
            )
            self.global_prototypes[f'{ptype}_multi_reliability'] = torch.zeros(
                num_classes, self.multi_proto_k, device=device
            )
        if self.generator_only_adapt:
            prototype_attrs = {
                'img': 'img_prototype',
                'text': 'text_prototype',
                'fusion': 'fusion_prototype',
            }
            for ptype, attr_name in prototype_attrs.items():
                checkpoint_proto = getattr(self.model, attr_name, None)
                if checkpoint_proto is None:
                    raise AttributeError(
                        f'Checkpoint model has no prototype buffer {attr_name}'
                    )
                self.global_prototypes[ptype] = (
                    checkpoint_proto.detach().clone().to(device)
                )
            if hasattr(self.model, 'set_prototypes'):
                self.model.set_prototypes(self.global_prototypes)
            logger.info(
                'Initialized fixed generator-adaptation prototypes from '
                'the pretrained checkpoint'
            )
        if self.use_multi_proto_prior:
            logger.info(
                "Reliability-aware multi-prototype prior enabled: "
                f"k={self.multi_proto_k}, reliability={self.use_proto_reliability}, "
                f"tau={self.proto_prior_tau}, beta={self.proto_reliability_beta}, "
                f"ddim_correction={self.use_ddim_proto_correction}, "
                f"eta={self.ddim_proto_eta}, "
                f"eta_mode={self.ddim_proto_eta_mode}, "
                f"warmup={self.proto_guidance_warmup_rounds}"
            )
        self.use_semantic_orthogonal_prototypes = getattr(
            args, 'use_semantic_orthogonal_prototypes', False
        )
        self.proto_refine_steps = getattr(args, 'proto_refine_steps', 3)
        self.proto_refine_lr = getattr(args, 'proto_refine_lr', 0.02)
        self.proto_fit_weight = getattr(args, 'proto_fit_weight', 1.0)
        self.proto_align_weight = getattr(args, 'proto_align_weight', 0.05)
        self.proto_orth_weight = getattr(args, 'proto_orth_weight', 0.01)
        self.proto_answer_weight = getattr(args, 'proto_answer_weight', 0.02)
        self.use_label_semantic_anchor = getattr(
            args, 'use_label_semantic_anchor', False
        )
        self.proto_label_weight = getattr(args, 'proto_label_weight', 0.0)
        self.answer2label_path = getattr(args, 'answer2label_path', None)
        self.label_anchor_max_length = getattr(args, 'label_anchor_max_length', 8)
        self.label_answer_words = None
        self.label_tokenizer = None
        self.proto_refine_ema = getattr(args, 'proto_refine_ema', 0.0)
        self.semantic_prototype_cache = {}
        if self.use_semantic_orthogonal_prototypes:
            logger.info(
                "Semantic-orthogonal prototype refinement enabled: "
                f"steps={self.proto_refine_steps}, lr={self.proto_refine_lr}, "
                f"fit={self.proto_fit_weight}, align={self.proto_align_weight}, "
                f"orth={self.proto_orth_weight}, answer={self.proto_answer_weight}, "
                f"label={self.proto_label_weight}, "
                f"ema={self.proto_refine_ema}"
            )
        if self.use_label_semantic_anchor:
            logger.info(
                "Label semantic anchor enabled: "
                f"weight={self.proto_label_weight}, "
                f"max_length={self.label_anchor_max_length}"
            )
            self._prepare_label_semantic_anchor_inputs()

        # Tracking
        self.best_score = 0.0
        self.best_round = -1
        self.round_scores = []
        self.best_scores = {'vl': 0.0, 'v': 0.0}
        self.best_rounds = {'vl': -1, 'v': -1}
        self.model_setting_str = self._get_model_setting()

    @staticmethod
    def _metric_value(value):
        """Detach a scalar tensor without changing the training graph."""
        if torch.is_tensor(value):
            return float(value.detach().float().item())
        return float(value)

    @classmethod
    def _accumulate_loss_metrics(cls, sums, counts, metrics):
        for key, value in metrics.items():
            if value is None:
                continue
            scalar = cls._metric_value(value)
            sums[key] = sums.get(key, 0.0) + scalar
            counts[key] = counts.get(key, 0) + 1

    @staticmethod
    def _average_loss_metrics(sums, counts):
        return {
            key: sums[key] / max(counts.get(key, 0), 1)
            for key in sums
        }

    def _log_loss_metrics(self, scope, context, metrics):
        """Write readable log lines and one machine-readable JSONL record."""
        ordered_keys = (
            'total', 'task', 'fedprox', 'fedprox_weighted',
            'hkd', 'hkd_weighted', 'clip_img', 'clip_img_weighted',
            'clip_text', 'clip_text_weighted', 'clip_fusion',
            'clip_fusion_weighted', 'fa', 'fa_weighted', 'recovery',
              'recovery_weighted', 'diff_noise', 'diff_noise_i2t',
              'diff_noise_t2i', 'diff_noise_weighted',
              'diff_condition_contrast',
              'diff_condition_contrast_i2t',
              'diff_condition_contrast_t2i',
              'diff_condition_contrast_weighted',
              'diff_condition_recon', 'diff_condition_recon_i2t',
              'diff_condition_recon_t2i',
              'diff_condition_recon_weighted', 'anchor',
            'anchor_text', 'anchor_img', 'anchor_weighted', 'diff',
            'diff_weighted', 'cycle', 'cycle_img', 'cycle_text',
            'cycle_img_raw', 'cycle_ramp', 'asym_inverse_diff',
            'cycle_weighted', 'gen_answer', 'gen_answer_i2t',
            'gen_answer_t2i', 'gen_answer_weighted',
            'intent', 'intent_weighted', 'intent_align',
            'intent_align_weighted', 'disc_kd', 'disc_kd_i2t',
            'disc_kd_t2i', 'disc_kd_weighted', 'text_match',
            'text_match_text', 'text_match_img', 'text_match_weighted',
            'disc', 'grad_norm', 'amp_scale', 'optimizer_step_skipped',
            'generator_grad_norm',
            'generator_i2t_grad_norm', 'generator_t2i_grad_norm',
            'generator_grad_present',
        )
        keys = [key for key in ordered_keys if key in metrics]
        keys.extend(sorted(key for key in metrics if key not in keys))

        context_text = ' '.join(
            f"{key}={value}" for key, value in context.items()
        )
        for start in range(0, len(keys), 8):
            chunk = keys[start:start + 8]
            values = ' '.join(f"{key}={metrics[key]:.6f}" for key in chunk)
            logger.info(f"Loss[{scope}] {context_text} | {values}")

        record = {'scope': scope, **context, **metrics}
        with self.loss_history_path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + '\n')

    @staticmethod
    def _module_grad_norm(module):
        """Return an unscaled L2 gradient norm, or zero when no grad exists."""
        if module is None:
            return 0.0
        squared_norm = 0.0
        found_grad = False
        for param in module.parameters():
            if param.grad is None:
                continue
            found_grad = True
            param_norm = param.grad.detach().float().norm(2).item()
            squared_norm += param_norm * param_norm
        return squared_norm ** 0.5 if found_grad else 0.0

    def _load_pretrained(self, path):
        """Load pretrained BEiT3 weights.

        Handles position embedding interpolation when fine-tuning at a
        different resolution than pre-training (e.g., 224 -> 480).
        """
        checkpoint = torch.load(path, map_location='cpu')
        if 'model' in checkpoint:
            checkpoint = checkpoint['model']

        model_state = self.model.state_dict()
        args = self.args
        img_size = getattr(args, 'img_size', 480)
        patch_size = getattr(args, 'patch_size', 16)

        new_state = {}
        skipped = 0
        for k, v in checkpoint.items():
            name = k
            if name.startswith('module.'):
                name = name[len('module.'):]

            if name not in model_state:
                continue

            if v.shape != model_state[name].shape:
                # Position embedding: interpolate from pretrained resolution
                if 'embed_positions' in name and v.ndim == 2:
                    new_state[name] = self._interpolate_pos_embed(
                        v, model_state[name].shape[0],
                        img_size, patch_size,
                    )
                    logger.info(
                        f"  Interpolated {name}: "
                        f"{list(v.shape)} -> {list(new_state[name].shape)}"
                    )
                else:
                    skipped += 1
            else:
                new_state[name] = v

        # Also try stripping 'beit3.' if no match
        if len(new_state) == 0:
            for k, v in checkpoint.items():
                name = k
                if name.startswith('module.'):
                    name = name[len('module.'):]
                if name.startswith('beit3.'):
                    name = name[len('beit3.'):]
                if name not in model_state:
                    continue
                if v.shape != model_state[name].shape:
                    if 'embed_positions' in name and v.ndim == 2:
                        new_state[name] = self._interpolate_pos_embed(
                            v, model_state[name].shape[0],
                            img_size, patch_size,
                        )
                    else:
                        skipped += 1
                else:
                    new_state[name] = v

        model_state.update(new_state)
        self.model.load_state_dict(model_state)
        logger.info(
            f"Loaded {len(new_state)} pretrained params from {path} "
            f"(skipped {skipped})"
        )

    @staticmethod
    def _interpolate_pos_embed(old_pos, new_length, img_size, patch_size):
        """Interpolate position embeddings for resolution change.

        BEiT3 position layout: [special_tokens (3)] + [image_patches (H*W)]
        - 224: 3 + 14*14 = 199
        - 480: 3 + 30*30 = 903

        Keeps special tokens unchanged, 2D bicubic interpolates image patches.
        """
        grid_old = int((old_pos.shape[0] - 3) ** 0.5)
        grid_new = img_size // patch_size
        dim = old_pos.shape[-1]

        # Split special tokens and image patches
        special = old_pos[:3]  # (3, dim)
        patches = old_pos[3:]   # (H*W, dim)

        # Reshape to 2D grid and interpolate
        patches = patches.reshape(1, grid_old, grid_old, dim)
        patches = patches.permute(0, 3, 1, 2).float()  # (1, dim, H, W)
        patches = torch.nn.functional.interpolate(
            patches,
            size=(grid_new, grid_new),
            mode='bicubic',
            align_corners=False,
        )
        patches = patches.permute(0, 2, 3, 1).reshape(-1, dim)  # (H*W, dim)

        return torch.cat([special, patches], dim=0)

    def _get_model_setting(self):
        args = self.args
        s = f"{self.method}"
        s += f"_c{getattr(args, 'num_classes', 310)}"
        s += f"_a{str(getattr(args, 'alpha', 0.1)).replace('.', '')}"
        s += f"_mm{str(getattr(args, 'modal_missing_rate', 0.3)).replace('.', '')}"
        if self.use_contrastive:
            s += f"_gamma{str(self.gamma).replace('.', '')}"
        if self.agg == 'fedprox':
            s += f"_mu{str(self.mu).replace('.', '')}"
        return s

    # ------------------------------------------------------------------
    # Aggregation methods
    # ------------------------------------------------------------------

    # Keys to skip in FedAvg (managed separately by aggregate_prototypes)
    _PROTOTYPE_KEYS = {
        'img_prototype', 'text_prototype', 'fusion_prototype',
        'target_prototype', 'correlation_matrix',
        'img_multi_prototype', 'text_multi_prototype', 'fusion_multi_prototype',
        'img_multi_proto_reliability', 'text_multi_proto_reliability',
        'fusion_multi_proto_reliability',
    }

    _GENERATOR_PREFIXES = {
        'i2t': 'img_to_text_diff.',
        't2i': 'text_to_img_diff.',
    }

    def _average_weights(
        self, local_sd_list, client_weights, generator_weights=None
    ):
        """FedAvg: weighted average of client model states.

        Skips prototype buffers (img/text/fusion/target_prototype,
        correlation_matrix) which are aggregated separately via
        aggregate_prototypes with type-specific weights. Cross-modal generator
        states use direction-specific counts because they are not trained by
        every local modality split.
        """
        if len(local_sd_list) != len(client_weights):
            raise ValueError('local states and client weights must align')

        if generator_weights is None:
            generator_weights = {}
        elif not isinstance(generator_weights, dict):
            generator_weights = {
                'i2t': generator_weights,
                't2i': generator_weights,
            }

        for direction, weights in generator_weights.items():
            if len(weights) != len(local_sd_list):
                raise ValueError(
                    f'{direction} generator weights and local states must align'
                )

        global_sd = self.model.state_dict()

        for key in global_sd:
            if key in self._PROTOTYPE_KEYS:
                continue  # managed by aggregate_prototypes

            weights = client_weights
            for direction, prefix in self._GENERATOR_PREFIXES.items():
                if key.startswith(prefix):
                    weights = generator_weights.get(direction, client_weights)
                    break

            contributors = [
                (float(weight), state[key])
                for weight, state in zip(weights, local_sd_list)
                if weight > 0 and key in state
            ]
            total = sum(weight for weight, _ in contributors)
            if total <= 0:
                # No client trained this generator direction in the round.
                continue

            weighted_sum = sum(
                weight * value for weight, value in contributors
            )
            global_sd[key] = (weighted_sum / total).to(self.device)

        self.model.load_state_dict(global_sd)

    def _apply_server_ema(self):
        """Exponential moving average of the aggregated global weights.

        G_t = beta * G_{t-1} + (1 - beta) * A_t, applied in-place to
        ``self.model`` after each round's aggregation. Non-float tensors
        (integer buffers, masks) are copied through unchanged.
        """
        beta = self.server_ema_beta
        sd = self.model.state_dict()
        if self._ema_state is None:
            self._ema_state = {
                k: v.detach().clone() for k, v in sd.items()
            }
            logger.info('Server EMA initialized (beta=%.3f)', beta)
            return
        for key, value in sd.items():
            shadow = self._ema_state[key]
            if value.dtype.is_floating_point:
                shadow.mul_(beta).add_(value.detach(), alpha=1.0 - beta)
            else:
                shadow.copy_(value)
        self.model.load_state_dict(self._ema_state, strict=False)

    def _aggregate_fediot(
        self, local_sd_list, client_weights, client_data_types,
        generator_weights=None,
    ):
        """FedIoT: standard FedAvg but with 100x weight for multimodal (vl) clients.

        The paper states: "100 times the aggregation weight for image-text pairs".
        Clients with 'vl' data type get their sample-based weight multiplied by 100.

        Args:
            local_sd_list: List of client state dicts.
            client_weights: List of sample counts per client.
            client_data_types: List of data type per client ('vl' or 'unimodal').
        """
        adjusted_weights = []
        for w, dtype in zip(client_weights, client_data_types):
            if dtype == 'vl':
                adjusted_weights.append(w * 100.0)
            else:
                adjusted_weights.append(w)

        adjusted_generator_weights = {}
        for direction, weights in (generator_weights or {}).items():
            adjusted_generator_weights[direction] = [
                weight * (100.0 if dtype == 'vl' else 1.0)
                for weight, dtype in zip(weights, client_data_types)
            ]

        self._average_weights(
            local_sd_list,
            adjusted_weights,
            generator_weights=adjusted_generator_weights,
        )

    # ------------------------------------------------------------------
    # Cross-modal correlation matrix
    # ------------------------------------------------------------------

    def _compute_correlation_matrix(self):
        """Compute M = softmax(P_img_norm · P_text_norm^T / τ, dim=-1)."""
        p_img = self.global_prototypes['img']
        p_text = self.global_prototypes['text']
        if p_img.abs().sum() == 0 or p_text.abs().sum() == 0:
            return
        p_img_norm = F.normalize(p_img.float(), dim=-1)
        p_text_norm = F.normalize(p_text.float(), dim=-1)
        M = F.softmax(p_img_norm @ p_text_norm.T / self.correlation_tau, dim=-1)
        self.global_prototypes['correlation_matrix'] = M

    @staticmethod
    def _prototype_valid_mask(proto):
        """Classes whose prototype is observed in the selected clients."""
        return proto.detach().abs().sum(dim=1) > 0

    @staticmethod
    def _cosine_alignment_loss(proto_a, proto_b, valid_mask):
        if valid_mask.sum() == 0:
            return None
        return (
            1.0 - F.cosine_similarity(
                proto_a[valid_mask].float(),
                proto_b[valid_mask].float(),
                dim=-1,
            )
        ).mean()

    @staticmethod
    def _orthogonal_loss(proto, valid_mask):
        if valid_mask.sum() <= 1:
            return None
        proto = F.normalize(proto[valid_mask].float(), dim=-1)
        gram = proto @ proto.T
        eye = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)
        return (gram - eye).pow(2).mean()

    def _resolve_answer2label_path(self):
        if self.answer2label_path:
            return Path(self.answer2label_path).expanduser()

        data_root = getattr(self.args, 'data_root', None)
        dataset_subdir = getattr(self.args, 'dataset_subdir', None)
        if data_root and dataset_subdir:
            return Path(data_root).expanduser() / dataset_subdir / 'answer2label.txt'
        return None

    def _prepare_label_semantic_anchor_inputs(self):
        answer_path = self._resolve_answer2label_path()
        if answer_path is None:
            raise ValueError(
                "Label semantic anchor needs --answer2label_path or "
                "both --data_root and --dataset_subdir."
            )
        if not answer_path.exists():
            raise FileNotFoundError(
                f"answer2label.txt not found for label semantic anchor: {answer_path}"
            )

        words = [None] * self.num_classes
        with answer_path.open('r', encoding='utf-8') as f:
            for line in f:
                line = line.rstrip('\n')
                if not line:
                    continue
                parts = line.split('\t')
                if len(parts) < 2:
                    continue
                answer, label_id = parts[0], int(parts[1])
                if 0 <= label_id < self.num_classes:
                    words[label_id] = answer

        missing = [idx for idx, word in enumerate(words) if word is None]
        if missing:
            raise ValueError(
                f"answer2label.txt missing {len(missing)} labels; "
                f"first missing label id: {missing[0]}"
            )

        spm_path = getattr(self.args, 'spm_model', None)
        if not spm_path or not Path(spm_path).exists():
            raise FileNotFoundError(
                f"BEiT3 sentencepiece model not found for label anchors: {spm_path}"
            )

        from dataloader.vqav2_dataset import get_beit3_tokenizer

        self.label_answer_words = words
        self.label_tokenizer = get_beit3_tokenizer(spm_path)
        logger.info(
            f"Loaded {len(words)} answer label anchors from {answer_path}"
        )

    @torch.no_grad()
    def _compute_label_semantic_anchors(self):
        if not self.use_label_semantic_anchor or self.proto_label_weight <= 0:
            return None
        if self.label_answer_words is None or self.label_tokenizer is None:
            self._prepare_label_semantic_anchor_inputs()

        was_training = self.model.training
        self.model.eval()
        anchors = []
        batch_size = 64
        try:
            for start in range(0, len(self.label_answer_words), batch_size):
                batch_words = self.label_answer_words[start:start + batch_size]
                encoded = self.label_tokenizer(
                    batch_words,
                    max_length=self.label_anchor_max_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='pt',
                )
                tokens = encoded['input_ids'].to(self.device)
                padding_mask = encoded['attention_mask'].eq(0).to(self.device)
                out = self.model.beit3(
                    textual_tokens=tokens,
                    text_padding_position=padding_mask,
                )
                anchors.append(out["encoder_out"][:, 0, :].float())
        finally:
            if was_training:
                self.model.train()

        return torch.cat(anchors, dim=0)

    def _refine_semantic_orthogonal_prototypes(self, valid_masks):
        """Refine class-mean prototypes with semantic and geometric anchors.

        The raw PmcmFL prototype is still the anchor. This optimizer only nudges
        it toward three properties: same-class cross-modal agreement, different
        classes being less entangled, and fusion prototypes agreeing with the
        current VQA answer classifier.
        """
        if self.proto_refine_steps <= 0:
            return

        raw = {
            ptype: self.global_prototypes[ptype].detach().float()
            for ptype in ('img', 'text', 'fusion')
        }
        label_anchors = self._compute_label_semantic_anchors()
        if not any(mask.sum() > 0 for mask in valid_masks.values()):
            return

        refined = {}
        for ptype in ('img', 'text', 'fusion'):
            init = raw[ptype]
            prev = self.semantic_prototype_cache.get(ptype)
            if prev is not None:
                prev = prev.to(self.device).float()
                init = torch.where(valid_masks[ptype].unsqueeze(1), init, prev)
            refined[ptype] = init.detach().clone().requires_grad_(True)

        optimizer = torch.optim.Adam(
            list(refined.values()),
            lr=self.proto_refine_lr,
        )

        head_params = list(getattr(self.model, 'head', nn.Module()).parameters())
        requires_grad = [p.requires_grad for p in head_params]
        for p in head_params:
            p.requires_grad_(False)

        last_loss = None
        last_parts = {}
        try:
            for _ in range(self.proto_refine_steps):
                optimizer.zero_grad()
                total_loss = raw['fusion'].new_tensor(0.0)
                parts = {}

                fit_terms = []
                for ptype in ('img', 'text', 'fusion'):
                    mask = valid_masks[ptype]
                    if mask.sum() > 0:
                        fit_terms.append(F.mse_loss(refined[ptype][mask], raw[ptype][mask]))
                if fit_terms and self.proto_fit_weight > 0:
                    parts['fit'] = torch.stack(fit_terms).mean()
                    total_loss = total_loss + self.proto_fit_weight * parts['fit']

                align_terms = []
                for a, b in (('img', 'text'), ('img', 'fusion'), ('text', 'fusion')):
                    mask = valid_masks[a] & valid_masks[b]
                    loss = self._cosine_alignment_loss(refined[a], refined[b], mask)
                    if loss is not None:
                        align_terms.append(loss)
                if align_terms and self.proto_align_weight > 0:
                    parts['align'] = torch.stack(align_terms).mean()
                    total_loss = total_loss + self.proto_align_weight * parts['align']

                orth_terms = []
                for ptype in ('img', 'text', 'fusion'):
                    loss = self._orthogonal_loss(refined[ptype], valid_masks[ptype])
                    if loss is not None:
                        orth_terms.append(loss)
                if orth_terms and self.proto_orth_weight > 0:
                    parts['orth'] = torch.stack(orth_terms).mean()
                    total_loss = total_loss + self.proto_orth_weight * parts['orth']

                if self.proto_answer_weight > 0 and hasattr(self.model, 'head'):
                    mask = valid_masks['fusion']
                    if mask.sum() > 0:
                        logits = self.model.head(refined['fusion'][mask])
                        targets = torch.arange(
                            raw['fusion'].size(0), device=self.device
                        )[mask]
                        parts['answer'] = F.cross_entropy(logits.float(), targets)
                        total_loss = total_loss + self.proto_answer_weight * parts['answer']

                if label_anchors is not None and self.proto_label_weight > 0:
                    mask = (
                        valid_masks['fusion']
                        & (label_anchors.abs().sum(dim=1) > 0)
                    )
                    if mask.sum() > 0:
                        parts['label'] = (
                            1.0 - F.cosine_similarity(
                                refined['fusion'][mask].float(),
                                label_anchors[mask].float(),
                                dim=-1,
                            )
                        ).mean()
                        total_loss = (
                            total_loss
                            + self.proto_label_weight * parts['label']
                        )

                if not parts:
                    break
                total_loss.backward()
                optimizer.step()
                last_loss = float(total_loss.detach().item())
                last_parts = {
                    key: float(value.detach().item())
                    for key, value in parts.items()
                }
        finally:
            for p, flag in zip(head_params, requires_grad):
                p.requires_grad_(flag)

        with torch.no_grad():
            for ptype in ('img', 'text', 'fusion'):
                mask = valid_masks[ptype].unsqueeze(1)
                out = refined[ptype].detach()
                prev = self.semantic_prototype_cache.get(ptype)
                if prev is not None:
                    prev = prev.to(self.device).float()
                    out = torch.where(mask, out, prev)
                    if self.proto_refine_ema > 0:
                        blended = (
                            self.proto_refine_ema * prev
                            + (1.0 - self.proto_refine_ema) * out
                        )
                        out = torch.where(mask, blended, out)
                else:
                    out = torch.where(mask, out, raw[ptype])

                self.global_prototypes[ptype] = out.to(
                    self.global_prototypes[ptype].dtype
                )
                self.semantic_prototype_cache[ptype] = (
                    self.global_prototypes[ptype].detach().clone()
                )

        if last_loss is not None:
            part_str = ", ".join(
                f"{key}={value:.4f}" for key, value in sorted(last_parts.items())
            )
            logger.info(
                f"Semantic prototype refinement: loss={last_loss:.4f} "
                f"({part_str})"
            )

    # ------------------------------------------------------------------
    # Prototype aggregation
    # ------------------------------------------------------------------

    def _client_proto_consistency(self, cproto, ptype, class_idx):
        """Cross-modal reliability for one client/class prototype."""
        pairs = {
            'img': [('img', 'text'), ('img', 'fusion')],
            'text': [('text', 'img'), ('text', 'fusion')],
            'fusion': [('fusion', 'img'), ('fusion', 'text')],
        }[ptype]
        scores = []
        for a_key, b_key in pairs:
            a = cproto[a_key][class_idx].to(self.device)
            b = cproto[b_key][class_idx].to(self.device)
            if a.abs().sum() == 0 or b.abs().sum() == 0:
                continue
            cos = F.cosine_similarity(
                a.float().unsqueeze(0), b.float().unsqueeze(0), dim=-1
            ).item()
            scores.append(max(0.0, min(1.0, 0.5 * (cos + 1.0))))
        if not scores:
            return 1.0
        return float(sum(scores) / len(scores))

    def _aggregate_multi_prototypes(self, client_protos_list):
        """Keep top-K client prototypes per class as a multi-prototype bank."""
        if not self.use_multi_proto_prior:
            return

        eps = 1e-6
        banks = {
            ptype: torch.zeros_like(self.global_prototypes[f'{ptype}_multi'])
            for ptype in ('img', 'text', 'fusion')
        }
        rel_banks = {
            ptype: torch.zeros_like(
                self.global_prototypes[f'{ptype}_multi_reliability']
            )
            for ptype in ('img', 'text', 'fusion')
        }

        num_classes = banks['img'].size(0)
        for class_idx in range(num_classes):
            candidates = []
            for cproto in client_protos_list:
                protos = {
                    ptype: cproto[ptype].to(self.device)
                    for ptype in ('img', 'text', 'fusion')
                }
                has_img = protos['img'][class_idx].abs().sum() > 0
                has_text = protos['text'][class_idx].abs().sum() > 0
                if not (has_img and has_text):
                    continue

                counts = {}
                compacts = {}
                for ptype in ('img', 'text', 'fusion'):
                    count_key = f'{ptype}_class_counts'
                    compact_key = f'{ptype}_compactness'
                    counts[ptype] = (
                        float(cproto[count_key][class_idx].item())
                        if count_key in cproto else 1.0
                    )
                    compacts[ptype] = (
                        float(cproto[compact_key][class_idx].item())
                        if compact_key in cproto else 1.0
                    )
                    compacts[ptype] = max(0.0, min(1.0, compacts[ptype]))

                base_count = min(counts['img'], counts['text'])
                if self.use_proto_reliability:
                    consistency = self._client_proto_consistency(
                        cproto, 'img', class_idx
                    )
                    compact = 0.5 * (compacts['img'] + compacts['text'])
                    reliability = (
                        np.log1p(max(base_count, 0.0)) * compact * consistency
                    )
                else:
                    reliability = max(base_count, 1.0)

                candidates.append((reliability, protos))

            if not candidates:
                continue

            candidates.sort(key=lambda item: item[0], reverse=True)
            for slot, (reliability, protos) in enumerate(
                candidates[:self.multi_proto_k]
            ):
                for ptype in ('img', 'text', 'fusion'):
                    value = protos[ptype][class_idx].detach()
                    if value.abs().sum() == 0:
                        continue
                    banks[ptype][class_idx, slot] = value.to(banks[ptype].dtype)
                    rel_banks[ptype][class_idx, slot] = max(
                        float(reliability), eps
                    )

        for ptype in ('img', 'text', 'fusion'):
            self.global_prototypes[f'{ptype}_multi'] = banks[ptype]
            self.global_prototypes[f'{ptype}_multi_reliability'] = rel_banks[ptype]

        valid = int(
            (self.global_prototypes['text_multi_reliability'] > 0).sum().item()
        )
        logger.info(
            f"Multi-prototype bank updated: k={self.multi_proto_k}, "
            f"text_valid_slots={valid}"
        )

    def aggregate_prototypes(
        self, client_protos_list, img_weights, text_weights, paired_weights
    ):
        """Aggregate prototypes with modality/class-specific sample counts.

        Args:
            client_protos_list: List of dicts with keys 'img', 'text', 'fusion'.
            img_weights: Fallback per-client image sample count.
            text_weights: Fallback per-client text sample count.
            paired_weights: Fallback per-client paired sample count.
        """
        weight_map = {
            'img': img_weights,
            'text': text_weights,
            'fusion': paired_weights,
        }

        observed_masks = {}
        for ptype in ['img', 'text', 'fusion']:
            weights = weight_map[ptype]
            num_classes = self.global_prototypes[ptype].size(0)
            dim = self.global_prototypes[ptype].size(1)
            aggregated = self.global_prototypes[ptype].detach().clone()
            observed = torch.zeros(
                num_classes, dtype=torch.bool, device=self.device
            )

            for c in range(num_classes):
                weighted_sum = torch.zeros(dim, device=self.device)
                weight_sum = 0.0

                for idx, cproto in enumerate(client_protos_list):
                    proto = cproto[ptype].to(self.device)
                    count_key = f'{ptype}_class_counts'
                    if count_key in cproto:
                        class_counts = cproto[count_key].to(self.device)
                        class_weight = float(class_counts[c].item())
                    else:
                        if proto[c].abs().sum() == 0:
                            continue
                        class_weight = float(weights[idx])
                    if class_weight <= 0 or proto[c].abs().sum() == 0:
                        continue

                    weighted_sum += class_weight * proto[c]
                    weight_sum += class_weight

                if weight_sum > 0:
                    aggregated[c] = weighted_sum / weight_sum
                    observed[c] = True

            self.global_prototypes[ptype] = aggregated
            observed_masks[ptype] = observed

        valid_masks = {
            ptype: self._prototype_valid_mask(self.global_prototypes[ptype])
            for ptype in ['img', 'text', 'fusion']
        }

        logger.info(
            "Prototype classes this round: "
            + ", ".join(
                f"{ptype}=observed:{int(observed_masks[ptype].sum().item())}"
                f"/persistent:{int(valid_masks[ptype].sum().item())}"
                for ptype in ('img', 'text', 'fusion')
            )
        )

        if self.use_semantic_orthogonal_prototypes:
            self._refine_semantic_orthogonal_prototypes(observed_masks)

        self._aggregate_multi_prototypes(client_protos_list)

        # Compute cross-modal correlation matrix M
        self._compute_correlation_matrix()

        # Keep the global model buffers in sync so best_model.pt contains the
        # same prototypes used by the next clients and by Table 3 inference.
        if hasattr(self.model, 'set_prototypes'):
            self.model.set_prototypes(self.global_prototypes)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def train(self, dataloader_dict):
        """Run federated training for all Table 1 methods."""
        args = self.args
        comm_rounds = getattr(args, 'communication_rounds', 30)
        local_epochs = getattr(args, 'local_epochs', 3)
        selected_clients = getattr(args, 'selected_client_nums', 5)
        modal_missing = getattr(args, 'modal_missing', False)

        logger.info(f"=== {self.method.upper()} BEiT3 Training ===")
        logger.info(f"  Aggregation: {self.agg}, Missing: {self.missing}")
        logger.info(f"  Clients: {len(self.client_ids)}, Selected: {selected_clients}")
        logger.info(f"  Rounds: {comm_rounds}, Local epochs: {local_epochs}")
        logger.info(f"  Modal missing: {modal_missing}, Contrastive: {self.use_contrastive}")
        logger.info(f"  HKD loss: {self.use_hkd_loss} (alpha={self.kd_alpha}), FA loss: {self.use_fa} (weight={self.fa_weight})")
        if self.a1_staged:
            planned = (
                self.a1_stage1_rounds
                + self.a1_stage2_rounds
                + self.a1_stage3_rounds
            )
            if planned != comm_rounds:
                logger.warning(
                    'A1 stage lengths (%d) do not equal communication_rounds (%d); '
                    'rounds outside the planned boundary use the final joint phase.',
                    planned, comm_rounds,
                )

        for round_idx in range(comm_rounds):
            afs_phase = self._afs_phase(round_idx) if self.afs_alternating else None
            a1_phase = self._a1_phase(round_idx) if self.a1_staged else None
            if afs_phase is not None:
                logger.info('AFS round phase: round=%d phase=%s', round_idx, afs_phase)
            if a1_phase is not None:
                logger.info('A1 round phase: round=%d phase=%s', round_idx, a1_phase)
            selected = random.sample(
                self.client_ids,
                min(selected_clients, len(self.client_ids))
            )

            local_sd_list = []
            client_weights_list = []
            client_generator_weights = {'i2t': [], 't2i': []}
            client_protos_list = []
            client_has_vl_list = []  # Track which clients have vl data
            round_loss_sums = {}
            round_loss_counts = {}

            fusion_proto = self.global_prototypes.get('fusion')
            prototype_ready = bool(
                fusion_proto is not None
                and fusion_proto.detach().abs().sum().item() > 0
                and round_idx >= self.regularization_start_round
            )
            diffusion_training_enabled = self.missing == 'diffusion'
            diffusion_inference_enabled = bool(
                getattr(self.model, 'use_diffusion', False)
            )
            i2t_enabled = (
                diffusion_training_enabled
                and self.diffusion_direction in ('both', 'i2t')
                and hasattr(self.model, 'img_to_text_diff')
            )
            t2i_enabled = (
                diffusion_training_enabled
                and not self.generator_only_adapt
                and self.diffusion_direction in ('both', 't2i')
                and hasattr(self.model, 'text_to_img_diff')
            )
            guided_i2t_active = (
                self.use_missing_guided_generation
                and i2t_enabled
                and diffusion_inference_enabled
                and prototype_ready
            )
            guided_t2i_active = (
                self.use_missing_guided_generation
                and t2i_enabled
                and diffusion_inference_enabled
                and prototype_ready
            )

            def collect_mode_stats(stats):
                for key, value in stats['sums'].items():
                    round_loss_sums[key] = round_loss_sums.get(key, 0.0) + value
                for key, value in stats['counts'].items():
                    round_loss_counts[key] = round_loss_counts.get(key, 0) + value

            for ci, client_id in enumerate(selected):
                logger.info(
                    f"  Round {round_idx}: training {client_id} "
                    f"({ci+1}/{len(selected)})"
                )

                # Fresh local model
                local_model = copy.deepcopy(self.model)
                local_model.to(self.device)
                local_model.current_round = int(round_idx)

                # Load global prototypes (PmmFL/PmcmFL/Diffusion)
                if self.use_prototypes and round_idx >= self.regularization_start_round:
                    local_model.set_prototypes(self.global_prototypes)

                # For diffusion mode: always load fusion prototypes
                if self.missing == 'diffusion' and round_idx >= self.regularization_start_round:
                    local_model.fusion_prototype.copy_(
                        self.global_prototypes['fusion']
                    )

                client_loaders = dataloader_dict.get(client_id, {})

                # Prepare loaders and counts
                vl_loader = client_loaders.get('img-text')
                n_img_text = len(vl_loader.dataset) if vl_loader else 0

                if self.generator_only_adapt and not vl_loader:
                    logger.info(
                        f"    skipping {client_id}: no paired vl data for "
                        "generator adaptation"
                    )
                    del local_model
                    torch.cuda.empty_cache()
                    continue

                n_img_only = 0
                n_text_only = 0
                mode_loaders = {}
                if vl_loader:
                    mode_loaders['vl'] = vl_loader
                if (modal_missing and self.missing != 'ignore'
                        and not self.generator_only_adapt):
                    if client_loaders.get('img-only'):
                        mode_loaders['v'] = client_loaders['img-only']
                        n_img_only = len(client_loaders['img-only'].dataset)
                    if client_loaders.get('text-only'):
                        mode_loaders['l'] = client_loaders['text-only']
                        n_text_only = len(client_loaders['text-only'].dataset)

                # Recovery rounds are deliberately paired-only: the diffusion
                # target is observed and the VQA task head is frozen. Task
                # rounds use the normal interleaved vl/v/l schedule.
                if self.a1_staged and a1_phase == 'recovery':
                    mode_loaders = {'vl': vl_loader} if vl_loader else {}
                elif self.afs_alternating and afs_phase == 'recovery':
                    mode_loaders = {'vl': vl_loader} if vl_loader else {}

                if mode_loaders:
                    logger.info(
                        f"    modes: vl={n_img_text}, v={n_img_only}, "
                        f"l={n_text_only}, epochs={local_epochs}"
                    )

                client_training_state = (
                    {} if (
                        self.reuse_client_optimizer_scaler
                        and not self.afs_alternating
                        and not self.a1_staged
                    ) else None
                )

                # Match the official local schedule: paired training first in
                # every epoch, then randomize the two unimodal mode orders.
                for local_epoch in range(local_epochs):
                    epoch_modes = []
                    if 'vl' in mode_loaders:
                        epoch_modes.append('vl')

                    unimodal_modes = [
                        mode for mode in ('v', 'l')
                        if mode in mode_loaders
                    ]
                    if len(unimodal_modes) == 2:
                        if not np.random.binomial(n=1, p=0.5):
                            unimodal_modes.reverse()
                    epoch_modes.extend(unimodal_modes)

                    logger.info(
                        f"    local epoch {local_epoch + 1}/"
                        f"{local_epochs} order: "
                        f"{' -> '.join(epoch_modes)}"
                    )
                    for mode in epoch_modes:
                        mode_stats = self._train_client_mode(
                            local_model,
                            mode_loaders[mode],
                            mode,
                            1,
                            round_idx,
                            client_id,
                            epoch_offset=local_epoch,
                            training_state=client_training_state,
                            disable_diffusion_aux=(
                                (self.afs_alternating and afs_phase == 'task')
                                or (self.a1_staged and a1_phase == 'vqa')
                            ),
                        )
                        collect_mode_stats(mode_stats)

                    if self.vl_replay_fraction > 0 and vl_loader:
                        replay_batches = max(
                            1,
                            math.ceil(
                                len(vl_loader) * self.vl_replay_fraction
                            ),
                        )
                        logger.info(
                            '    paired vl replay: '
                            f'{replay_batches}/{len(vl_loader)} batches, '
                            'diffusion_aux=False'
                        )
                        replay_stats = self._train_client_mode(
                            local_model,
                            vl_loader,
                            'vl',
                            1,
                            round_idx,
                            client_id,
                            epoch_offset=local_epoch,
                            training_state=client_training_state,
                            max_batches=replay_batches,
                            disable_diffusion_aux=True,
                        )
                        collect_mode_stats(replay_stats)

                if client_training_state is not None:
                    logger.info(
                        '    optimizer/scaler reuse audit: '
                        f"calls={client_training_state.get('calls', 0)}, "
                        'optimizer_creations='
                        f"{client_training_state.get('optimizer_creations', 0)}, "
                        'scaler_creations='
                        f"{client_training_state.get('scaler_creations', 0)}, "
                        'final_amp_scale='
                        f"{client_training_state['scaler'].scale:.1f}"
                    )

                # Compute prototypes on ALL data (PmmFL/PmcmFL)
                if (self.use_prototypes
                        and round_idx >= self.regularization_start_round
                        and not self.generator_only_adapt):
                    torch.cuda.empty_cache()  # Free training memory before inference
                    gc.collect()  # Force GC to free optimizer states
                    local_protos = self._compute_all_prototypes(
                        local_model, client_loaders
                    )
                    client_protos_list.append(local_protos)

                # Collect update (move to CPU to save GPU memory)
                local_sd_list.append(
                    {k: v.cpu() for k, v in local_model.state_dict().items()}
                )
                n_total = (
                    n_img_text if self.generator_only_adapt
                    else n_img_text + n_img_only + n_text_only
                )
                client_weights_list.append(max(n_total, 1))

                i2t_weight = n_img_text if i2t_enabled else 0
                t2i_weight = n_img_text if t2i_enabled else 0
                if self.afs_alternating and afs_phase == 'task':
                    i2t_weight = 0
                    t2i_weight = 0
                if self.a1_staged and a1_phase == 'vqa':
                    i2t_weight = 0
                    t2i_weight = 0
                if guided_i2t_active and not (
                        (self.afs_alternating and afs_phase == 'task')
                        or (self.a1_staged and a1_phase == 'vqa')):
                    i2t_weight += n_img_only
                if guided_t2i_active and not (
                        (self.afs_alternating and afs_phase == 'task')
                        or (self.a1_staged and a1_phase == 'vqa')):
                    t2i_weight += n_text_only
                client_generator_weights['i2t'].append(i2t_weight)
                client_generator_weights['t2i'].append(t2i_weight)

                # Track whether client has vl data for FedIoT
                client_has_vl_list.append(n_img_text > 0)

                del local_model
                torch.cuda.empty_cache()

            if round_loss_sums:
                self._log_loss_metrics(
                    'round',
                    {'round': round_idx},
                    self._average_loss_metrics(
                        round_loss_sums, round_loss_counts
                    ),
                )

            # Aggregation
            if local_sd_list and sum(client_weights_list) > 0:
                if i2t_enabled or t2i_enabled:
                    logger.info(
                        "Generator aggregation exposure: "
                        f"i2t_clients={sum(w > 0 for w in client_generator_weights['i2t'])}, "
                        f"i2t_samples={sum(client_generator_weights['i2t'])}, "
                        f"t2i_clients={sum(w > 0 for w in client_generator_weights['t2i'])}, "
                        f"t2i_samples={sum(client_generator_weights['t2i'])}, "
                        f"guided_i2t={guided_i2t_active}, "
                        f"guided_t2i={guided_t2i_active}"
                    )
                if self.agg == 'fediot':
                    # FedIoT: 100x weight for clients with vl data
                    client_data_types = [
                        'vl' if has_vl else 'unimodal'
                        for has_vl in client_has_vl_list
                    ]
                    self._aggregate_fediot(
                        local_sd_list,
                        client_weights_list,
                        client_data_types,
                        generator_weights=client_generator_weights,
                    )
                else:
                    # fedavg, fedprox, fedhkd, fedpac all use FedAvg aggregation
                    self._average_weights(
                        local_sd_list,
                        client_weights_list,
                        generator_weights=client_generator_weights,
                    )

            # Prototype aggregation (type-specific weights per Paper Eq 1-3)
            if (self.use_prototypes
                    and round_idx >= self.regularization_start_round
                    and client_protos_list
                    and not self.generator_only_adapt):
                self.aggregate_prototypes(
                    client_protos_list,
                    img_weights=[p['n_img'] for p in client_protos_list],
                    text_weights=[p['n_text'] for p in client_protos_list],
                    paired_weights=[p['n_paired'] for p in client_protos_list],
                )

            # Server-side EMA of the aggregated global model: smooths the
            # round-to-round oscillation of 5-client FedAvg. The EMA weights
            # are what gets evaluated, checkpointed, and broadcast.
            if self.server_ema_beta > 0 and (
                local_sd_list and sum(client_weights_list) > 0
            ):
                self._apply_server_ema()

            # Keep the global model's guidance schedule synchronized for
            # validation, checkpointing, and the next round's local copies.
            self.model.current_round = int(round_idx)

            # Evaluation
            val_loader = dataloader_dict.get('val')
            if val_loader and (
                round_idx % getattr(args, 'test_frequency', 1) == 0
                or round_idx == comm_rounds - 1
            ):
                score = self._evaluate(
                    val_loader, mode=self.checkpoint_metric_mode
                )
                self.round_scores.append((round_idx, score))
                logger.info(
                    f"Round {round_idx}: val VQAScore"
                    f"[{self.checkpoint_metric_mode}] = {score:.4f}"
                )
                if score > self.best_score:
                    self.best_score = score
                    self.best_round = round_idx
                    self._save_best_model()
                if self.save_best_vl_v or self.a1_staged:
                    for metric_mode in ('vl', 'v'):
                        metric_score = (
                            score
                            if metric_mode == self.checkpoint_metric_mode
                            else self._evaluate(val_loader, mode=metric_mode)
                        )
                        if metric_score > self.best_scores[metric_mode]:
                            self.best_scores[metric_mode] = metric_score
                            self.best_rounds[metric_mode] = round_idx
                            self._save_best_model(
                                filename=f'best_{metric_mode}_model.pt'
                            )
                        logger.info(
                            'Round %d: checkpoint metric[%s] = %.4f',
                            round_idx, metric_mode, metric_score,
                        )

        # Final result: optimal accuracy in last 10 rounds
        last_n = 10
        if self.round_scores:
            last_scores = self.round_scores[-last_n:]
            self.final_score = max(s for _, s in last_scores)
            self.final_round = max(
                r for r, s in last_scores if s == self.final_score
            )
            logger.info(
                f"Final result (best of last {len(last_scores)} rounds): "
                f"{self.final_score:.4f} at round {self.final_round}"
            )

    # ------------------------------------------------------------------
    # Client training
    # ------------------------------------------------------------------

    def _afs_phase(self, round_idx):
        """Return the FedDISC-style phase for a communication round."""
        if int(round_idx) < self.regularization_start_round:
            return 'task'
        cycle = self.afs_recovery_rounds + self.afs_task_rounds
        return (
            'recovery'
            if (int(round_idx) - self.regularization_start_round) % cycle
            < self.afs_recovery_rounds
            else 'task'
        )

    def _a1_phase(self, round_idx):
        """Return the explicit three-stage A1 phase for a round."""
        round_idx = int(round_idx)
        stage1_end = self.a1_stage1_rounds
        stage2_end = stage1_end + self.a1_stage2_rounds
        if round_idx < stage1_end:
            return 'recovery'
        if round_idx < stage2_end:
            return 'vqa'
        return 'joint'

    def _configure_a1_trainable(self, model, phase):
        """Configure the trainable modules for one A1 phase."""
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        if phase == 'recovery':
            # Stage 1 trains only image-to-text recovery and its explicit
            # question projection. BEiT3, fusion, head and inverse generator
            # are frozen.
            prefixes = ('img_to_text_diff.',)
            for name, parameter in model.named_parameters():
                if name.startswith(prefixes):
                    parameter.requires_grad_(True)
        elif phase == 'vqa':
            # Stage 2 freezes recovery and trains the VQA representation/head.
            for name, parameter in model.named_parameters():
                if not name.startswith(('img_to_text_diff.', 'text_to_img_diff.')):
                    parameter.requires_grad_(True)
        elif phase == 'joint':
            for parameter in model.parameters():
                parameter.requires_grad_(True)
            if self.diffusion_direction == 'i2t':
                for parameter in model.text_to_img_diff.parameters():
                    parameter.requires_grad_(False)
            elif self.diffusion_direction == 't2i':
                for parameter in model.img_to_text_diff.parameters():
                    parameter.requires_grad_(False)
        else:
            raise ValueError(f'Unknown A1 phase: {phase}')

        if phase not in self._afs_trainable_logged:
            trainable = [
                name for name, parameter in model.named_parameters()
                if parameter.requires_grad
            ]
            logger.info(
                'A1 trainable audit: phase=%s tensors=%d sample=%s',
                phase, len(trainable), trainable[:8],
            )
            self._afs_trainable_logged.add(phase)

    def _mask_a1_question(self, language_tokens, padding_mask):
        """Randomly mask question tokens used as the A1 condition."""
        if not self.a1_question_condition:
            return language_tokens
        prob = float(self.a1_text_mask_prob)
        if prob <= 0:
            return language_tokens
        masked = language_tokens.clone()
        valid = ~padding_mask.bool()
        # Keep the special BOS/EOS/PAD ids intact when they are present.
        special = (masked == 0) | (masked == 1) | (masked == 2)
        draw = torch.rand(
            masked.shape, device=masked.device, dtype=torch.float32
        ) < prob
        mask = valid & ~special & draw
        masked[mask] = self.a1_mask_token_id
        return masked

    def _configure_afs_trainable(self, model, phase):
        """Freeze one side of the recovery/task optimization schedule."""
        if phase == 'recovery':
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            trainable_prefixes = []
            if self.diffusion_direction in ('both', 'i2t') and hasattr(
                    model, 'img_to_text_diff'):
                trainable_prefixes.append('img_to_text_diff.')
            if self.diffusion_direction in ('both', 't2i') and hasattr(
                    model, 'text_to_img_diff'):
                trainable_prefixes.append('text_to_img_diff.')
            for name, parameter in model.named_parameters():
                if any(name.startswith(prefix) for prefix in trainable_prefixes):
                    parameter.requires_grad_(True)
        elif phase == 'task':
            for parameter in model.parameters():
                parameter.requires_grad_(True)
            for module_name in ('img_to_text_diff', 'text_to_img_diff'):
                module = getattr(model, module_name, None)
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad_(False)
        else:
            raise ValueError(f'Unknown AFS phase: {phase}')

        if phase not in self._afs_trainable_logged:
            trainable = [
                name for name, parameter in model.named_parameters()
                if parameter.requires_grad
            ]
            logger.info(
                'AFS trainable audit: phase=%s tensors=%d sample=%s',
                phase, len(trainable), trainable[:5],
            )
            self._afs_trainable_logged.add(phase)

    def _get_client_optimizer_scaler(
        self, model, mode, training_state=None, lr_mult=1.0,
    ):
        """Return optimizer/scaler for one local mode call.

        When ``training_state`` is provided, the same AdamW and GradScaler
        instances are reused for the selected client's complete interleaved
        schedule. Mode-specific LR multipliers are applied without discarding
        Adam moments.
        """
        mode_lr_mult = (1.0 if mode == 'vl' else self.unimodal_lr_mult)
        mode_lr_mult *= float(lr_mult)
        optimizer = None
        scaler = None
        if training_state is not None:
            optimizer = training_state.get('optimizer')
            scaler = training_state.get('scaler')
            training_state['calls'] = training_state.get('calls', 0) + 1

        if optimizer is None:
            optimizer = create_optimizer(
                self.args, model,
                base_lr=getattr(self.args, 'lr', 3e-5) * mode_lr_mult,
                weight_decay=getattr(self.args, 'weight_decay', 1e-4),
                generator_lr_mult=getattr(
                    self.args, 'generator_lr_mult', 1.0
                ),
                head_lr_mult=getattr(self.args, 'head_lr_mult', 1.0),
            )
            if training_state is not None:
                for group in optimizer.param_groups:
                    group['_client_base_lr'] = (
                        float(group['lr']) / mode_lr_mult
                    )
                training_state['optimizer'] = optimizer
                training_state['optimizer_creations'] = (
                    training_state.get('optimizer_creations', 0) + 1
                )
        elif training_state is not None:
            for group in optimizer.param_groups:
                group['lr'] = (
                    float(group['_client_base_lr']) * mode_lr_mult
                )

        if scaler is None:
            scaler = NativeScalerWithGradNormCount(
                init_scale=self.amp_init_scale,
                growth_interval=self.amp_growth_interval,
            )
            if training_state is not None:
                training_state['scaler'] = scaler
                training_state['scaler_creations'] = (
                    training_state.get('scaler_creations', 0) + 1
                )

        return optimizer, scaler

    def _train_client_mode(
        self, model, dataloader, mode, local_epochs, round_idx,
        client_id='unknown', epoch_offset=0, training_state=None,
        max_batches=None, disable_diffusion_aux=False,
    ):
        """Train a client model in a specific mode.

        Loss components (mutually exclusive where noted):
        - CE loss: always applied
        - FedProx proximal term: when agg=='fedprox'
        - HKD loss (kd_alpha=0.05): when use_hkd_loss is True
        - Contrastive loss (gamma): when use_contrastive is True
          (PmcmFL uses this; PmmFL+FA and PmmFL+HKD do NOT)
        - FA loss (fa_weight=1.0): when use_fa is True and prototypes available
          (PmmFL+FA uses this instead of contrastive)
        - Recovery loss: when use_recovery is True
        """
        args = self.args
        model.set_mode(mode)
        a1_phase = self._a1_phase(round_idx) if self.a1_staged else None
        if self.a1_staged:
            self._configure_a1_trainable(model, a1_phase)
            if a1_phase == 'recovery':
                model.eval()
                model.img_to_text_diff.train()
            else:
                model.train()
        elif self.generator_only_adapt:
            if mode != 'vl':
                raise ValueError(
                    'generator_only_adapt only supports paired vl training'
                )
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            if not hasattr(model, 'img_to_text_diff'):
                raise AttributeError(
                    'generator_only_adapt requires img_to_text_diff'
                )
            for parameter in model.img_to_text_diff.parameters():
                parameter.requires_grad_(True)
            trainable = [
                name for name, parameter in model.named_parameters()
                if parameter.requires_grad
            ]
            unexpected = [
                name for name in trainable
                if not name.startswith('img_to_text_diff.')
            ]
            if unexpected:
                raise RuntimeError(
                    'generator_only_adapt left unexpected trainable '
                    f'parameters: {unexpected[:5]}'
                )
            if not trainable:
                raise RuntimeError(
                    'generator_only_adapt found no trainable i2t parameters'
                )
            if not self._generator_adapt_trainable_logged:
                trainable_count = sum(
                    parameter.numel()
                    for parameter in model.img_to_text_diff.parameters()
                    if parameter.requires_grad
                )
                logger.info(
                    'Generator-only trainable audit: '
                    f'tensors={len(trainable)}, params={trainable_count}'
                )
                self._generator_adapt_trainable_logged = True
            model.eval()
            model.img_to_text_diff.train()
        elif self.afs_alternating:
            self._configure_afs_trainable(model, self._afs_phase(round_idx))
            model.train()
        else:
            model.train()

        joint_lr_mult = self.a1_joint_lr_mult
        if (
            self.a1_staged
            and a1_phase == 'joint'
            and self.a1_joint_lr_decay > 0
        ):
            joint_start = self.a1_stage1_rounds + self.a1_stage2_rounds
            joint_total = max(
                int(getattr(args, 'communication_rounds', 30)) - joint_start,
                1,
            )
            progress = min(
                max(round_idx - joint_start, 0) / max(joint_total - 1, 1),
                1.0,
            )
            joint_lr_mult = self.a1_joint_lr_mult * (
                self.a1_joint_lr_decay
                + (1.0 - self.a1_joint_lr_decay)
                * 0.5
                * (1.0 + math.cos(math.pi * progress))
            )
        optimizer, scaler = self._get_client_optimizer_scaler(
            model,
            mode,
            training_state=training_state,
            lr_mult=(
                joint_lr_mult
                if self.a1_staged and a1_phase == 'joint'
                else 1.0
            ),
        )
        # Clear gradients left by the previous mode before collecting
        # mode-specific gradient diagnostics. Optimizer moments remain intact
        # when client-level lifecycle reuse is enabled.
        optimizer.zero_grad(set_to_none=True)

        accum_steps = getattr(args, 'accum_steps', 3)
        mode_sums = {}
        mode_counts = {}
        optimizer_step = 0
        effective_num_batches = len(dataloader)
        if max_batches is not None:
            effective_num_batches = min(
                effective_num_batches, max(1, int(max_batches))
            )
        log_mode = 'vl_replay' if disable_diffusion_aux else mode

        for local_epoch in range(local_epochs):
            epoch = epoch_offset + local_epoch
            epoch_sums = {}
            epoch_counts = {}
            window_sums = {}
            window_counts = {}
            last_window_step = 0

            for it, (image, lang_tokens, pad_mask, labels) in enumerate(
                dataloader
            ):
                if it >= effective_num_batches:
                    break
                image = image.to(self.device, non_blocking=True)
                lang_tokens = lang_tokens.to(self.device, non_blocking=True)
                pad_mask = pad_mask.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                # Paired questions are randomly masked before becoming the
                # explicit diffusion condition. For v-mode loaders the same
                # masked tokens are passed into the wrapper; the wrapper keeps
                # them out of ordinary VQA fusion and uses them only for i2t.
                question_tokens = self._mask_a1_question(
                    lang_tokens, pad_mask
                ) if self.a1_staged else lang_tokens
                model_language_tokens = (
                    question_tokens if mode == 'v' else lang_tokens
                )

                with torch.cuda.amp.autocast():
                    loss_metrics = {}
                    result = model(
                        image,
                        model_language_tokens,
                        pad_mask,
                        labels=labels,
                    )
                    logits = result['logits']

                    # Task loss: BCEWithLogitsLoss * num_classes (official)
                    ce_loss = self.criterion(
                        logits.float(), labels.float()
                    ) * self.num_classes

                    total_loss = ce_loss
                    loss_metrics['task'] = ce_loss

                    # Matched-prior classifier loss (A1 matched-prior variant):
                    # task-supervised BCE from image rep to answer classes.
                    match_logits = result.get('match_logits_img')
                    if match_logits is not None and self.lambda_match > 0:
                        match_loss = self.criterion(
                            match_logits.float(), labels.float()
                        ) * self.num_classes
                        match_weighted = self.lambda_match * match_loss
                        total_loss = total_loss + match_weighted
                        loss_metrics['match'] = match_loss
                        loss_metrics['match_weighted'] = match_weighted

                    # FedProx: proximal regularization
                    if self.agg == 'fedprox':
                        prox_term = 0.0
                        for p_local, p_global in zip(
                            model.parameters(), self.model.parameters()
                        ):
                            prox_term += ((p_local - p_global) ** 2).sum()
                        prox_weighted = (self.mu / 2) * prox_term
                        total_loss = total_loss + prox_weighted
                        loss_metrics['fedprox'] = prox_term
                        loss_metrics['fedprox_weighted'] = prox_weighted

                    # HKD loss: hyper knowledge distillation
                    # Used by FedHKD+Mask and PmmFL+HKD (instead of contrastive)
                    if self.use_hkd_loss:
                        with torch.no_grad():
                            server_result = self.model(
                                image, lang_tokens, pad_mask
                            )
                            server_logits = server_result['logits']
                        T = self.kd_temperature
                        kd_loss = F.kl_div(
                            F.log_softmax(logits / T, dim=1),
                            F.softmax(server_logits / T, dim=1),
                            reduction='batchmean',
                        ) * (T * T)
                        hkd_weighted = self.kd_alpha * kd_loss
                        total_loss = total_loss + hkd_weighted
                        loss_metrics['hkd'] = kd_loss
                        loss_metrics['hkd_weighted'] = hkd_weighted

                    # Contrastive loss (PmcmFL only)
                    # Official weights: v=1e-8, l=1e-8, f=0.01
                    if self.use_contrastive:
                        # Image contrastive: applied when mode vl or v
                        if mode in ('vl', 'v') and result.get('clip_loss_img') is not None:
                            clip_img = result['clip_loss_img']
                            clip_img_weighted = self.v_loss_weight * clip_img
                            total_loss = total_loss + clip_img_weighted
                            loss_metrics['clip_img'] = clip_img
                            loss_metrics['clip_img_weighted'] = clip_img_weighted
                        # Text contrastive: applied when mode vl or l
                        if mode in ('vl', 'l') and result.get('clip_loss_text') is not None:
                            clip_text = result['clip_loss_text']
                            clip_text_weighted = self.l_loss_weight * clip_text
                            total_loss = total_loss + clip_text_weighted
                            loss_metrics['clip_text'] = clip_text
                            loss_metrics['clip_text_weighted'] = clip_text_weighted
                        # Fusion contrastive: always applied
                        # Paper: L = L_task + γ * L^f_contr (γ == f_loss_weight)
                        # Use f_loss_weight so --f_loss_weight is the live knob;
                        # gamma is kept as the legacy alias (same value).
                        clip_fusion = result.get(
                            'clip_loss_fusion',
                            torch.tensor(0.0, device=self.device)
                        )
                        clip_fusion_weighted = self.f_loss_weight * clip_fusion
                        total_loss = total_loss + clip_fusion_weighted
                        loss_metrics['clip_fusion'] = clip_fusion
                        loss_metrics['clip_fusion_weighted'] = clip_fusion_weighted

                    # Feature Alignment loss (FA)
                    # Used by FedPAC+Mask and PmmFL+FA (replaces contrastive)
                    if self.use_fa and mode == 'vl' and self.use_prototypes:
                        hard_labels = labels.argmax(dim=1)
                        fa_loss = F.mse_loss(
                            result['fusion_rep'],
                            model.fusion_prototype[hard_labels]
                        )
                        fa_weighted = self.fa_weight * fa_loss
                        total_loss = total_loss + fa_weighted
                        loss_metrics['fa'] = fa_loss
                        loss_metrics['fa_weighted'] = fa_weighted

                    # Recovery auxiliary loss (FedMultimodal + RM)
                    if (self.use_recovery
                            and mode == 'vl'
                            and hasattr(model, 'recovery')):
                        recovery_module = model.recovery
                        if (result['img_rep'] is not None
                                and result['text_rep'] is not None):
                            rec_loss = recovery_module.recovery_loss(
                                result['img_rep'], result['text_rep']
                            )
                            recovery_weighted = 0.1 * rec_loss
                            total_loss = total_loss + recovery_weighted
                            loss_metrics['recovery'] = rec_loss
                            loss_metrics['recovery_weighted'] = recovery_weighted

                    # Diffusion + cycle consistency loss (pmcmfl_diffusion)
                    if (self.missing == 'diffusion'
                            and mode == 'vl'
                            and not disable_diffusion_aux
                            and hasattr(model, 'diffusion_losses')
                            and result['img_rep'] is not None
                            and result['text_rep'] is not None):
                        diff_img_rep = result['img_rep']
                        diff_text_rep = result['text_rep']
                        if self.diffusion_unimodal_features:
                            if self.diffusion_detach_features:
                                with torch.no_grad():
                                    diff_img_rep = model.encode_image_only(
                                        image
                                    )
                                    diff_text_rep = model.encode_text_only(
                                        lang_tokens, pad_mask
                                    )
                            else:
                                diff_img_rep = model.encode_image_only(image)
                                diff_text_rep = model.encode_text_only(
                                    lang_tokens, pad_mask
                                )
                        if self.diffusion_detach_features:
                            diff_img_rep = diff_img_rep.detach()
                            diff_text_rep = diff_text_rep.detach()

                        # Keep DDPM loss/sampling in FP32 while the BEiT3 task
                        # forward remains under AMP. This targets the
                        # recurrent NaN/Inf generator gradients seen in the
                        # condition-forced diagnostic.
                        with torch.cuda.amp.autocast(enabled=False):
                            diffusion_out = model.diffusion_losses(
                                diff_img_rep.float(),
                                diff_text_rep.float(),
                                labels,
                                round_idx=round_idx,
                                question_condition=(
                                    model.encode_text_only(
                                        question_tokens, pad_mask
                                    ).float()
                                    if self.a1_staged
                                    and self.a1_question_condition
                                    else None
                                ),
                            )
                        if isinstance(diffusion_out, dict):
                            diff_loss = diffusion_out.get('diff_loss', 0.0)
                            cycle_loss = diffusion_out.get('cycle_loss', 0.0)
                            gen_answer_loss = diffusion_out.get(
                                'gen_answer_loss', 0.0
                            )
                            intent_loss = diffusion_out.get('intent_loss', 0.0)
                            intent_align_loss = diffusion_out.get(
                                'intent_align_loss', 0.0
                            )
                            disc_loss = diffusion_out.get('disc_loss', 0.0)
                            diffusion_metric_names = {
                                'diff_noise_loss': 'diff_noise',
                                'diff_noise_i2t_loss': 'diff_noise_i2t',
                                'diff_noise_t2i_loss': 'diff_noise_t2i',
                                'diff_condition_contrast_loss': (
                                    'diff_condition_contrast'
                                ),
                                'diff_condition_contrast_i2t_loss': (
                                    'diff_condition_contrast_i2t'
                                ),
                                'diff_condition_contrast_t2i_loss': (
                                    'diff_condition_contrast_t2i'
                                ),
                                'diff_condition_recon_loss': (
                                    'diff_condition_recon'
                                ),
                                'diff_condition_recon_i2t_loss': (
                                    'diff_condition_recon_i2t'
                                ),
                                'diff_condition_recon_t2i_loss': (
                                    'diff_condition_recon_t2i'
                                ),
                                'anchor_loss': 'anchor',
                                'anchor_text_loss': 'anchor_text',
                                'anchor_img_loss': 'anchor_img',
                                'cycle_img_loss': 'cycle_img',
                                'cycle_text_loss': 'cycle_text',
                                'cycle_img_raw_loss': 'cycle_img_raw',
                                'cycle_ramp': 'cycle_ramp',
                                'asym_inverse_diff_loss': (
                                    'asym_inverse_diff'
                                ),
                                'gen_answer_i2t_loss': 'gen_answer_i2t',
                                'gen_answer_t2i_loss': 'gen_answer_t2i',
                                'disc_kd_loss': 'disc_kd',
                                'disc_kd_i2t_loss': 'disc_kd_i2t',
                                'disc_kd_t2i_loss': 'disc_kd_t2i',
                                'text_match_loss': 'text_match',
                                'text_match_text_loss': 'text_match_text',
                                'text_match_img_loss': 'text_match_img',
                            }
                            for source, target in diffusion_metric_names.items():
                                loss_metrics[target] = diffusion_out.get(
                                    source, 0.0
                                )
                        else:
                            if len(diffusion_out) == 2:
                                diff_loss, cycle_loss = diffusion_out
                                gen_answer_loss = torch.tensor(
                                    0.0, device=self.device
                                )
                                intent_loss = torch.tensor(
                                    0.0, device=self.device
                                )
                                intent_align_loss = torch.tensor(
                                    0.0, device=self.device
                                )
                                disc_loss = torch.tensor(
                                    0.0, device=self.device
                                )
                            elif len(diffusion_out) == 4:
                                (
                                    diff_loss, cycle_loss,
                                    gen_answer_loss, intent_loss,
                                ) = diffusion_out
                                intent_align_loss = torch.tensor(
                                    0.0, device=self.device
                                )
                                disc_loss = torch.tensor(
                                    0.0, device=self.device
                                )
                            elif len(diffusion_out) == 5:
                                (
                                    diff_loss, cycle_loss,
                                    gen_answer_loss, intent_loss,
                                    intent_align_loss,
                                ) = diffusion_out
                                disc_loss = torch.tensor(
                                    0.0, device=self.device
                                )
                            else:
                                (
                                    diff_loss, cycle_loss,
                                    gen_answer_loss, intent_loss,
                                    intent_align_loss,
                                    disc_loss,
                                ) = diffusion_out
                        diff_weighted = self.diff_weight * diff_loss
                        cycle_weighted = self.cycle_weight * cycle_loss
                        gen_answer_weighted = (
                            self.lambda_gen_answer * gen_answer_loss
                        )
                        intent_weighted = self.lambda_intent * intent_loss
                        intent_align_weighted = (
                            self.lambda_intent_align * intent_align_loss
                        )
                        total_loss = total_loss + diff_weighted
                        total_loss = total_loss + cycle_weighted
                        total_loss = total_loss + gen_answer_weighted
                        total_loss = total_loss + intent_weighted
                        total_loss = total_loss + intent_align_weighted
                        total_loss = total_loss + disc_loss

                        loss_metrics['diff'] = diff_loss
                        loss_metrics['diff_weighted'] = diff_weighted
                        if isinstance(diffusion_out, dict):
                            diff_noise_raw = diffusion_out.get(
                                'diff_noise_loss', 0.0
                            )
                            loss_metrics['diff_noise_weighted'] = (
                                self.diff_weight * diff_noise_raw
                            )
                            condition_contrast_raw = diffusion_out.get(
                                'diff_condition_contrast_loss', 0.0
                            )
                            condition_contrast_inside = (
                                getattr(
                                    model,
                                    'diff_condition_contrast_weight',
                                    0.0,
                                )
                                * condition_contrast_raw
                            )
                            loss_metrics[
                                'diff_condition_contrast_weighted'
                            ] = (
                                self.diff_weight * condition_contrast_inside
                            )
                            condition_recon_raw = diffusion_out.get(
                                'diff_condition_recon_loss', 0.0
                            )
                            condition_recon_inside = (
                                getattr(
                                    model,
                                    'diff_condition_recon_weight',
                                    0.0,
                                )
                                * condition_recon_raw
                            )
                            loss_metrics[
                                'diff_condition_recon_weighted'
                            ] = self.diff_weight * condition_recon_inside
                            loss_metrics['anchor_weighted'] = (
                                self.diff_weight
                                * (
                                    diff_loss
                                    - diff_noise_raw
                                    - condition_contrast_inside
                                    - condition_recon_inside
                                )
                            )
                        loss_metrics['cycle'] = cycle_loss
                        loss_metrics['cycle_weighted'] = cycle_weighted
                        loss_metrics['gen_answer'] = gen_answer_loss
                        loss_metrics['gen_answer_weighted'] = gen_answer_weighted
                        loss_metrics['intent'] = intent_loss
                        loss_metrics['intent_weighted'] = intent_weighted
                        loss_metrics['intent_align'] = intent_align_loss
                        loss_metrics['intent_align_weighted'] = intent_align_weighted
                        loss_metrics['disc'] = disc_loss
                        if isinstance(diffusion_out, dict):
                            loss_metrics['disc_kd_weighted'] = (
                                self.lambda_disc_kd
                                * diffusion_out.get('disc_kd_loss', 0.0)
                            )
                            loss_metrics['text_match_weighted'] = (
                                self.lambda_text_match
                                * diffusion_out.get('text_match_loss', 0.0)
                            )

                    loss_metrics['total'] = total_loss

                scaled_loss = total_loss / accum_steps
                update_grad = (
                    (it + 1) % accum_steps == 0
                    or (it + 1) == effective_num_batches
                )
                grad_norm = scaler(
                    scaled_loss, optimizer,
                    clip_grad=self.clip_grad,
                    parameters=model.parameters(),
                    update_grad=update_grad,
                )

                if update_grad:
                    optimizer_step += 1
                    loss_metrics['grad_norm'] = grad_norm
                    loss_metrics['amp_scale'] = scaler.scale
                    loss_metrics['optimizer_step_skipped'] = float(
                        scaler.step_skipped
                    )
                    generator_trained_in_mode = (
                        mode == 'vl'
                        or self.use_missing_guided_generation
                    )
                    if generator_trained_in_mode:
                        i2t_grad_norm = self._module_grad_norm(
                            getattr(model, 'img_to_text_diff', None)
                        )
                        t2i_grad_norm = self._module_grad_norm(
                            getattr(model, 'text_to_img_diff', None)
                        )
                    else:
                        i2t_grad_norm = 0.0
                        t2i_grad_norm = 0.0
                    loss_metrics['generator_i2t_grad_norm'] = i2t_grad_norm
                    loss_metrics['generator_t2i_grad_norm'] = t2i_grad_norm
                    loss_metrics['generator_grad_norm'] = (
                        i2t_grad_norm * i2t_grad_norm
                        + t2i_grad_norm * t2i_grad_norm
                    ) ** 0.5
                    loss_metrics['generator_grad_present'] = float(
                        loss_metrics['generator_grad_norm'] > 0.0
                    )

                self._accumulate_loss_metrics(
                    epoch_sums, epoch_counts, loss_metrics
                )
                self._accumulate_loss_metrics(
                    mode_sums, mode_counts, loss_metrics
                )
                self._accumulate_loss_metrics(
                    window_sums, window_counts, loss_metrics
                )

                if (
                    update_grad
                    and self.loss_log_interval > 0
                    and optimizer_step % self.loss_log_interval == 0
                ):
                    self._log_loss_metrics(
                        'step',
                        {
                            'round': round_idx,
                            'client': client_id,
                            'mode': log_mode,
                            'epoch': epoch,
                            'optimizer_step': optimizer_step,
                        },
                        self._average_loss_metrics(
                            window_sums, window_counts
                        ),
                    )
                    window_sums = {}
                    window_counts = {}
                    last_window_step = optimizer_step

                if update_grad:
                    optimizer.zero_grad()

            if (
                self.loss_log_interval > 0
                and window_sums
                and optimizer_step != last_window_step
            ):
                self._log_loss_metrics(
                    'step',
                    {
                        'round': round_idx,
                        'client': client_id,
                        'mode': log_mode,
                        'epoch': epoch,
                        'optimizer_step': optimizer_step,
                    },
                    self._average_loss_metrics(window_sums, window_counts),
                )

            self._log_loss_metrics(
                'epoch',
                {
                    'round': round_idx,
                    'client': client_id,
                    'mode': log_mode,
                    'epoch': epoch,
                },
                self._average_loss_metrics(epoch_sums, epoch_counts),
            )

        return {'sums': mode_sums, 'counts': mode_counts}

    def _eval_client_loss(self, model, dataloader):
        """Compute average CE loss on client's vl data."""
        if dataloader is None:
            return 0.0
        model.eval()
        model.set_mode('vl')
        total_loss = 0.0
        n = 0
        with torch.no_grad():
            for image, lang_tokens, pad_mask, labels in dataloader:
                image = image.to(self.device)
                lang_tokens = lang_tokens.to(self.device)
                pad_mask = pad_mask.to(self.device)
                labels = labels.to(self.device)
                with torch.cuda.amp.autocast():
                    result = model(image, lang_tokens, pad_mask)
                loss = self.criterion(
                    result['logits'], labels.argmax(dim=1)
                )
                total_loss += loss.item() * labels.size(0)
                n += labels.size(0)
        model.train()
        return total_loss / max(n, 1)

    # ------------------------------------------------------------------
    # Prototype computation
    # ------------------------------------------------------------------

    def _compute_prototypes(self, model, dataloader):
        """Compute per-class prototypes on vl data."""
        model.eval()
        model.set_mode('vl')
        model.init_prototypes()

        num_classes = getattr(self.args, 'num_classes', 310)
        device = self.device
        collect = {
            'img': [], 'text': [], 'fusion': [], 'labels': [],
        }

        with torch.no_grad():
            for image, lang_tokens, pad_mask, labels in dataloader:
                image = image.to(device)
                lang_tokens = lang_tokens.to(device)
                pad_mask = pad_mask.to(device)
                labels = labels.to(device)

                with torch.cuda.amp.autocast():
                    result = model(
                        image, lang_tokens, pad_mask, labels=labels
                    )

                if result['img_rep'] is not None:
                    collect['img'].append(result['img_rep'].float())
                if result['text_rep'] is not None:
                    collect['text'].append(result['text_rep'].float())
                collect['fusion'].append(result['fusion_rep'].float())
                collect['labels'].append(labels.argmax(dim=1))

        if not collect['labels']:
            return model.get_prototypes()

        for k in ['img', 'text', 'fusion']:
            if collect[k]:
                collect[k] = torch.cat(collect[k], dim=0)
            else:
                collect[k] = torch.zeros(0, device=device)
        all_labels = torch.cat(collect['labels'], dim=0)

        onehot = torch.nn.functional.one_hot(all_labels, num_classes).float()
        class_counts = onehot.sum(dim=0).clamp(min=1)

        prototypes = {}
        for k in ['img', 'text', 'fusion']:
            if collect[k].numel() == 0:
                prototypes[k] = torch.zeros(
                    num_classes, self.args.encoder_embed_dim, device=device
                )
                continue
            summed = onehot.T @ collect[k].float()
            mean = summed / class_counts.unsqueeze(1)
            mean = torch.nan_to_num(mean, nan=0.0)
            mask = class_counts > 0
            mean[~mask] = 0.0
            prototypes[k] = mean

        return prototypes

    def _compute_all_prototypes(self, model, client_loaders):
        """Compute per-class prototypes on ALL available data per modality type.

        Paper Eq 1-3:
        - PI: average h_img over ALL images (img-only + img-text pairs)
        - PT: average h_text over ALL text (text-only + img-text pairs)
        - PF: average h_fusion over paired data only (img-text pairs)

        Returns dict with prototypes + per-client sample counts:
            {'img': (C, dim), 'text': (C, dim), 'fusion': (C, dim),
             'n_img': int, 'n_text': int, 'n_paired': int}
        """
        num_classes = getattr(self.args, 'num_classes', 310)
        device = self.device

        # Collect features and labels SEPARATELY per modality to avoid
        # shape mismatch (each modality uses a different subset of data).
        collect = {
            'img': [], 'text': [], 'fusion': [],
            'img_labels': [], 'text_labels': [], 'fusion_labels': [],
        }

        vl_loader = client_loaders.get('img-text')
        img_only_loader = client_loaders.get('img-only')
        text_only_loader = client_loaders.get('text-only')

        model.eval()

        # --- Paired data (vl mode): img, text, fusion all available ---
        if vl_loader:
            model.set_mode('vl')
            with torch.no_grad():
                for image, lang_tokens, pad_mask, labels in vl_loader:
                    image = image.to(device)
                    lang_tokens = lang_tokens.to(device)
                    pad_mask = pad_mask.to(device)
                    labels = labels.to(device)
                    with torch.cuda.amp.autocast():
                        result = model(image, lang_tokens, pad_mask, labels=labels)
                    if result['img_rep'] is not None:
                        collect['img'].append(result['img_rep'].float().cpu())
                    if result['text_rep'] is not None:
                        collect['text'].append(result['text_rep'].float().cpu())
                    collect['fusion'].append(result['fusion_rep'].float().cpu())
                    lbl = labels.argmax(dim=1).cpu()
                    collect['img_labels'].append(lbl)
                    collect['text_labels'].append(lbl)
                    collect['fusion_labels'].append(lbl)

        # --- Image-only data (v mode): img only ---
        if img_only_loader:
            model.set_mode('v')
            with torch.no_grad():
                for image, lang_tokens, pad_mask, labels in img_only_loader:
                    image = image.to(device)
                    lang_tokens = lang_tokens.to(device)
                    pad_mask = pad_mask.to(device)
                    labels = labels.to(device)
                    with torch.cuda.amp.autocast():
                        result = model(image, lang_tokens, pad_mask, labels=labels)
                    if result['img_rep'] is not None:
                        collect['img'].append(result['img_rep'].float().cpu())
                    collect['img_labels'].append(labels.argmax(dim=1).cpu())

        # --- Text-only data (l mode): text only ---
        if text_only_loader:
            model.set_mode('l')
            with torch.no_grad():
                for image, lang_tokens, pad_mask, labels in text_only_loader:
                    image = image.to(device)
                    lang_tokens = lang_tokens.to(device)
                    pad_mask = pad_mask.to(device)
                    labels = labels.to(device)
                    with torch.cuda.amp.autocast():
                        result = model(image, lang_tokens, pad_mask, labels=labels)
                    if result['text_rep'] is not None:
                        collect['text'].append(result['text_rep'].float().cpu())
                    collect['text_labels'].append(labels.argmax(dim=1).cpu())

        # Compute prototypes per modality with its own label set
        prototypes = {}
        class_counts = {}
        compactness = {}
        for k in ['img', 'text', 'fusion']:
            if collect[k]:
                feats = torch.cat(collect[k], dim=0)
                lbls = torch.cat(collect[f'{k}_labels'], dim=0)
                onehot_k = torch.nn.functional.one_hot(lbls, num_classes).float()
                raw_counts_k = onehot_k.sum(dim=0)
                class_counts_k = raw_counts_k.clamp(min=1)
                summed = onehot_k.T @ feats
                mean = summed / class_counts_k.unsqueeze(1)
                mean = torch.nan_to_num(mean, nan=0.0)
                mask = raw_counts_k > 0
                mean[~mask] = 0.0
                prototypes[k] = mean
                class_counts[k] = raw_counts_k

                compact = torch.zeros(num_classes)
                feats_norm = F.normalize(feats.float(), dim=-1)
                mean_norm = F.normalize(mean.float(), dim=-1)
                for class_idx in torch.nonzero(mask, as_tuple=False).flatten():
                    cls_mask = lbls == class_idx
                    cls_cos = (
                        feats_norm[cls_mask] * mean_norm[class_idx].unsqueeze(0)
                    ).sum(dim=-1)
                    compact[class_idx] = cls_cos.mean().clamp(0.0, 1.0)
                compactness[k] = compact
            else:
                prototypes[k] = torch.zeros(
                    num_classes, self.args.encoder_embed_dim, device=device
                )
                class_counts[k] = torch.zeros(num_classes)
                compactness[k] = torch.zeros(num_classes)

        n_paired = len(vl_loader.dataset) if vl_loader else 0
        n_img_only = len(img_only_loader.dataset) if img_only_loader else 0
        n_text_only = len(text_only_loader.dataset) if text_only_loader else 0
        n_img = n_paired + n_img_only
        n_text = n_paired + n_text_only

        return {
            'img': prototypes['img'],
            'text': prototypes['text'],
            'fusion': prototypes['fusion'],
            'img_class_counts': class_counts['img'],
            'text_class_counts': class_counts['text'],
            'fusion_class_counts': class_counts['fusion'],
            'img_compactness': compactness['img'],
            'text_compactness': compactness['text'],
            'fusion_compactness': compactness['fusion'],
            'n_img': n_img, 'n_text': n_text, 'n_paired': n_paired,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _evaluate(self, val_loader, mode='vl'):
        """Evaluate on validation set using VQAScore (soft-label metric).

        VQAScore: for each sample, score = soft_label[predicted_class].
        Returns average score * 100 to match paper reporting convention.
        """
        if mode not in ('vl', 'v', 'l'):
            raise ValueError(f'Unknown validation mode: {mode}')
        self.model.eval()
        self.model.set_mode(mode)

        total_score = 0.0
        total = 0

        rng_devices = []
        if self.device.type == 'cuda':
            rng_devices = [
                self.device.index
                if self.device.index is not None
                else torch.cuda.current_device()
            ]
        # Generated missing features start from sampled prior noise. Reusing a
        # fixed validation RNG makes checkpoint comparisons round-to-round
        # meaningful and keeps evaluation from changing the training RNG.
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(self.checkpoint_eval_seed)
            if self.device.type == 'cuda':
                torch.cuda.manual_seed_all(self.checkpoint_eval_seed)
            with torch.no_grad():
                for image, lang_tokens, pad_mask, labels in val_loader:
                    image = image.to(self.device)
                    labels = labels.to(self.device)
                    if mode == 'vl':
                        lang_tokens = lang_tokens.to(self.device)
                        pad_mask = pad_mask.to(self.device)
                        with torch.cuda.amp.autocast():
                            result = self.model(
                                image, lang_tokens, pad_mask, labels=None
                            )
                    elif mode == 'v':
                        # Strict Table 3 text-missing validation: no question
                        # and no gold labels are provided to the model.
                        with torch.cuda.amp.autocast():
                            result = self.model(
                                image, None, None, labels=None
                            )
                    else:
                        lang_tokens = lang_tokens.to(self.device)
                        pad_mask = pad_mask.to(self.device)
                        with torch.cuda.amp.autocast():
                            result = self.model(
                                None, lang_tokens, pad_mask, labels=None
                            )

                    logits = result['logits']
                    preds = logits.argmax(dim=1)

                    # VQAScore: proportion * 100 (official PmcmFL convention)
                    one_hots = torch.zeros_like(labels)
                    one_hots.scatter_(1, preds.view(-1, 1), 1)
                    proportion = (one_hots * labels).sum()
                    score = proportion.item()
                    total_score += score
                    total += labels.size(0)

        return total_score / max(total, 1) * 100.0

    def _save_best_model(self, filename='best_model.pt'):
        """Save a best model checkpoint under the configured output directory."""
        if getattr(self.args, 'no_checkpoint', False):
            return
        save_dir = Path(getattr(self.args, 'output_dir', 'output')) \
            / 'checkpoints' / self.model_setting_str
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            self.model.state_dict(),
            save_dir / filename
        )
        logger.info(f"Saved best model to {save_dir / filename}")
