"""BEiT3PmcmflWrapper: BEiT3 + PmcmFL for Visual Question Answering.

Extends BEiT3Wrapper with:
- Fusion module for combining image and text CLS tokens
- VQA classification head (310 classes)
- 4 prototype buffers (img, text, fusion, target)
- 3-mode forward pass (vl, v, l) for missing modality handling
- Optional diffusion generators for cross-modal feature generation (pmcmfl_diffusion)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .beit3.modeling_beit3 import BEiT3Wrapper
from .clip_loss_half import ClipLossHalf


def feature_select(x, split_position):
    """Extract img_cls and text_cls from BEiT3 output.

    Args:
        x: (B, total_tokens, dim) BEiT3 encoder output.
        split_position: int, index where text tokens start.

    Returns:
        img_cls: (B, dim) image CLS token.
        text_cls: (B, dim) text CLS token.
    """
    img_cls = x[:, 0, :]
    text_cls = x[:, split_position, :]
    return img_cls, text_cls


class Fusion(nn.Module):
    """Fusion module: LayerNorm -> concat -> Linear -> /2 -> Tanh."""

    def __init__(self, input_features, output_features, norm_layer=nn.LayerNorm):
        super().__init__()
        self.img_norm = norm_layer(input_features)
        self.text_norm = norm_layer(input_features)
        self.dense = nn.Linear(input_features * 2, output_features)
        self.activation = nn.Tanh()

    def forward(self, img_cls, text_cls):
        img_cls = self.img_norm(img_cls)
        text_cls = self.text_norm(text_cls)
        cls = torch.cat((img_cls, text_cls), dim=-1)
        pooled_output = self.dense(cls) / 2.0
        return self.activation(pooled_output)


class BEiT3PmcmflWrapper(BEiT3Wrapper):
    """BEiT3 with PmcmFL for VQA: 3-mode forward + 4 prototypes.

    Args:
        args: Config namespace (needs encoder_embed_dim, img_size, patch_size,
              num_classes, etc.).
        num_classes: Number of VQA answer classes.
        mode: Initial mode, one of 'vl', 'v', 'l'.
    """

    def __init__(self, args, num_classes=310, mode='vl', **kwargs):
        super().__init__(args, **kwargs)
        embed_dim = args.encoder_embed_dim
        self.num_classes = num_classes
        self.mode = mode
        self.split_position = int(
            (args.img_size // args.patch_size) ** 2 + 1
        )

        # Missing modality strategy
        self.missing_strategy = kwargs.get('missing_strategy', 'prototype')

        # Ablation switches (Table 2). Defaults: all innovations ON.
        self.disable_dynamic_attribution = kwargs.get('disable_dynamic_attribution', False)
        self.disable_adaptive_gating = kwargs.get('disable_adaptive_gating', False)
        self.use_diffusion = kwargs.get('use_diffusion', True)
        self.lambda_anchor = kwargs.get('lambda_anchor', 1.0)
        self.use_flow_matching = kwargs.get('use_flow_matching', False)
        self.fm_steps = kwargs.get('fm_steps', 4)
        self.use_bridge_flow = kwargs.get('use_bridge_flow', False)
        self.bridge_noise_scale = kwargs.get('bridge_noise_scale', 0.0)
        self.use_multi_proto_prior = kwargs.get('use_multi_proto_prior', False)
        self.multi_proto_k = kwargs.get('multi_proto_k', 3)
        self.multi_proto_inference_only = bool(
            kwargs.get('multi_proto_inference_only', False)
        )
        self.multi_proto_direction = str(
            kwargs.get('multi_proto_direction', 'both')
        ).lower()
        if self.multi_proto_direction not in ('both', 'i2t', 't2i'):
            raise ValueError(
                f'Unknown multi-prototype direction: '
                f'{self.multi_proto_direction}'
            )
        self.use_proto_reliability = kwargs.get('use_proto_reliability', False)
        self.proto_prior_tau = kwargs.get('proto_prior_tau', 0.1)
        self.proto_reliability_beta = kwargs.get('proto_reliability_beta', 0.5)
        self.use_ddim_proto_correction = kwargs.get(
            'use_ddim_proto_correction', False
        )
        # Mechanism-ablation switches (paper Table ablation)
        self.diff_prior_direct = kwargs.get('diff_prior_direct', False)
        self.diff_no_proto_condition = kwargs.get(
            'diff_no_proto_condition', False
        )
        self.ddim_proto_eta = kwargs.get('ddim_proto_eta', 0.25)
        self.ddim_proto_eta_mode = str(
            kwargs.get('ddim_proto_eta_mode', 'entropy')
        ).lower()
        if self.ddim_proto_eta_mode not in ('fixed', 'entropy'):
            raise ValueError(
                f'Unknown DDIM prototype eta mode: '
                f'{self.ddim_proto_eta_mode}'
            )
        self.proto_guidance_warmup_rounds = max(
            0, int(kwargs.get('proto_guidance_warmup_rounds', 0))
        )
        self.proto_guidance_start_round = max(
            0, int(kwargs.get('proto_guidance_start_round', 0))
        )
        self.current_round = int(kwargs.get('current_round', 0))
        self.use_question_intent_latent = kwargs.get(
            'use_question_intent_latent', False
        )
        self.intent_tau = kwargs.get('intent_tau', 0.2)
        self.lambda_gen_answer = kwargs.get('lambda_gen_answer', 0.0)
        self.lambda_intent = kwargs.get('lambda_intent', 0.0)
        self.use_intent_film = kwargs.get('use_intent_film', False)
        self.intent_ablation = kwargs.get('intent_ablation', 'none')
        self.intent_dropout_prob = kwargs.get('intent_dropout_prob', 0.0)
        self.use_proto_intent_teacher = kwargs.get(
            'use_proto_intent_teacher', False
        )
        self.intent_teacher_tau = kwargs.get('intent_teacher_tau', 0.2)
        self.use_missing_guided_generation = kwargs.get(
            'use_missing_guided_generation', False
        )
        self.missing_guided_steps = kwargs.get('missing_guided_steps', 5)
        self.diffusion_detach_features = kwargs.get(
            'diffusion_detach_features', False
        )
        # A1 staged question-conditioned diffusion controls. The question
        # vector is an auxiliary condition and never enters VQA fusion.
        self.a1_staged = bool(kwargs.get('a1_staged', False))
        self.a1_question_condition = bool(
            kwargs.get('a1_question_condition', False)
        )
        self.a1_text_mask_prob = float(
            kwargs.get('a1_text_mask_prob', 0.5)
        )
        self.lambda_disc_kd = kwargs.get('lambda_disc_kd', 0.0)
        self.lambda_text_match = kwargs.get('lambda_text_match', 0.0)
        self.kd_temperature = kwargs.get('kd_temperature', 4.0)
        self.disc_start_round = kwargs.get('disc_start_round', 5)
        self.diffusion_noise_only = kwargs.get(
            'diffusion_noise_only', False
        )
        self.gen_answer_steps = max(
            1, int(kwargs.get('gen_answer_steps', 3))
        )
        self.gen_answer_start_round = max(
            0, int(kwargs.get('gen_answer_start_round', 3))
        )
        self.diff_condition_contrast_weight = float(
            kwargs.get('diff_condition_contrast_weight', 0.0)
        )
        self.diff_condition_contrast_margin = float(
            kwargs.get('diff_condition_contrast_margin', 0.02)
        )
        self.diff_condition_recon_weight = float(
            kwargs.get('diff_condition_recon_weight', 0.0)
        )
        self.use_asymmetric_cycle = bool(
            kwargs.get('use_asymmetric_cycle', False)
        )
        self.asymmetric_cycle_start_round = max(
            0, int(kwargs.get('asymmetric_cycle_start_round', 5))
        )
        self.asymmetric_cycle_warmup_rounds = max(
            0, int(kwargs.get('asymmetric_cycle_warmup_rounds', 3))
        )
        self.asymmetric_cycle_inverse_weight = max(
            0.0, float(kwargs.get('asymmetric_cycle_inverse_weight', 0.1))
        )
        self.diffusion_direction = str(
            kwargs.get('diffusion_direction', 'both')
        ).lower()
        if self.diffusion_direction not in ('both', 'i2t', 't2i'):
            raise ValueError(
                f'Unknown diffusion direction: {self.diffusion_direction}'
            )
        if self.diffusion_direction != 'both' and not self.diffusion_noise_only:
            raise ValueError(
                'Single-direction diffusion is currently supported only with '
                '--diffusion_noise_only'
            )
        if self.use_asymmetric_cycle and not (
            self.diffusion_noise_only and self.diffusion_direction == 'i2t'
        ):
            raise ValueError(
                'Asymmetric cycle requires --diffusion_noise_only and '
                '--diffusion_direction i2t'
            )
        self.proto_prior_eps = 1e-6
        self.use_matched_prior = bool(
            kwargs.get('use_matched_prior', False)
        )

        # Fusion module
        self.fusion = Fusion(embed_dim, embed_dim)

        # VQA classification head
        self.head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.GELU(),
            nn.Linear(embed_dim * 2, num_classes),
        )
        if self.use_question_intent_latent:
            self.img_intent_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, num_classes),
            )
            self.text_intent_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.LayerNorm(embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, num_classes),
            )
        if self.use_matched_prior:
            # Paper-style trained matching classifier (image rep -> answer
            # class). Only instantiated when the flag is on, so default runs
            # keep a byte-identical state_dict.
            self.img_match_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim * 2),
                nn.LayerNorm(embed_dim * 2),
                nn.GELU(),
                nn.Linear(embed_dim * 2, num_classes),
            )

        # 4 prototype buffers
        self.register_buffer('img_prototype', torch.zeros(num_classes, embed_dim))
        self.register_buffer('text_prototype', torch.zeros(num_classes, embed_dim))
        self.register_buffer('fusion_prototype', torch.zeros(num_classes, embed_dim))
        self.register_buffer('target_prototype', torch.zeros(num_classes, num_classes))
        self.register_buffer(
            'img_multi_prototype',
            torch.zeros(num_classes, self.multi_proto_k, embed_dim),
        )
        self.register_buffer(
            'text_multi_prototype',
            torch.zeros(num_classes, self.multi_proto_k, embed_dim),
        )
        self.register_buffer(
            'fusion_multi_prototype',
            torch.zeros(num_classes, self.multi_proto_k, embed_dim),
        )
        self.register_buffer(
            'img_multi_proto_reliability',
            torch.zeros(num_classes, self.multi_proto_k),
        )
        self.register_buffer(
            'text_multi_proto_reliability',
            torch.zeros(num_classes, self.multi_proto_k),
        )
        self.register_buffer(
            'fusion_multi_proto_reliability',
            torch.zeros(num_classes, self.multi_proto_k),
        )

        # Cross-modal correlation matrix (C×C) for dynamic prototype attribution
        self.register_buffer('correlation_matrix', torch.eye(num_classes))
        self.correlation_tau = kwargs.get('correlation_tau', 0.1)

        # Learnable logit scale for contrastive loss
        self.clip_logits_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / 0.07))

        # Contrastive loss function (non-distributed by default)
        self.clip_loss_fn = ClipLossHalf()

        # Diffusion generators (pmcmfl_diffusion)
        if self.missing_strategy == 'diffusion':
            from .beit3_diffusion_gen import CrossModalDiffusionGenerator
            diff_timesteps = kwargs.get('diff_timesteps', 100)
            ddim_steps = kwargs.get('ddim_steps', 20)
            img_to_text_hidden_dim = kwargs.get('img_to_text_hidden_dim', 1024)
            text_to_img_hidden_dim = kwargs.get('text_to_img_hidden_dim', 1024)
            generator_kwargs = {
                'use_concat_condition': kwargs.get(
                    'diff_condition_concat', False
                ),
                'use_noise_skip': kwargs.get('diff_noise_skip', False),
                'condition_contrast_weight': (
                    self.diff_condition_contrast_weight
                ),
                'condition_contrast_margin': (
                    self.diff_condition_contrast_margin
                ),
                'condition_recon_weight': (
                    self.diff_condition_recon_weight
                ),
                'feature_norm': kwargs.get('diff_feature_norm', 'none'),
                'train_t_max': kwargs.get('diff_train_t_max', None),
                'strict_prior_timestep': kwargs.get(
                    'strict_prior_timestep', False
                ),
                'prior_start_t': kwargs.get('diff_prior_start_t', None),
                'sample_clip_value': kwargs.get(
                    'diff_sample_clip', 1.0
                ),
                'use_light_mlp': kwargs.get('diff_light_mlp', False),
                'sample_noise_start': kwargs.get('diff_sample_noise_start', False),
            }
            self.img_to_text_diff = CrossModalDiffusionGenerator(
                feat_dim=embed_dim,
                num_timesteps=diff_timesteps,
                ddim_steps=ddim_steps,
                disable_adaptive_gating=self.disable_adaptive_gating,
                use_flow_matching=self.use_flow_matching,
                fm_steps=self.fm_steps,
                denoiser_hidden_dim=img_to_text_hidden_dim,
                use_bridge_flow=self.use_bridge_flow,
                bridge_noise_scale=self.bridge_noise_scale,
                use_intent_film=self.use_intent_film,
                **generator_kwargs,
            )
            self.text_to_img_diff = CrossModalDiffusionGenerator(
                feat_dim=embed_dim,
                num_timesteps=diff_timesteps,
                ddim_steps=ddim_steps,
                disable_adaptive_gating=self.disable_adaptive_gating,
                use_flow_matching=self.use_flow_matching,
                fm_steps=self.fm_steps,
                denoiser_hidden_dim=text_to_img_hidden_dim,
                use_bridge_flow=self.use_bridge_flow,
                bridge_noise_scale=self.bridge_noise_scale,
                use_intent_film=self.use_intent_film,
                **generator_kwargs,
            )

    def set_mode(self, new_mode):
        """Switch training mode. One of 'vl', 'v', 'l'."""
        assert new_mode in ('vl', 'v', 'l'), f"Invalid mode: {new_mode}"
        self.mode = new_mode

    def encode_image_only(self, image):
        """Encode an image without text tokens, matching Table 3 mode='v'."""
        x = self.beit3(visual_tokens=image)["encoder_out"]
        return x[:, 0, :]

    def encode_text_only(self, language_tokens, padding_mask):
        """Encode text without image tokens, matching Table 3 mode='l'."""
        x = self.beit3(
            textual_tokens=language_tokens,
            text_padding_position=padding_mask,
        )["encoder_out"]
        return x[:, 0, :]

    # ------------------------------------------------------------------
    # Prototype helpers
    # ------------------------------------------------------------------

    @torch.no_grad()
    def init_prototypes(self):
        """Reset all prototypes to zero."""
        self.img_prototype.zero_()
        self.text_prototype.zero_()
        self.fusion_prototype.zero_()
        self.target_prototype.zero_()
        self.img_multi_prototype.zero_()
        self.text_multi_prototype.zero_()
        self.fusion_multi_prototype.zero_()
        self.img_multi_proto_reliability.zero_()
        self.text_multi_proto_reliability.zero_()
        self.fusion_multi_proto_reliability.zero_()
        self.correlation_matrix.zero_()

    @torch.no_grad()
    def set_prototypes(self, prototypes):
        """Load prototypes from a dict.

        Args:
            prototypes: dict with keys 'img', 'text', 'fusion', 'target'.
                        Optional 'correlation_matrix' key (C×C).
        """
        if prototypes.get('img') is not None:
            self.img_prototype.copy_(prototypes['img'])
        if prototypes.get('text') is not None:
            self.text_prototype.copy_(prototypes['text'])
        if prototypes.get('fusion') is not None:
            self.fusion_prototype.copy_(prototypes['fusion'])
        if prototypes.get('target') is not None:
            self.target_prototype.copy_(prototypes['target'])
        if prototypes.get('correlation_matrix') is not None:
            self.correlation_matrix.copy_(prototypes['correlation_matrix'])
        if prototypes.get('img_multi') is not None:
            self.img_multi_prototype.copy_(prototypes['img_multi'])
        if prototypes.get('text_multi') is not None:
            self.text_multi_prototype.copy_(prototypes['text_multi'])
        if prototypes.get('fusion_multi') is not None:
            self.fusion_multi_prototype.copy_(prototypes['fusion_multi'])
        if prototypes.get('img_multi_reliability') is not None:
            self.img_multi_proto_reliability.copy_(
                prototypes['img_multi_reliability']
            )
        if prototypes.get('text_multi_reliability') is not None:
            self.text_multi_proto_reliability.copy_(
                prototypes['text_multi_reliability']
            )
        if prototypes.get('fusion_multi_reliability') is not None:
            self.fusion_multi_proto_reliability.copy_(
                prototypes['fusion_multi_reliability']
            )

    def get_prototypes(self):
        """Return dict with cloned copies of all prototype buffers."""
        return {
            'img': self.img_prototype.clone(),
            'text': self.text_prototype.clone(),
            'fusion': self.fusion_prototype.clone(),
            'target': self.target_prototype.clone(),
            'correlation_matrix': self.correlation_matrix.clone(),
            'img_multi': self.img_multi_prototype.clone(),
            'text_multi': self.text_multi_prototype.clone(),
            'fusion_multi': self.fusion_multi_prototype.clone(),
            'img_multi_reliability': self.img_multi_proto_reliability.clone(),
            'text_multi_reliability': self.text_multi_proto_reliability.clone(),
            'fusion_multi_reliability': self.fusion_multi_proto_reliability.clone(),
        }

    def _single_proto_prior(self, h_available, available_type, missing_type):
        """Build the original class-mean dynamic prior."""
        if available_type == 'img':
            available_proto = self.img_prototype
            missing_proto = self.text_prototype
            corr = self.correlation_matrix
        else:
            available_proto = self.text_prototype
            missing_proto = self.img_prototype
            corr = self.correlation_matrix.T

        if available_proto.abs().sum() == 0 or missing_proto.abs().sum() == 0:
            return None

        weights = F.softmax(
            F.cosine_similarity(
                h_available.unsqueeze(1), available_proto.unsqueeze(0), dim=-1
            ) / self.correlation_tau,
            dim=-1,
        )
        weights = weights @ corr
        return (weights.unsqueeze(-1) * missing_proto.unsqueeze(0)).sum(dim=1)

    def _multi_proto_prior(self, h_available, available_type, missing_type):
        """Build a multi-prototype soft anchor and entropy confidence."""
        if not self.use_multi_proto_prior:
            return None, None

        # The multi-prototype bank is rebuilt from the selected non-IID clients
        # each round.  In inference-only mode we still collect and checkpoint
        # that bank, but keep unstable round-local anchors out of client
        # optimization.  Falling through to _single_proto_prior preserves the
        # condition-forced baseline during training.
        if self.multi_proto_inference_only and self.training:
            return None, None

        direction = (
            'i2t' if available_type == 'img' and missing_type == 'text'
            else 't2i' if available_type == 'text' and missing_type == 'img'
            else None
        )
        if direction is None:
            raise ValueError(
                f'Unsupported multi-prototype mapping: '
                f'{available_type}->{missing_type}'
            )
        if self.multi_proto_direction not in ('both', direction):
            return None, None

        if available_type == 'img':
            available_bank = self.img_multi_prototype
            missing_bank = self.text_multi_prototype
            available_rel = self.img_multi_proto_reliability
            missing_rel = self.text_multi_proto_reliability
        else:
            available_bank = self.text_multi_prototype
            missing_bank = self.img_multi_prototype
            available_rel = self.text_multi_proto_reliability
            missing_rel = self.img_multi_proto_reliability

        valid = (
            (available_rel > 0)
            & (missing_rel > 0)
            & (available_bank.abs().sum(dim=-1) > 0)
            & (missing_bank.abs().sum(dim=-1) > 0)
        )
        if valid.sum() == 0:
            return None, None

        B = h_available.size(0)
        C, K, D = available_bank.shape
        avail_flat = available_bank.reshape(C * K, D)
        miss_flat = missing_bank.reshape(C * K, D)
        valid_flat = valid.reshape(C * K)
        rel_flat = torch.sqrt(
            (available_rel.reshape(C * K).float() + self.proto_prior_eps)
            * (missing_rel.reshape(C * K).float() + self.proto_prior_eps)
        )

        h_norm = F.normalize(h_available.float(), dim=-1)
        proto_norm = F.normalize(avail_flat.float(), dim=-1)
        tau = max(float(self.proto_prior_tau), self.proto_prior_eps)
        scores = h_norm @ proto_norm.T / tau
        scores = scores.masked_fill(~valid_flat.unsqueeze(0), -1e4)

        if self.use_proto_reliability:
            scores = scores + self.proto_reliability_beta * torch.log(
                rel_flat.clamp_min(self.proto_prior_eps)
            ).unsqueeze(0)

        weights = F.softmax(scores, dim=-1)
        weights = weights * valid_flat.float().unsqueeze(0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
            self.proto_prior_eps
        )
        prior = weights @ miss_flat.float()

        valid_count = int(valid_flat.sum().item())
        if valid_count > 1:
            entropy = -(
                weights.clamp_min(self.proto_prior_eps)
                * weights.clamp_min(self.proto_prior_eps).log()
            ).sum(dim=-1)
            confidence = 1.0 - entropy / np.log(valid_count)
            confidence = confidence.clamp(0.0, 1.0).view(B, 1)
        else:
            confidence = torch.ones(B, 1, device=h_available.device)

        guidance_scale = self._prototype_guidance_scale()
        if guidance_scale < 1.0:
            single_prior = self._single_proto_prior(
                h_available, available_type, missing_type
            )
            if single_prior is not None:
                prior = (
                    (1.0 - guidance_scale) * single_prior.float()
                    + guidance_scale * prior.float()
                )
            confidence = confidence * guidance_scale

        return prior.to(h_available.dtype), confidence.to(h_available.dtype)

    def _prototype_guidance_scale(self):
        """Linearly warm up multi-prototype guidance over communication rounds."""
        warmup = int(getattr(self, 'proto_guidance_warmup_rounds', 0))
        if warmup <= 0:
            return 1.0
        round_idx = int(getattr(self, 'current_round', 0))
        start = int(getattr(self, 'proto_guidance_start_round', 0))
        progress = round_idx - start + 1
        if progress <= 0:
            return 0.0
        return float(min(1.0, progress / float(warmup)))

    def _matched_prior(self, h_available):
        """Classifier-matched prototype prior for the missing text modality.

        Mirrors the paper's model-based prototype matching: a task-supervised
        classifier predicts the answer class from the available image
        representation; a softmax mixture of text prototypes forms the DDPM
        semantic prior (replacing the model-free cosine prior). The prior is
        only returned once text prototypes are populated. Always label-free.
        Returns (prior or None, match logits or None).
        """
        head = getattr(self, 'img_match_head', None)
        if head is None:
            return None, None
        logits = head(h_available.detach().float())
        if self.text_prototype.abs().sum() == 0:
            return None, logits
        tau = max(float(self.proto_prior_tau), self.proto_prior_eps)
        weights = F.softmax(logits / tau, dim=-1)
        prior = weights @ self.text_prototype.float()
        return prior, logits

    def _missing_modality_prior(self, h_available, available_type, missing_type):
        """Return the preferred prior plus optional DDIM correction strength."""
        prior, confidence = self._multi_proto_prior(
            h_available, available_type, missing_type
        )
        if prior is None:
            prior = self._single_proto_prior(
                h_available, available_type, missing_type
            )
            confidence = None
        if prior is None:
            return None, None

        eta = None
        if self.use_ddim_proto_correction and confidence is not None:
            if self.ddim_proto_eta_mode == 'fixed':
                scale = self._prototype_guidance_scale()
                eta = torch.full_like(confidence, self.ddim_proto_eta * scale)
            else:
                eta = self.ddim_proto_eta * confidence
        return prior, eta

    def _question_intent_latent(self, h_available, available_type):
        """Infer a soft question/answer intent latent from the available modality."""
        if not self.use_question_intent_latent:
            return None, None
        if self.fusion_prototype.abs().sum() == 0:
            return None, None

        if available_type == 'img':
            head = getattr(self, 'img_intent_head', None)
        else:
            head = getattr(self, 'text_intent_head', None)
        if head is None:
            return None, None

        logits = head(h_available.float())
        tau = max(float(self.intent_tau), self.proto_prior_eps)
        weights = F.softmax(logits / tau, dim=-1)
        intent = weights @ self.fusion_prototype.float()
        intent = self._apply_intent_ablation(intent)
        intent = self._apply_intent_dropout(intent)
        return intent.to(h_available.dtype), logits

    def _apply_intent_ablation(self, intent):
        """Forward-only causal ablations for intent diagnostics."""
        if intent is None:
            return None
        mode = str(self.intent_ablation).lower()
        if mode in ('none', '', 'normal'):
            return intent
        if mode == 'zero':
            return torch.zeros_like(intent)
        if mode == 'random':
            return torch.randn_like(intent)
        if mode == 'shuffle':
            if intent.size(0) <= 1:
                return intent
            perm = torch.randperm(intent.size(0), device=intent.device)
            return intent[perm]
        raise ValueError(f"Unknown intent_ablation: {self.intent_ablation}")

    def _apply_intent_dropout(self, intent):
        """Randomly remove intent during training so FiLM cannot overfit to it."""
        if intent is None or not self.training:
            return intent
        prob = float(self.intent_dropout_prob)
        if prob <= 0:
            return intent
        if prob >= 1:
            return torch.zeros_like(intent)
        keep = torch.rand(
            intent.size(0), 1, device=intent.device, dtype=intent.dtype
        ) >= prob
        return intent * keep

    def _proto_intent_teacher_loss(
        self, logits, teacher_feature, teacher_prototypes
    ):
        """Align intent logits to a soft prototype-level semantic teacher."""
        if logits is None or teacher_prototypes.abs().sum() == 0:
            return torch.tensor(0.0, device=teacher_feature.device)
        tau = max(float(self.intent_teacher_tau), self.proto_prior_eps)
        teacher = F.softmax(
            F.cosine_similarity(
                teacher_feature.float().unsqueeze(1),
                teacher_prototypes.float().unsqueeze(0),
                dim=-1,
            ) / tau,
            dim=-1,
        ).detach()
        log_probs = F.log_softmax(logits.float() / tau, dim=-1)
        return F.kl_div(log_probs, teacher, reduction='batchmean') * (tau * tau)

    def _generate_missing_feature(
        self, generator, h_available, prior=None, proto_eta=None, intent=None,
        question_condition=None,
    ):
        """Generate a missing CLS feature.

        During missing-guided training, use differentiable DDIM sampling so the
        v/l task loss can update the generator and intent/gating modules. During
        eval, or when the flag is off, keep the original no-grad inference path.

        Multi-step DDIM sampling overflows under fp16 AMP (recurring NaN
        generator gradients in v/l modes), so sampling always runs in fp32,
        mirroring the diffusion_losses treatment in the trainer.
        """
        def _float_or_none(tensor):
            return tensor.float() if tensor is not None else None

        # Mechanism ablations ------------------------------------------
        if self.diff_no_proto_condition:
            prior = None
            proto_eta = None
        if self.diff_prior_direct:
            # "Same prior, no generator": the retrieval prior itself is the
            # completed feature; the diffusion sampler is never invoked.
            if prior is not None:
                return prior.float()
            # without a prior there is nothing to fall back to -> zero mask
            return torch.zeros_like(h_available).float()

        p_fusion_gen = (
            torch.zeros_like(self.fusion_prototype)
            if self.diff_no_proto_condition else self.fusion_prototype
        )

        with torch.cuda.amp.autocast(enabled=False):
            if self.training and self.use_missing_guided_generation:
                generator_condition = (
                    h_available.detach()
                    if self.diffusion_detach_features
                    else h_available
                )
                generate_kwargs = {
                    'steps': self.missing_guided_steps,
                    'prior': _float_or_none(prior),
                    'proto_correction_eta': _float_or_none(proto_eta),
                    'intent': _float_or_none(intent),
                }
                if question_condition is not None:
                    generate_kwargs['question_condition'] = (
                        question_condition.float()
                    )
                return generator.forward_generate_grad(
                    generator_condition.float(),
                    p_fusion_gen,
                    **generate_kwargs,
                )
            generate_kwargs = {
                'prior': _float_or_none(prior),
                'proto_correction_eta': _float_or_none(proto_eta),
                'intent': _float_or_none(intent),
            }
            if question_condition is not None:
                generate_kwargs['question_condition'] = (
                    question_condition.float()
                )
            return generator.forward_generate(
                h_available.float(),
                p_fusion_gen,
                **generate_kwargs,
            )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self, image, language_tokens, padding_mask, labels=None,
        question_condition=None,
    ):
        """Forward pass with mode-dependent behavior.

        Args:
            image: (B, 3, H, W) pixel tensor or None.
            language_tokens: (B, seq_len) token IDs or None.
            padding_mask: (B, seq_len) bool mask or None.
            labels: (B,) integer class labels (required during training).

        Returns:
            Training: dict with 'logits', 'img_rep', 'text_rep', 'fusion_rep',
                      'clip_loss_img', 'clip_loss_text', 'clip_loss_fusion'.
            Inference: dict with 'logits', 'img_rep', 'text_rep', 'fusion_rep'.
        """
        result = {'img_rep': None, 'text_rep': None}

        # Convert one-hot labels to integer for prototype indexing
        if labels is not None and labels.dim() > 1:
            labels = labels.argmax(dim=1)

        if self.mode == 'vl':
            # Both modalities
            x = self.beit3(
                textual_tokens=language_tokens,
                visual_tokens=image,
                text_padding_position=padding_mask,
            )
            x = x["encoder_out"]
            img_cls, text_cls = feature_select(x, self.split_position)
            result['img_rep'] = img_cls
            result['text_rep'] = text_cls

        elif self.mode == 'v':
            # Image only - text replaced by prototype/dynamic/diffusion
            x = self.beit3(visual_tokens=image)
            x = x["encoder_out"]
            img_cls = x[:, 0, :]
            dynamic_prior = None
            proto_eta = None
            intent_latent = None
            intent_logits = None
            if (
                question_condition is None
                and self.a1_question_condition
                and language_tokens is not None
            ):
                # img-only samples retain the question in their JSONL record.
                # Encode it as a diffusion condition only; the VQA fusion still
                # receives image features plus generated text features.
                question_condition = self.encode_text_only(
                    language_tokens, padding_mask
                )
            if not self.disable_dynamic_attribution:
                dynamic_prior, proto_eta = self._missing_modality_prior(
                    img_cls, 'img', 'text'
                )
            matched_logits = None
            if self.use_matched_prior:
                matched_prior, matched_logits = self._matched_prior(img_cls)
                if matched_prior is not None:
                    # Classifier-matched prototype replaces the model-free
                    # cosine prior as the DDPM semantic anchor.
                    dynamic_prior = matched_prior.to(img_cls.dtype)
            intent_latent, intent_logits = self._question_intent_latent(
                img_cls, 'img'
            )

            if (self.missing_strategy == 'diffusion'
                    and self.use_diffusion
                    and self.diffusion_direction in ('both', 'i2t')
                    and hasattr(self, 'img_to_text_diff')
                    and self.fusion_prototype.abs().sum() > 0):
                # Diffusion sampling with dynamic prior as x_start
                prior = dynamic_prior.detach().float() if dynamic_prior is not None else None
                eta = proto_eta.detach().float() if proto_eta is not None else None
                text_cls = self._generate_missing_feature(
                    self.img_to_text_diff, img_cls, prior=prior,
                    proto_eta=eta, intent=intent_latent,
                    question_condition=question_condition,
                ).to(img_cls.dtype)
            elif dynamic_prior is not None and self.missing_strategy in ('dynamic', 'diffusion'):
                # Dynamic attribution directly (also used when --use_diffusion false)
                text_cls = dynamic_prior
            elif self.text_prototype.abs().sum() > 0 and labels is not None:
                # Original PmcmFL: hard prototype lookup
                text_cls = self.text_prototype[labels].detach()
            else:
                text_cls = torch.zeros_like(img_cls)
            result['img_rep'] = img_cls
            if intent_logits is not None:
                result['intent_logits_img'] = intent_logits
            if matched_logits is not None:
                result['match_logits_img'] = matched_logits

        elif self.mode == 'l':
            # Text only - image replaced by prototype/dynamic/diffusion
            x = self.beit3(
                textual_tokens=language_tokens,
                text_padding_position=padding_mask,
            )
            x = x["encoder_out"]
            text_cls = x[:, 0, :]
            dynamic_prior = None
            proto_eta = None
            intent_latent = None
            intent_logits = None
            if not self.disable_dynamic_attribution:
                dynamic_prior, proto_eta = self._missing_modality_prior(
                    text_cls, 'text', 'img'
                )
            intent_latent, intent_logits = self._question_intent_latent(
                text_cls, 'text'
            )

            if (self.missing_strategy == 'diffusion'
                    and self.use_diffusion
                    and self.diffusion_direction in ('both', 't2i')
                    and hasattr(self, 'text_to_img_diff')
                    and self.fusion_prototype.abs().sum() > 0):
                # Diffusion sampling with dynamic prior as x_start
                prior = dynamic_prior.detach().float() if dynamic_prior is not None else None
                eta = proto_eta.detach().float() if proto_eta is not None else None
                img_cls = self._generate_missing_feature(
                    self.text_to_img_diff, text_cls, prior=prior,
                    proto_eta=eta, intent=intent_latent,
                ).to(text_cls.dtype)
            elif dynamic_prior is not None and self.missing_strategy in ('dynamic', 'diffusion'):
                # Dynamic attribution directly (also used when --use_diffusion false)
                img_cls = dynamic_prior
            elif self.img_prototype.abs().sum() > 0 and labels is not None:
                # Original PmcmFL: hard prototype lookup
                img_cls = self.img_prototype[labels].detach()
            else:
                img_cls = torch.zeros_like(text_cls)
            result['text_rep'] = text_cls
            if intent_logits is not None:
                result['intent_logits_text'] = intent_logits

        # Fuse
        fusion_rep = self.fusion(img_cls, text_cls)
        result['fusion_rep'] = fusion_rep

        # Classify
        logits = self.head(fusion_rep)
        result['logits'] = logits

        # Contrastive losses (training only) — B×C class-level.
        # Each sample is contrasted against ALL C class prototypes (not just
        # batch peers). This is critical for single-GPU training where
        # batch_size can be small: the original B×B formulation degenerates
        # to loss=0 when batch=1 (1×1 softmax = 1 always). B×C provides
        # C-1 negative prototypes per sample regardless of batch size,
        # matching the paper's semantic intent of "pull closer to same-class
        # prototype, push away from other-class prototypes".
        if self.training and labels is not None:
            # Clamp the exponentiated temperature to prevent unbounded growth
            # (CLIP official practice). Combined with L2-normalized features
            # below, this keeps logits within a safe range.
            logit_scale = self.clip_logits_scale.exp().clamp(max=100.0)
            zero = torch.tensor(0.0, device=labels.device)

            def _class_contrastive(rep, prototypes):
                """B×C contrastive: each sample vs ALL C class prototypes.

                Args:
                    rep: (B, dim) sample representations.
                    prototypes: (C, dim) all class prototypes.
                Returns:
                    Scalar cross-entropy loss with labels as target classes.
                """
                if prototypes.abs().sum() == 0:
                    return zero
                rep_norm = F.normalize(rep.float(), dim=1)           # (B, dim)
                proto_norm = F.normalize(prototypes.float(), dim=1)   # (C, dim)
                logits = logit_scale * rep_norm @ proto_norm.T        # (B, C)
                return F.cross_entropy(logits, labels)

            if result['img_rep'] is not None:
                result['clip_loss_img'] = _class_contrastive(
                    result['img_rep'], self.img_prototype)
            if result['text_rep'] is not None:
                result['clip_loss_text'] = _class_contrastive(
                    result['text_rep'], self.text_prototype)
            result['clip_loss_fusion'] = _class_contrastive(
                result['fusion_rep'], self.fusion_prototype)

        return result

    # ------------------------------------------------------------------
    # Diffusion losses (pmcmfl_diffusion)
    # ------------------------------------------------------------------

    def _generated_answer_loss(
        self, labels_soft, img_f, text_f, gen_text=None, gen_img=None,
    ):
        """Score generated features while keeping fusion/head task-only.

        Freezing fusion and head on this auxiliary path prevents the
        classifier from adapting to poor generations. Gradients still flow
        through their operations into the differentiable diffusion sample.
        """
        zero = img_f.new_zeros(())
        i2t_loss = zero
        t2i_loss = zero
        if float(getattr(self, 'lambda_gen_answer', 0.0)) <= 0:
            return zero, i2t_loss, t2i_loss

        states = []
        for module in (self.fusion, self.head):
            for param in module.parameters():
                states.append((param, param.requires_grad))
                param.requires_grad_(False)
        try:
            with torch.cuda.amp.autocast(enabled=False):
                if gen_text is not None:
                    logits_i2t = self.head(
                        self.fusion(img_f.float(), gen_text.float())
                    )
                    i2t_loss = (
                        F.binary_cross_entropy_with_logits(
                            logits_i2t.float(), labels_soft.float()
                        )
                        * self.num_classes
                    )
                if gen_img is not None:
                    logits_t2i = self.head(
                        self.fusion(gen_img.float(), text_f.float())
                    )
                    t2i_loss = (
                        F.binary_cross_entropy_with_logits(
                            logits_t2i.float(), labels_soft.float()
                        )
                        * self.num_classes
                    )
        finally:
            for param, requires_grad in states:
                param.requires_grad_(requires_grad)
        return i2t_loss + t2i_loss, i2t_loss, t2i_loss

    def _generated_discriminative_loss(
        self, img_f, text_f, gen_text=None, gen_img=None, round_idx=None,
    ):
        """Distill complete-modality decisions into generated features.

        The complete image/question pair is the frozen teacher.  Student
        predictions replace only the generated modality, so gradients reach
        the corresponding diffusion generator without updating fusion/head.
        This helper supports a single direction as well as the original
        bidirectional path.
        """
        zero = img_f.new_zeros(())
        kd_loss = zero
        kd_i2t = zero
        kd_t2i = zero
        text_match_loss = zero
        text_cos = zero
        img_cos = zero
        enabled = (
            round_idx is not None
            and round_idx >= int(self.disc_start_round)
            and (
                float(self.lambda_disc_kd) > 0
                or float(self.lambda_text_match) > 0
            )
            and (gen_text is not None or gen_img is not None)
        )
        if not enabled:
            return {
                'disc_loss': zero,
                'disc_kd_loss': kd_loss,
                'disc_kd_i2t_loss': kd_i2t,
                'disc_kd_t2i_loss': kd_t2i,
                'text_match_loss': text_match_loss,
                'text_match_text_loss': text_cos,
                'text_match_img_loss': img_cos,
            }

        states = []
        for module in (self.fusion, self.head):
            for param in module.parameters():
                states.append((param, param.requires_grad))
                param.requires_grad_(False)
        try:
            with torch.no_grad():
                teacher_logits = self.head(self.fusion(img_f, text_f)).float()

            if float(self.lambda_disc_kd) > 0:
                temperature = max(
                    float(self.kd_temperature), self.proto_prior_eps
                )
                teacher_probs = F.softmax(
                    teacher_logits / temperature, dim=-1
                ).detach()
                kd_terms = []
                if gen_text is not None:
                    student_i2t = self.head(
                        self.fusion(img_f.detach(), gen_text)
                    ).float()
                    kd_i2t = F.kl_div(
                        F.log_softmax(student_i2t / temperature, dim=-1),
                        teacher_probs,
                        reduction='batchmean',
                    ) * (temperature * temperature)
                    kd_terms.append(kd_i2t)
                if gen_img is not None:
                    student_t2i = self.head(
                        self.fusion(gen_img, text_f.detach())
                    ).float()
                    kd_t2i = F.kl_div(
                        F.log_softmax(student_t2i / temperature, dim=-1),
                        teacher_probs,
                        reduction='batchmean',
                    ) * (temperature * temperature)
                    kd_terms.append(kd_t2i)
                if kd_terms:
                    kd_loss = torch.stack(kd_terms).mean()

            if float(self.lambda_text_match) > 0:
                match_terms = []
                if gen_text is not None:
                    normalize_text = getattr(
                        self.img_to_text_diff,
                        'normalize_feature',
                        lambda value: value,
                    )
                    text_cos = 1.0 - F.cosine_similarity(
                        gen_text.float(),
                        normalize_text(text_f.detach()).float(),
                        dim=-1,
                    ).mean()
                    match_terms.append(text_cos)
                if gen_img is not None:
                    normalize_img = getattr(
                        self.text_to_img_diff,
                        'normalize_feature',
                        lambda value: value,
                    )
                    img_cos = 1.0 - F.cosine_similarity(
                        gen_img.float(),
                        normalize_img(img_f.detach()).float(),
                        dim=-1,
                    ).mean()
                    match_terms.append(img_cos)
                if match_terms:
                    text_match_loss = torch.stack(match_terms).mean()
        finally:
            for param, requires_grad in states:
                param.requires_grad_(requires_grad)

        disc_loss = (
            float(self.lambda_disc_kd) * kd_loss
            + float(self.lambda_text_match) * text_match_loss
        )
        return {
            'disc_loss': disc_loss,
            'disc_kd_loss': kd_loss,
            'disc_kd_i2t_loss': kd_i2t,
            'disc_kd_t2i_loss': kd_t2i,
            'text_match_loss': text_match_loss,
            'text_match_text_loss': text_cos,
            'text_match_img_loss': img_cos,
        }

    def diffusion_losses(
        self, img_rep, text_rep, labels, round_idx=None,
        question_condition=None,
    ):
        """Compute diffusion training loss + cycle consistency.

        Called during vl mode training. Trains both cross-modal generators
        and enforces cycle consistency: img→text→img ≈ img.

        Args:
            img_rep: (B, dim) image CLS features from vl mode.
            text_rep: (B, dim) text CLS features from vl mode.
            labels: (B,) or (B, num_classes) labels.

        Returns:
            diff_loss: DDPM noise prediction loss (scalar).
            cycle_loss: Cycle consistency loss (scalar).
        """
        device = img_rep.device
        zero = torch.tensor(0.0, device=device)
        if labels is not None and labels.dim() > 1:
            labels_soft = labels.float()
            labels_hard = labels.argmax(dim=1)
        else:
            labels_hard = labels
            labels_soft = F.one_hot(labels_hard, self.num_classes).float()

        # The legacy path skips diffusion before prototypes exist. A1 stage 1
        # must still learn from paired image/text targets while the prototype
        # bank warms up, using the local feature and question condition.
        if self.fusion_prototype.abs().sum() == 0 and not self.a1_staged:
            return {
                'diff_loss': zero,
                'diff_noise_loss': zero,
                'diff_noise_i2t_loss': zero,
                'diff_noise_t2i_loss': zero,
                'diff_condition_contrast_loss': zero,
                'diff_condition_contrast_i2t_loss': zero,
                'diff_condition_contrast_t2i_loss': zero,
                'diff_condition_recon_loss': zero,
                'diff_condition_recon_i2t_loss': zero,
                'diff_condition_recon_t2i_loss': zero,
                'anchor_loss': zero,
                'anchor_text_loss': zero,
                'anchor_img_loss': zero,
                'cycle_loss': zero,
                'cycle_img_loss': zero,
                'cycle_text_loss': zero,
                'cycle_img_raw_loss': zero,
                'cycle_ramp': zero,
                'asym_inverse_diff_loss': zero,
                'gen_answer_loss': zero,
                'gen_answer_i2t_loss': zero,
                'gen_answer_t2i_loss': zero,
                'intent_loss': zero,
                'intent_align_loss': zero,
                'disc_loss': zero,
                'disc_kd_loss': zero,
                'disc_kd_i2t_loss': zero,
                'disc_kd_t2i_loss': zero,
                'text_match_loss': zero,
                'text_match_text_loss': zero,
                'text_match_img_loss': zero,
            }

        # Cast to float32 for numerical stability in DDIM sampling
        img_f = img_rep.float()
        text_f = text_rep.float()
        if question_condition is not None:
            question_condition = question_condition.float()
        intent_i2t, intent_logits_img = self._question_intent_latent(
            img_f, 'img'
        )
        intent_t2i, intent_logits_text = self._question_intent_latent(
            text_f, 'text'
        )

        use_dynamic_prior = not self.disable_dynamic_attribution
        text_prior_train = None
        img_prior_train = None
        text_eta_train = None
        img_eta_train = None
        if use_dynamic_prior:
            text_prior_train, text_eta_train = self._missing_modality_prior(
                img_f, 'img', 'text'
            )
            img_prior_train, img_eta_train = self._missing_modality_prior(
                text_f, 'text', 'img'
            )
            if text_prior_train is not None:
                text_prior_train = text_prior_train.detach().float()
            if img_prior_train is not None:
                img_prior_train = img_prior_train.detach().float()
            if text_eta_train is not None:
                text_eta_train = text_eta_train.detach().float()
            if img_eta_train is not None:
                img_eta_train = img_eta_train.detach().float()

        # DDPM training losses. Noise-only diagnostics can isolate one
        # direction; the full method retains the original bidirectional path.
        diff_noise_i2t_loss = zero
        diff_noise_t2i_loss = zero
        diff_objective_i2t_loss = zero
        diff_objective_t2i_loss = zero
        diff_condition_i2t_loss = zero
        diff_condition_t2i_loss = zero
        diff_condition_recon_i2t_loss = zero
        diff_condition_recon_t2i_loss = zero
        diffusion_direction = getattr(self, 'diffusion_direction', 'both')
        asymmetric_cycle_enabled = bool(
            getattr(self, 'use_asymmetric_cycle', False)
            and diffusion_direction in ('both', 'i2t')
        )
        asymmetric_inverse_weight = float(
            getattr(self, 'asymmetric_cycle_inverse_weight', 0.1)
        )
        if diffusion_direction in ('both', 'i2t'):
            result_it = self.img_to_text_diff.forward_train(
                img_f, text_f, self.fusion_prototype,
                prior=text_prior_train, intent=intent_i2t,
                question_condition=question_condition,
            )
            diff_objective_i2t_loss = result_it['diff_loss']
            diff_noise_i2t_loss = result_it.get(
                'noise_loss', result_it['diff_loss']
            )
            diff_condition_i2t_loss = result_it.get(
                'condition_contrast_loss', zero
            )
            diff_condition_recon_i2t_loss = result_it.get(
                'condition_recon_loss', zero
            )
        if diffusion_direction in ('both', 't2i') or asymmetric_cycle_enabled:
            result_ti = self.text_to_img_diff.forward_train(
                text_f, img_f, self.fusion_prototype,
                prior=img_prior_train, intent=intent_t2i,
            )
            inverse_scale = (
                asymmetric_inverse_weight
                if diffusion_direction == 'i2t'
                else 1.0
            )
            diff_objective_t2i_loss = inverse_scale * result_ti['diff_loss']
            diff_noise_t2i_loss = inverse_scale * result_ti.get(
                'noise_loss', result_ti['diff_loss']
            )
            diff_condition_t2i_loss = inverse_scale * result_ti.get(
                'condition_contrast_loss', zero
            )
            diff_condition_recon_t2i_loss = inverse_scale * result_ti.get(
                'condition_recon_loss', zero
            )
        diff_noise_loss = diff_noise_i2t_loss + diff_noise_t2i_loss
        diff_condition_loss = (
            diff_condition_i2t_loss + diff_condition_t2i_loss
        )
        diff_condition_recon_loss = (
            diff_condition_recon_i2t_loss
            + diff_condition_recon_t2i_loss
        )
        diff_loss = diff_objective_i2t_loss + diff_objective_t2i_loss

        if getattr(self, 'diffusion_noise_only', False):
            gen_text = None
            gen_img = None
            cycle_img_raw_loss = zero
            cycle_img_loss = zero
            cycle_ramp = zero
            gen_answer_loss = zero
            gen_answer_i2t_loss = zero
            gen_answer_t2i_loss = zero
            answer_round_ready = (
                round_idx is None
                or round_idx >= int(self.gen_answer_start_round)
            )
            disc_round_ready = (
                round_idx is not None
                and round_idx >= int(self.disc_start_round)
                and (
                    float(self.lambda_disc_kd) > 0
                    or float(self.lambda_text_match) > 0
                )
            )
            need_generated = (
                (self.lambda_gen_answer > 0 and answer_round_ready)
                or disc_round_ready
                or asymmetric_cycle_enabled
            )
            if need_generated and diffusion_direction in ('both', 'i2t'):
                gen_text = self.img_to_text_diff.forward_generate_grad(
                    img_f,
                    self.fusion_prototype,
                    steps=self.gen_answer_steps,
                    prior=text_prior_train,
                    proto_correction_eta=text_eta_train,
                    intent=intent_i2t,
                    question_condition=question_condition,
                )
            if need_generated and diffusion_direction in ('both', 't2i'):
                gen_img = self.text_to_img_diff.forward_generate_grad(
                    text_f,
                    self.fusion_prototype,
                    steps=self.gen_answer_steps,
                    prior=img_prior_train,
                    proto_correction_eta=img_eta_train,
                    intent=intent_t2i,
                )
            if self.lambda_gen_answer > 0 and answer_round_ready:
                (
                    gen_answer_loss,
                    gen_answer_i2t_loss,
                    gen_answer_t2i_loss,
                ) = self._generated_answer_loss(
                    labels_soft,
                    img_f,
                    text_f,
                    gen_text=gen_text,
                    gen_img=gen_img,
                )
            disc_losses = self._generated_discriminative_loss(
                img_f,
                text_f,
                gen_text=gen_text,
                gen_img=gen_img,
                round_idx=round_idx,
            )
            cycle_round_ready = (
                asymmetric_cycle_enabled
                and gen_text is not None
                and (
                    round_idx is None
                    or round_idx >= int(self.asymmetric_cycle_start_round)
                )
            )
            if cycle_round_ready:
                inverse_states = [
                    (parameter, parameter.requires_grad)
                    for parameter in self.text_to_img_diff.parameters()
                ]
                for parameter, _ in inverse_states:
                    parameter.requires_grad_(False)
                try:
                    gen_img_cycle = self.text_to_img_diff.forward_generate_grad(
                        gen_text,
                        self.fusion_prototype,
                        steps=self.gen_answer_steps,
                        prior=None,
                        proto_correction_eta=None,
                        intent=None,
                    )
                finally:
                    for parameter, requires_grad in inverse_states:
                        parameter.requires_grad_(requires_grad)

                normalize_img = getattr(
                    self.text_to_img_diff,
                    'normalize_feature',
                    lambda value: value,
                )
                cycle_target = normalize_img(img_f).detach().float()
                cycle_prediction = normalize_img(gen_img_cycle).float()
                cycle_img_raw_loss = (
                    1.0
                    - F.cosine_similarity(
                        cycle_prediction, cycle_target, dim=-1
                    ).mean()
                )
                warmup_rounds = int(self.asymmetric_cycle_warmup_rounds)
                if warmup_rounds <= 0 or round_idx is None:
                    cycle_ramp = cycle_img_raw_loss.new_tensor(1.0)
                else:
                    ramp_value = min(
                        1.0,
                        (
                            round_idx - self.asymmetric_cycle_start_round + 1
                        ) / warmup_rounds,
                    )
                    cycle_ramp = cycle_img_raw_loss.new_tensor(ramp_value)
                cycle_img_loss = cycle_ramp * cycle_img_raw_loss
            return {
                'diff_loss': diff_loss,
                'diff_noise_loss': diff_noise_loss,
                'diff_noise_i2t_loss': diff_noise_i2t_loss,
                'diff_noise_t2i_loss': diff_noise_t2i_loss,
                'diff_condition_contrast_loss': diff_condition_loss,
                'diff_condition_contrast_i2t_loss': diff_condition_i2t_loss,
                'diff_condition_contrast_t2i_loss': diff_condition_t2i_loss,
                'diff_condition_recon_loss': diff_condition_recon_loss,
                'diff_condition_recon_i2t_loss': (
                    diff_condition_recon_i2t_loss
                ),
                'diff_condition_recon_t2i_loss': (
                    diff_condition_recon_t2i_loss
                ),
                'anchor_loss': zero,
                'anchor_text_loss': zero,
                'anchor_img_loss': zero,
                'cycle_loss': cycle_img_loss,
                'cycle_img_loss': cycle_img_loss,
                'cycle_text_loss': zero,
                'cycle_img_raw_loss': cycle_img_raw_loss,
                'cycle_ramp': cycle_ramp,
                'asym_inverse_diff_loss': diff_objective_t2i_loss,
                'gen_answer_loss': gen_answer_loss,
                'gen_answer_i2t_loss': gen_answer_i2t_loss,
                'gen_answer_t2i_loss': gen_answer_t2i_loss,
                'intent_loss': zero,
                'intent_align_loss': zero,
                **disc_losses,
            }

        intent_loss = zero
        if self.use_question_intent_latent and self.lambda_intent > 0:
            if intent_logits_img is not None:
                intent_loss = intent_loss + (
                    F.binary_cross_entropy_with_logits(
                        intent_logits_img.float(), labels_soft.float()
                    ) * self.num_classes
                )
            if intent_logits_text is not None:
                intent_loss = intent_loss + (
                    F.binary_cross_entropy_with_logits(
                        intent_logits_text.float(), labels_soft.float()
                    ) * self.num_classes
                )

        intent_align_loss = zero
        if self.use_question_intent_latent and self.use_proto_intent_teacher:
            intent_align_loss = intent_align_loss + self._proto_intent_teacher_loss(
                intent_logits_img, text_f, self.text_prototype
            )
            intent_align_loss = intent_align_loss + self._proto_intent_teacher_loss(
                intent_logits_text, img_f, self.img_prototype
            )

        # Reuse one differentiable DDIM sample per direction for anchor, cycle,
        # generated-answer, and discriminative distillation losses. Separate
        # samplings would start from different noise and send inconsistent
        # gradient targets to the generator.
        gen_text = self.img_to_text_diff.forward_generate_grad(
            img_f, self.fusion_prototype, prior=text_prior_train,
            proto_correction_eta=text_eta_train, intent=intent_i2t,
            question_condition=question_condition,
        )
        gen_img = self.text_to_img_diff.forward_generate_grad(
            text_f, self.fusion_prototype, prior=img_prior_train,
            proto_correction_eta=img_eta_train, intent=intent_t2i,
        )

        # Prototype anchor loss: keep generated features near dynamic prior.
        # Weighted by self.lambda_anchor (ablation: --lambda_anchor 0 disables).
        normalize_text = getattr(
            self.img_to_text_diff, 'normalize_feature', lambda value: value
        )
        normalize_img = getattr(
            self.text_to_img_diff, 'normalize_feature', lambda value: value
        )
        anchor_text_loss = zero
        anchor_img_loss = zero
        if self.lambda_anchor > 0 and text_prior_train is not None:
            text_prior_target = normalize_text(text_prior_train)
            anchor_text_loss = F.mse_loss(gen_text, text_prior_target)
        if self.lambda_anchor > 0 and img_prior_train is not None:
            img_prior_target = normalize_img(img_prior_train)
            anchor_img_loss = F.mse_loss(gen_img, img_prior_target)
        anchor_loss = anchor_text_loss + anchor_img_loss
        diff_loss = diff_loss + self.lambda_anchor * anchor_loss

        # img → gen_text → gen_img_cycle ≈ img
        gen_img_cycle = self.text_to_img_diff.forward_generate_grad(
            gen_text, self.fusion_prototype, prior=img_prior_train,
            proto_correction_eta=img_eta_train, intent=intent_t2i,
        )
        img_cycle_target = normalize_img(img_f)
        cycle_img = F.mse_loss(gen_img_cycle, img_cycle_target)

        # text → gen_img → gen_text_cycle ≈ text
        gen_text_cycle = self.img_to_text_diff.forward_generate_grad(
            gen_img, self.fusion_prototype, prior=text_prior_train,
            proto_correction_eta=text_eta_train, intent=intent_i2t,
        )
        text_cycle_target = normalize_text(text_f)
        cycle_text = F.mse_loss(gen_text_cycle, text_cycle_target)

        cycle_loss = cycle_img + cycle_text

        disc_losses = self._generated_discriminative_loss(
            img_f,
            text_f,
            gen_text=gen_text,
            gen_img=gen_img,
            round_idx=round_idx,
        )

        (
            gen_answer_loss,
            gen_answer_i2t_loss,
            gen_answer_t2i_loss,
        ) = self._generated_answer_loss(
            labels_soft,
            img_f,
            text_f,
            gen_text=gen_text,
            gen_img=gen_img,
        )

        return {
            'diff_loss': diff_loss,
            'diff_noise_loss': diff_noise_loss,
            'diff_noise_i2t_loss': diff_noise_i2t_loss,
            'diff_noise_t2i_loss': diff_noise_t2i_loss,
            'diff_condition_contrast_loss': diff_condition_loss,
            'diff_condition_contrast_i2t_loss': diff_condition_i2t_loss,
            'diff_condition_contrast_t2i_loss': diff_condition_t2i_loss,
            'diff_condition_recon_loss': diff_condition_recon_loss,
            'diff_condition_recon_i2t_loss': diff_condition_recon_i2t_loss,
            'diff_condition_recon_t2i_loss': diff_condition_recon_t2i_loss,
            'anchor_loss': anchor_loss,
            'anchor_text_loss': anchor_text_loss,
            'anchor_img_loss': anchor_img_loss,
            'cycle_loss': cycle_loss,
            'cycle_img_loss': cycle_img,
            'cycle_text_loss': cycle_text,
            'cycle_img_raw_loss': cycle_img,
            'cycle_ramp': cycle_loss.new_tensor(1.0),
            'asym_inverse_diff_loss': zero,
            'gen_answer_loss': gen_answer_loss,
            'gen_answer_i2t_loss': gen_answer_i2t_loss,
            'gen_answer_t2i_loss': gen_answer_t2i_loss,
            'intent_loss': intent_loss,
            'intent_align_loss': intent_align_loss,
            **disc_losses,
        }

    def no_weight_decay(self):
        """Return parameter names that should not have weight decay."""
        return {'clip_logits_scale'}
