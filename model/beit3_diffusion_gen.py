"""Lightweight conditional diffusion generator for cross-modal feature generation.

Designed for BEiT3 768-dim CLS token features. Uses MLP denoiser (not U-Net)
for efficiency, with adaptive gated condition injection balancing local features
and global fusion prototypes.

Components:
- MLPDenoiser: Time-conditioned MLP that predicts noise ε
- AdaptiveGatedCondition: Learns α ∈ [0,1] to balance local vs global context
- CrossModalDiffusionGenerator: Full pipeline (condition → DDPM/DDIM → feature)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gamma_crd.ddpm import GaussianDiffusion
from .flow_matching import FlowMatchingLoss, FlowEulerSampler


class MLPDenoiser(nn.Module):
    """Time-conditioned MLP noise predictor for 1D feature vectors.

    Args:
        feat_dim: Feature dimension (768 for BEiT3).
        time_emb_dim: Time embedding dimension.
        hidden_dim: MLP hidden dimension.
    """

    def __init__(
        self,
        feat_dim=768,
        time_emb_dim=256,
        hidden_dim=1024,
        use_intent_film=False,
        use_concat_condition=False,
        noise_skip_coefficients=None,
    ):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        input_dim = feat_dim + time_emb_dim
        if use_concat_condition:
            input_dim += feat_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feat_dim),
        )
        self.feat_dim = feat_dim
        self.time_emb_dim = time_emb_dim
        self.use_intent_film = use_intent_film
        self.use_concat_condition = use_concat_condition
        self.use_noise_skip = noise_skip_coefficients is not None
        if self.use_noise_skip:
            coefficients = torch.as_tensor(
                noise_skip_coefficients, dtype=torch.float32
            ).flatten()
            self.register_buffer(
                'noise_skip_coefficients', coefficients, persistent=False
            )
            # Begin at the analytic Gaussian-score baseline
            # eps_hat=sqrt(1-alpha_bar_t)*x_t. The residual MLP then only has
            # to learn the non-Gaussian and cross-modal correction.
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            self.noise_skip_coefficients = None
        if use_intent_film:
            self.intent_film = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim * 2),
            )
            # Zero-init keeps the initial denoiser exactly equivalent to the
            # pre-FiLM model: scale=0 and shift=0 at step 0.
            nn.init.zeros_(self.intent_film[-1].weight)
            nn.init.zeros_(self.intent_film[-1].bias)

    def _sinusoidal_emb(self, t):
        """Sinusoidal time embedding."""
        half_dim = self.time_emb_dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(
            torch.arange(half_dim, device=t.device, dtype=torch.float) * -emb
        )
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if self.time_emb_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

    def _split_condition(self, condition):
        """Allow GaussianDiffusion to pass (condition, intent) unchanged."""
        intent = None
        if isinstance(condition, (tuple, list)):
            condition, intent = condition
        elif isinstance(condition, dict):
            intent = condition.get('intent')
            condition = condition.get('condition')
        return condition, intent

    def forward(self, x_t, t, condition=None):
        """Predict noise ε.

        Args:
            x_t: (B, C, 1) noisy features at timestep t.
            t: (B,) integer timesteps.
            condition: (B, C, 1) optional conditioning.

        Returns:
            (B, C, 1) predicted noise.
        """
        condition, intent = self._split_condition(condition)
        t_emb = self._sinusoidal_emb(t)
        t_emb = self.time_mlp(t_emb)
        x_flat = x_t.squeeze(-1)  # (B, C)
        if self.use_concat_condition:
            condition_flat = (
                torch.zeros_like(x_flat)
                if condition is None else condition.squeeze(-1)
            )
            model_input = torch.cat(
                [x_flat, condition_flat, t_emb], dim=-1
            )
        else:
            inp = x_flat
            if condition is not None:
                inp = inp + condition.squeeze(-1)
            model_input = torch.cat([inp, t_emb], dim=-1)
        h = self.net[1](self.net[0](model_input))
        if self.use_intent_film and intent is not None:
            if intent.dim() == 3:
                intent = intent.squeeze(-1)
            scale, shift = self.intent_film(intent.to(h.dtype)).chunk(2, dim=-1)
            h = h * (1.0 + scale) + shift
        h = self.net[3](self.net[2](h))
        noise_pred = self.net[4](h)
        if self.use_noise_skip:
            skip_scale = self.noise_skip_coefficients[t].to(
                device=x_flat.device, dtype=x_flat.dtype
            ).unsqueeze(-1)
            noise_pred = noise_pred + skip_scale * x_flat
        return noise_pred.unsqueeze(-1)  # (B, C, 1)


class AdaptiveGatedCondition(nn.Module):
    """Adaptive gating between local feature and global prototype context.

    α = σ(W · h_local) determines trust:
    - α → 1: local feature uncertain, rely on global prototypes
    - α → 0: local feature confident, rely on local information

    Uses cross-attention to query ALL class prototypes (no hard label needed
    at inference), then gates the context with learned α.

    Args:
        feat_dim: Feature dimension (768 for BEiT3).
        num_heads: Number of attention heads for cross-attention.
    """

    def __init__(self, feat_dim=768, num_heads=8, disable_adaptive_gating=False):
        super().__init__()
        self.feat_dim = feat_dim
        # Ablation: when True, alpha is fixed at 0.5 instead of learned.
        self.disable_adaptive_gating = disable_adaptive_gating

        # Gate: confidence scalar α ∈ [0, 1]
        self.gate = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4),
            nn.SiLU(),
            nn.Linear(feat_dim // 4, 1),
            nn.Sigmoid(),
        )

        # Cross-attention: local queries all class prototypes
        self.cross_attn = nn.MultiheadAttention(
            feat_dim, num_heads=num_heads, batch_first=True,
        )
        self.proto_proj = nn.Linear(feat_dim, feat_dim)
        self.intent_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.SiLU(),
            nn.Linear(feat_dim, feat_dim),
        )
        # Explicit question pathway used by A1.  It is kept separate from
        # ``h_local`` so image-only inference remains exactly question-free
        # when no question vector is supplied.
        self.question_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.SiLU(),
            nn.Linear(feat_dim, feat_dim),
        )

        # Final condition MLP: concat(local, α * context) → condition
        self.cond_mlp = nn.Sequential(
            nn.Linear(feat_dim * 2, feat_dim),
            nn.SiLU(),
            nn.Linear(feat_dim, feat_dim),
        )

    def forward(self, h_local, p_fusion, intent=None,
                question_condition=None):
        """Build conditioning vector from local feature and global prototypes.

        Args:
            h_local: (B, feat_dim) — available modality feature.
            p_fusion: (num_classes, feat_dim) — global fusion prototypes.
            question_condition: (B, feat_dim), optional question feature used
                only as an explicit diffusion condition.

        Returns:
            condition: (B, feat_dim) conditioning for diffusion.
            alpha: (B, 1) gate values for logging/analysis.
        """
        B = h_local.size(0)
        h_cond = h_local
        if intent is not None:
            intent = intent.to(device=h_local.device, dtype=h_local.dtype)
            h_cond = h_cond + self.intent_proj(intent)
        if question_condition is not None:
            question_condition = question_condition.to(
                device=h_local.device, dtype=h_local.dtype
            )
            h_cond = h_cond + self.question_proj(question_condition)

        # Compute gate. Ablation: --disable_adaptive_gating fixes alpha=0.5.
        if self.disable_adaptive_gating:
            alpha = torch.full(
                (B, 1), 0.5, device=h_local.device, dtype=h_local.dtype,
            )
        else:
            alpha = self.gate(h_cond)  # (B, 1)

        # Cross-attention: query all class prototypes
        p_proj = self.proto_proj(p_fusion)  # (C, D)
        h_q = h_cond.unsqueeze(1)  # (B, 1, D)
        p_kv = p_proj.unsqueeze(0).expand(B, -1, -1)  # (B, C, D)
        context, _ = self.cross_attn(h_q, p_kv, p_kv)  # (B, 1, D)
        context = context.squeeze(1)  # (B, D)

        # Gated fusion
        c_total = self.cond_mlp(
            torch.cat([h_cond, alpha * context], dim=-1)
        )
        return c_total, alpha


class CrossModalDiffusionGenerator(nn.Module):
    """Conditional diffusion generator for cross-modal feature generation.

    Uses MLPDenoiser + AdaptiveGatedCondition + GaussianDiffusion.
    Supports both DDPM training and DDIM inference.

    Args:
        feat_dim: Feature dimension (768 for BEiT3).
        num_timesteps: Number of diffusion timesteps.
        ddim_steps: Number of DDIM sampling steps for inference.
        schedule: Noise schedule ('cosine' or 'linear').
    """

    def __init__(
        self,
        feat_dim=768,
        num_timesteps=100,
        ddim_steps=20,
        schedule='cosine',
        disable_adaptive_gating=False,
        use_flow_matching=False,
        fm_steps=4,
        denoiser_hidden_dim=1024,
        use_bridge_flow=False,
        bridge_noise_scale=0.0,
        use_intent_film=False,
        use_concat_condition=False,
        use_noise_skip=False,
        condition_contrast_weight=0.0,
        condition_contrast_margin=0.02,
        condition_recon_weight=0.0,
        feature_norm='none',
        train_t_max=None,
        strict_prior_timestep=False,
        prior_start_t=None,
        sample_clip_value=1.0,
        use_light_mlp=False,
        sample_noise_start=False,
    ):
        super().__init__()
        self.use_light_mlp = bool(use_light_mlp)
        self.sample_noise_start = bool(sample_noise_start)
        self.diffusion = GaussianDiffusion(
            num_timesteps=num_timesteps, schedule=schedule,
        )
        noise_skip_coefficients = (
            self.diffusion.register['sqrt_one_minus_alphas_cumprod']
            if use_noise_skip else None
        )
        self.denoiser = MLPDenoiser(
            feat_dim,
            hidden_dim=denoiser_hidden_dim,
            use_intent_film=use_intent_film,
            use_concat_condition=use_concat_condition,
            noise_skip_coefficients=noise_skip_coefficients,
        )
        self.denoiser_hidden_dim = denoiser_hidden_dim
        self.use_intent_film = use_intent_film
        self.use_concat_condition = use_concat_condition
        self.use_noise_skip = bool(use_noise_skip)
        self.condition_contrast_weight = float(condition_contrast_weight)
        self.condition_contrast_margin = float(condition_contrast_margin)
        self.condition_recon_weight = float(condition_recon_weight)
        self.feature_norm = str(feature_norm).lower()
        if self.feature_norm not in ('none', 'layernorm', 'l2'):
            raise ValueError(
                f'Unknown diffusion feature norm: {self.feature_norm}'
            )
        self.train_t_max = (
            None if train_t_max is None or int(train_t_max) < 0
            else int(train_t_max)
        )
        self.strict_prior_timestep = bool(strict_prior_timestep)
        self.prior_start_t = (
            None if prior_start_t is None or int(prior_start_t) < 0
            else int(prior_start_t)
        )
        self.sample_clip_value = (
            None if sample_clip_value is None or float(sample_clip_value) <= 0
            else float(sample_clip_value)
        )
        self.gated_condition = AdaptiveGatedCondition(
            feat_dim, disable_adaptive_gating=disable_adaptive_gating,
        )
        self.ddim_steps = ddim_steps
        self.feat_dim = feat_dim

        # Flow Matching mode (reuses MLPDenoiser, changes loss + sampler)
        self.use_flow_matching = use_flow_matching
        self.use_bridge_flow = use_bridge_flow
        self.bridge_noise_scale = bridge_noise_scale
        if use_flow_matching:
            self.fm_loss = FlowMatchingLoss()
            self.fm_sampler = FlowEulerSampler(num_steps=fm_steps)
            self.fm_grad_sampler = FlowEulerSampler(num_steps=min(fm_steps, 5))

        # Light non-diffusion generator (mechanism ablation): an MLP
        # regression head on the same gated condition, trained with MSE.
        self.mlp_head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 2),
            nn.SiLU(),
            nn.Linear(feat_dim // 2, feat_dim),
        )

    def normalize_feature(self, feature):
        """Map BEiT3 features to the diffusion training/sampling space."""
        if feature is None or self.feature_norm == 'none':
            return feature
        feature_f = feature.float()
        if self.feature_norm == 'layernorm':
            normalized = F.layer_norm(feature_f, (self.feat_dim,))
        else:
            normalized = F.normalize(feature_f, dim=-1)
        return normalized.to(feature.dtype)

    @staticmethod
    def _mismatched_indices(feature):
        """Choose a clearly different in-batch condition for each sample."""
        batch_size = feature.size(0)
        if batch_size < 2:
            return torch.arange(batch_size, device=feature.device)
        normalized = F.normalize(feature.detach().float(), dim=-1)
        similarity = normalized @ normalized.transpose(0, 1)
        similarity.fill_diagonal_(float('inf'))
        return similarity.argmin(dim=1)

    def forward_train(
        self, h_available, h_target, p_fusion, prior=None, intent=None,
        question_condition=None, t=None, noise=None,
    ):
        """Training: DDPM noise prediction OR Flow Matching velocity loss.

        Args:
            h_available: (B, feat_dim) — the modality we have.
            h_target: (B, feat_dim) — the modality to generate (ground truth).
            p_fusion: (num_classes, feat_dim) — global fusion prototypes.

        Returns:
            dict with 'diff_loss', 'reconstructed', 'alpha'.
        """
        h_available = self.normalize_feature(h_available)
        h_target = self.normalize_feature(h_target)
        p_fusion = self.normalize_feature(p_fusion)
        prior = self.normalize_feature(prior)
        intent = self.normalize_feature(intent)
        question_condition = self.normalize_feature(question_condition)

        # Build condition (no label needed)
        condition, alpha = self.gated_condition(
            h_available, p_fusion, intent=intent,
            question_condition=question_condition,
        )
        condition_target = h_target.detach()
        if self.use_light_mlp:
            pred = self.mlp_head(condition)
            return {
                'diff_loss': F.mse_loss(pred, condition_target),
                'reconstructed': pred,
                'alpha': alpha,
            }
        condition_recon_loss = F.mse_loss(condition, condition_target)
        condition_target_cosine = F.cosine_similarity(
            condition, condition_target, dim=-1
        ).mean()

        # Reshape for Conv1d: (B, C, 1)
        h_target_t = h_target.unsqueeze(-1)
        condition_t = condition.unsqueeze(-1)
        denoise_condition = (
            (condition_t, intent) if intent is not None else condition_t
        )
        prior_t = prior.unsqueeze(-1) if prior is not None else None

        if self.use_flow_matching:
            if self.use_bridge_flow and prior_t is not None:
                # Bridge Flow: prototype prior -> target modality feature
                diff_loss, _ = self.fm_loss.bridge_training_loss(
                    self.denoiser, prior_t, h_target_t,
                    condition=denoise_condition,
                    num_timesteps=self.diffusion.num_timesteps,
                    noise_scale=self.bridge_noise_scale,
                )
            else:
                # Flow Matching: predict velocity v = ε - x_0
                diff_loss, _ = self.fm_loss.training_loss(
                    self.denoiser, h_target_t, condition=denoise_condition,
                    num_timesteps=self.diffusion.num_timesteps,
                )
            noise_loss = diff_loss
            condition_contrast_loss = diff_loss.new_zeros(())
        else:
            # DDPM: predict noise ε
            use_condition_contrast = (
                self.condition_contrast_weight > 0
                and h_available.size(0) > 1
            )
            if use_condition_contrast:
                noise_loss, noise_target, details = (
                    self.diffusion.training_loss(
                        self.denoiser,
                        h_target_t,
                        condition=denoise_condition,
                        t=t,
                        noise=noise,
                        t_max=self.train_t_max,
                        return_details=True,
                    )
                )
                mismatch = self._mismatched_indices(h_available)
                mismatched_intent = (
                    None if intent is None else intent[mismatch]
                )
                negative_condition, _ = self.gated_condition(
                    h_available[mismatch],
                    p_fusion,
                    intent=mismatched_intent,
                    question_condition=(
                        None
                        if question_condition is None
                        else question_condition[mismatch]
                    ),
                )
                negative_condition_t = negative_condition.unsqueeze(-1)
                negative_denoise_condition = (
                    (negative_condition_t, mismatched_intent)
                    if mismatched_intent is not None
                    else negative_condition_t
                )
                negative_noise_pred = self.denoiser(
                    details['x_t'],
                    details['t'],
                    condition=negative_denoise_condition,
                )
                paired_mse = (
                    (details['noise_pred'] - noise_target)
                    .square()
                    .flatten(1)
                    .mean(dim=1)
                )
                negative_mse = (
                    (negative_noise_pred - noise_target)
                    .square()
                    .flatten(1)
                    .mean(dim=1)
                )
                condition_contrast_loss = F.relu(
                    self.condition_contrast_margin
                    + paired_mse
                    - negative_mse
                ).mean()
                diff_loss = (
                    noise_loss
                    + self.condition_contrast_weight
                    * condition_contrast_loss
                )
            else:
                noise_loss, _ = self.diffusion.training_loss(
                    self.denoiser,
                    h_target_t,
                    condition=denoise_condition,
                    t=t,
                    noise=noise,
                    t_max=self.train_t_max,
                )
                condition_contrast_loss = noise_loss.new_zeros(())
                diff_loss = noise_loss
        diff_loss = (
            diff_loss
            + self.condition_recon_weight * condition_recon_loss
        )

        return {
            'diff_loss': diff_loss,
            'noise_loss': noise_loss,
            'condition_contrast_loss': condition_contrast_loss,
            'condition_recon_loss': condition_recon_loss,
            'condition_target_cosine': condition_target_cosine,
            'reconstructed': None,
            'alpha': alpha,
        }

    @torch.no_grad()
    def forward_generate(
        self, h_available, p_fusion, prior=None, proto_correction_eta=None,
        intent=None, question_condition=None,
    ):
        """Inference: DDIM (DDPM mode) or Euler (Flow Matching mode) sampling.

        Args:
            h_available: (B, feat_dim) — available modality feature.
            p_fusion: (num_classes, feat_dim) — global fusion prototypes.
            prior: (B, feat_dim) optional prototype prior to start from
                   instead of random noise.

        Returns:
            generated: (B, feat_dim) generated feature.
        """
        h_available = self.normalize_feature(h_available)
        p_fusion = self.normalize_feature(p_fusion)
        prior = self.normalize_feature(prior)
        intent = self.normalize_feature(intent)
        question_condition = self.normalize_feature(question_condition)
        condition, alpha = self.gated_condition(
            h_available, p_fusion, intent=intent,
            question_condition=question_condition,
        )
        if self.use_light_mlp:
            return self.mlp_head(condition)
        B = h_available.size(0)
        device = h_available.device
        condition_t = condition.unsqueeze(-1)
        denoise_condition = (
            (condition_t, intent) if intent is not None else condition_t
        )

        prior_t = prior.unsqueeze(-1) if prior is not None else None

        if self.use_flow_matching:
            if self.use_bridge_flow and prior_t is not None:
                generated = self.fm_sampler.sample_bridge(
                    self.denoiser, prior_t, condition=denoise_condition,
                    num_timesteps=self.diffusion.num_timesteps,
                    num_steps=self.fm_sampler.num_steps,
                )
            else:
                generated = self.fm_sampler.sample(
                    self.denoiser,
                    shape=(B, self.feat_dim, 1),
                    condition=denoise_condition,
                    device=device,
                    x_start=prior_t,
                    num_timesteps=self.diffusion.num_timesteps,
                )
        else:
            generated = self.diffusion.ddim_sample(
                self.denoiser,
                shape=(B, self.feat_dim, 1),
                condition=denoise_condition,
                device=device,
                ddim_timesteps=self.ddim_steps,
                x_start=prior_t,
                proto_prior=prior_t,
                proto_correction_eta=proto_correction_eta,
                strict_prior_timestep=self.strict_prior_timestep,
                prior_start_t=self.prior_start_t,
                clip_value=self.sample_clip_value,
                noise_start=self.sample_noise_start,
            )
        return generated.squeeze(-1)  # (B, feat_dim)

    def forward_generate_grad(
        self, h_available, p_fusion, steps=None, prior=None,
        proto_correction_eta=None, intent=None, question_condition=None,
    ):
        """Differentiable sampling for cycle consistency training.

        Uses fewer steps for efficiency. Gradients flow through both the
        gated condition and the denoiser.

        Args:
            h_available: (B, feat_dim) — available modality feature.
            p_fusion: (num_classes, feat_dim) — global fusion prototypes.
            steps: Number of sampling steps (DDIM) or override for FM.

        Returns:
            generated: (B, feat_dim) generated feature (with grad).
        """
        h_available = self.normalize_feature(h_available)
        p_fusion = self.normalize_feature(p_fusion)
        prior = self.normalize_feature(prior)
        intent = self.normalize_feature(intent)
        question_condition = self.normalize_feature(question_condition)
        condition, alpha = self.gated_condition(
            h_available, p_fusion, intent=intent,
            question_condition=question_condition,
        )
        if self.use_light_mlp:
            return self.mlp_head(condition)
        B = h_available.size(0)
        device = h_available.device
        condition_t = condition.unsqueeze(-1)
        denoise_condition = (
            (condition_t, intent) if intent is not None else condition_t
        )
        prior_t = prior.unsqueeze(-1) if prior is not None else None

        if self.use_flow_matching:
            if self.use_bridge_flow and prior_t is not None:
                generated = self.fm_grad_sampler.sample_bridge_with_grad(
                    self.denoiser, prior_t, condition=denoise_condition,
                    num_timesteps=self.diffusion.num_timesteps,
                    num_steps=steps if steps is not None else self.fm_grad_sampler.num_steps,
                )
            else:
                generated = self.fm_grad_sampler.sample_with_grad(
                    self.denoiser,
                    shape=(B, self.feat_dim, 1),
                    condition=denoise_condition,
                    device=device,
                    num_timesteps=self.diffusion.num_timesteps,
                    num_steps=steps if steps is not None else self.fm_grad_sampler.num_steps,
                    x_start=prior_t,
                )
        else:
            if steps is None:
                steps = min(5, self.ddim_steps)
            generated = self.diffusion.ddim_sample_with_grad(
                self.denoiser,
                shape=(B, self.feat_dim, 1),
                condition=denoise_condition,
                device=device,
                ddim_timesteps=steps,
                x_start=prior_t,
                proto_prior=prior_t,
                proto_correction_eta=proto_correction_eta,
                strict_prior_timestep=self.strict_prior_timestep,
                prior_start_t=self.prior_start_t,
                clip_value=self.sample_clip_value,
            )
        return generated.squeeze(-1)  # (B, feat_dim)
