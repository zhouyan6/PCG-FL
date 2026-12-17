# -*- coding: utf-8 -*-
"""
Denoising Diffusion Probabilistic Model (DDPM) for missing modality recovery.

Implements the forward (noising) and reverse (denoising) processes used by
γ-CRD. Unlike the score-based diffusion (IMDer), DDPM explicitly parameterizes
the noise ε at each timestep and uses a discrete schedule.

Reference: Ho et al., "Denoising Diffusion Probabilistic Models", NeurIPS 2020
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GaussianDiffusion:
    """DDPM noise schedule and sampling.

    Args:
        num_timesteps: number of diffusion timesteps T.
        schedule: noise schedule type ('linear' or 'cosine').
    """

    def __init__(self, num_timesteps=1000, schedule='linear'):
        self.num_timesteps = num_timesteps

        if schedule == 'linear':
            # β linearly from β_start to β_end
            beta_start = 1e-4
            beta_end = 0.02
            betas = np.linspace(beta_start, beta_end, num_timesteps, dtype=np.float64)
        elif schedule == 'cosine':
            betas = self._cosine_schedule(num_timesteps)
        else:
            raise ValueError(f'Unknown schedule: {schedule}')

        betas = torch.as_tensor(np.array(betas, dtype=np.float64)).float()
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.register = {
            'betas': betas,
            'alphas': alphas,
            'alphas_cumprod': alphas_cumprod,
            'alphas_cumprod_prev': alphas_cumprod_prev,
            'sqrt_alphas_cumprod': torch.sqrt(alphas_cumprod),
            'sqrt_one_minus_alphas_cumprod': torch.sqrt(1.0 - alphas_cumprod),
            'sqrt_recip_alphas_cumprod': torch.sqrt(1.0 / alphas_cumprod),
            'sqrt_recipm1_alphas_cumprod': torch.sqrt(1.0 / alphas_cumprod - 1),
            'posterior_variance': (
                betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
            ),
        }

    @staticmethod
    def _cosine_schedule(timesteps, s=0.008):
        steps = timesteps + 1
        x = np.linspace(0, timesteps, steps, dtype=np.float64)
        alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return np.clip(betas, 0, 0.999)

    def get(self, key, t, device=None):
        """Get schedule value at timestep(s) t."""
        buf = self.register[key]
        if device is not None:
            buf = buf.to(device)
        elif isinstance(t, torch.Tensor) and t.is_cuda:
            buf = buf.to(t.device)
        return buf[t]

    def q_sample(self, x_0, t, noise=None, device=None):
        """Forward process: sample x_t from q(x_t | x_0).

        x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε

        Args:
            x_0: clean data, (B, C, L) or (B, L, C).
            t: timestep indices, (B,) or scalar.
            noise: optional pre-generated noise.
            device: target device.

        Returns:
            x_t: noised data, same shape as x_0.
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_alpha = self.get('sqrt_alphas_cumprod', t, device=device)
        sqrt_one_minus_alpha = self.get('sqrt_one_minus_alphas_cumprod', t, device=device)

        # Reshape for broadcasting: (B, 1, 1, ...) or (1,) for scalar t
        while sqrt_alpha.dim() < x_0.dim():
            sqrt_alpha = sqrt_alpha.unsqueeze(-1)
            sqrt_one_minus_alpha = sqrt_one_minus_alpha.unsqueeze(-1)

        return sqrt_alpha * x_0 + sqrt_one_minus_alpha * noise

    def training_loss(
        self, model, x_0, condition=None, device=None,
        t=None, noise=None, t_max=None, return_details=False,
    ):
        """Compute simplified DDPM training loss (predict noise ε).

        L = E_{t,x_0,ε} [|| ε - ε_θ(x_t, t, c) ||^2]

        Args:
            model: noise prediction network ε_θ.
            x_0: clean features, (B, C, L).
            condition: optional conditioning, (B, C, L).
            device: target device.

        Returns:
            loss: MSE between predicted and true noise.
            noise: the ground truth noise (for debugging).
        """
        B = x_0.size(0)
        if t is None:
            high = self.num_timesteps
            if t_max is not None and int(t_max) >= 0:
                high = min(high, int(t_max) + 1)
            high = max(high, 1)
            t = torch.randint(0, high, (B,), device=x_0.device)
        else:
            t = torch.as_tensor(t, device=x_0.device, dtype=torch.long)
            if t.dim() == 0:
                t = t.expand(B)
            if t.shape != (B,):
                raise ValueError(
                    f't must have shape ({B},), got {tuple(t.shape)}'
                )

        if noise is None:
            noise = torch.randn_like(x_0)
        else:
            noise = noise.to(device=x_0.device, dtype=x_0.dtype)
            if noise.shape != x_0.shape:
                raise ValueError(
                    f'noise must have shape {tuple(x_0.shape)}, '
                    f'got {tuple(noise.shape)}'
                )
        x_t = self.q_sample(x_0, t, noise=noise, device=device)

        # Model predicts noise
        noise_pred = model(x_t, t, condition=condition)

        loss = F.mse_loss(noise_pred, noise)
        if return_details:
            return loss, noise, {
                't': t,
                'x_t': x_t,
                'noise_pred': noise_pred,
            }
        return loss, noise

    @torch.no_grad()
    def p_sample(self, model, x_t, t_index, condition=None, device=None):
        """Single reverse step: sample x_{t-1} from p_θ(x_{t-1} | x_t).

        Args:
            model: noise prediction network ε_θ.
            x_t: noisy features at timestep t, (B, C, L).
            t_index: scalar timestep.
            condition: optional conditioning.
            device: target device.

        Returns:
            x_{t-1}: less noisy features, same shape.
        """
        B = x_t.size(0)
        t = torch.full((B,), t_index, device=x_t.device, dtype=torch.long)

        # Predict noise
        noise_pred = model(x_t, t, condition=condition)

        # Get schedule values at t
        beta_t = self.get('betas', t_index, device=x_t.device).unsqueeze(-1).unsqueeze(-1)
        sqrt_recip_alpha = self.get('sqrt_recip_alphas_cumprod', t_index, device=x_t.device).unsqueeze(-1).unsqueeze(-1)
        sqrt_recipm1_alpha = self.get('sqrt_recipm1_alphas_cumprod', t_index, device=x_t.device).unsqueeze(-1).unsqueeze(-1)

        # Model mean
        model_mean = sqrt_recip_alpha * x_t - sqrt_recipm1_alpha * noise_pred

        if t_index == 0:
            return model_mean
        else:
            posterior_var = self.get('posterior_variance', t_index, device=x_t.device)
            posterior_var = posterior_var.view(1, 1, 1)
            noise = torch.randn_like(x_t)
            return model_mean + torch.sqrt(posterior_var) * noise

    @torch.no_grad()
    def p_sample_loop(self, model, shape, condition=None, device=None,
                      t_start=None, x_start=None):
        """Full reverse sampling loop.

        Args:
            model: noise prediction network ε_θ.
            shape: (B, C, L) shape of generated features.
            condition: optional conditioning.
            device: target device.
            t_start: optional start timestep (for partial denoising).
            x_start: optional starting point (for partial denoising).

        Returns:
            x_0: generated clean features, (B, C, L).
        """
        if t_start is None:
            t_start = self.num_timesteps - 1

        if x_start is not None:
            x = x_start
        else:
            x = torch.randn(shape, device=device)

        timesteps = list(range(t_start, -1, -1))
        for t in timesteps:
            x = self.p_sample(model, x, t, condition=condition, device=device)

        return x

    @torch.no_grad()
    def ddim_sample(self, model, shape, condition=None, device=None,
                    ddim_timesteps=50, eta=0.0, x_start=None,
                    proto_prior=None, proto_correction_eta=None,
                    strict_prior_timestep=False, prior_start_t=None,
                    clip_value=1.0, noise_start=False):
        """DDIM sampling: deterministic ODE-based sampling (faster than DDPM).

        Args:
            model: noise prediction network ε_θ.
            shape: (B, C, L) shape of generated features.
            condition: optional conditioning.
            device: target device.
            ddim_timesteps: number of DDIM sampling steps.
            eta: stochasticity (0 = deterministic DDIM, 1 = DDPM).
            x_start: optional (B, C, L) prior to start from instead of noise.
            noise_start: draw Gaussian noise at the prior's start timestep.

        Returns:
            x_0: generated clean features, (B, C, L).
        """
        alphas_cumprod = self.register['alphas_cumprod'].to(device)

        if x_start is not None:
            t_start = (
                self.num_timesteps // 2
                if prior_start_t is None else int(prior_start_t)
            )
            t_start = max(0, min(t_start, self.num_timesteps - 1))
            if noise_start:
                x = torch.randn(shape, device=device)
            else:
                x = self.q_sample(x_start, t_start, device=device)
        else:
            t_start = self.num_timesteps - 1
            x = torch.randn(shape, device=device)

        if strict_prior_timestep:
            # Exactly `ddim_timesteps` model evaluations, starting at the
            # actual noise level used to initialize x. The final -1 sentinel
            # represents alpha_bar=1, i.e. a clean x_0 endpoint.
            steps = max(1, min(int(ddim_timesteps), t_start + 1))
            times = np.linspace(t_start, 0, steps, dtype=np.float64)
            times = np.rint(times).astype(np.int64).tolist()
            times = list(dict.fromkeys(times))
            time_pairs = [
                (int(t), int(times[i + 1]) if i + 1 < len(times) else -1)
                for i, t in enumerate(times)
            ]
        else:
            # Legacy schedule retained for old checkpoints and reproducibility.
            c = max(self.num_timesteps // max(int(ddim_timesteps), 1), 1)
            ddim_timestep_seq = np.arange(0, self.num_timesteps, c)
            ddim_timestep_seq = ddim_timestep_seq[::-1].tolist()
            if x_start is not None:
                ddim_timestep_seq = [
                    t for t in ddim_timestep_seq if t <= t_start
                ]
                if not ddim_timestep_seq:
                    ddim_timestep_seq = [0]
            time_pairs = [
                (
                    int(t),
                    int(ddim_timestep_seq[i + 1])
                    if i + 1 < len(ddim_timestep_seq) else 0,
                )
                for i, t in enumerate(ddim_timestep_seq)
            ]

        for t, t_prev in time_pairs:

            t_batch = torch.full((shape[0],), int(t), device=device, dtype=torch.long)
            noise_pred = model(x, t_batch, condition=condition)

            # DDIM update
            alpha_t = alphas_cumprod[t]
            alpha_t_prev = (
                torch.ones((), device=device, dtype=alpha_t.dtype)
                if t_prev < 0 else alphas_cumprod[t_prev]
            )

            # Predict x_0
            x0_pred = (x - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
            if clip_value is not None and float(clip_value) > 0:
                x0_pred = torch.clamp(
                    x0_pred, -float(clip_value), float(clip_value)
                )
            if proto_prior is not None and proto_correction_eta is not None:
                eta_proto = proto_correction_eta
                if not torch.is_tensor(eta_proto):
                    eta_proto = torch.tensor(
                        eta_proto, device=x.device, dtype=x.dtype
                    )
                eta_proto = eta_proto.to(device=x.device, dtype=x.dtype)
                while eta_proto.dim() < x0_pred.dim():
                    eta_proto = eta_proto.unsqueeze(-1)
                eta_proto = eta_proto.clamp(0.0, 1.0)
                proto = proto_prior.to(device=x.device, dtype=x.dtype)
                if clip_value is not None and float(clip_value) > 0:
                    proto = proto.clamp(
                        -float(clip_value), float(clip_value)
                    )
                x0_pred = (1.0 - eta_proto) * x0_pred + eta_proto * proto
                if clip_value is not None and float(clip_value) > 0:
                    x0_pred = torch.clamp(
                        x0_pred, -float(clip_value), float(clip_value)
                    )

            # Direction pointing to x_t
            sigma = eta * torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev))
            dir_xt = torch.sqrt(1 - alpha_t_prev - sigma ** 2) * noise_pred

            # Sample
            noise = torch.randn_like(x) if sigma > 0 else 0
            x = torch.sqrt(alpha_t_prev) * x0_pred + dir_xt + sigma * noise

        return x

    def ddim_sample_with_grad(self, model, shape, condition=None, device=None,
                              ddim_timesteps=50, eta=0.0, x_start=None,
                              proto_prior=None, proto_correction_eta=None,
                              strict_prior_timestep=False,
                              prior_start_t=None, clip_value=1.0):
        """DDIM sampling variant used by differentiable training losses."""
        alphas_cumprod = self.register['alphas_cumprod'].to(device)

        if x_start is not None:
            t_start = (
                self.num_timesteps // 2
                if prior_start_t is None else int(prior_start_t)
            )
            t_start = max(0, min(t_start, self.num_timesteps - 1))
            x = self.q_sample(x_start, t_start, device=device)
        else:
            t_start = self.num_timesteps - 1
            x = torch.randn(shape, device=device)

        if strict_prior_timestep:
            steps = max(1, min(int(ddim_timesteps), t_start + 1))
            times = np.linspace(t_start, 0, steps, dtype=np.float64)
            times = np.rint(times).astype(np.int64).tolist()
            times = list(dict.fromkeys(times))
            time_pairs = [
                (int(t), int(times[i + 1]) if i + 1 < len(times) else -1)
                for i, t in enumerate(times)
            ]
        else:
            c = max(self.num_timesteps // max(int(ddim_timesteps), 1), 1)
            ddim_timestep_seq = np.arange(0, self.num_timesteps, c)
            ddim_timestep_seq = ddim_timestep_seq[::-1].tolist()
            if x_start is not None:
                ddim_timestep_seq = [
                    t for t in ddim_timestep_seq if t <= t_start
                ]
                if not ddim_timestep_seq:
                    ddim_timestep_seq = [0]
            time_pairs = [
                (
                    int(t),
                    int(ddim_timestep_seq[i + 1])
                    if i + 1 < len(ddim_timestep_seq) else 0,
                )
                for i, t in enumerate(ddim_timestep_seq)
            ]

        for t, t_prev in time_pairs:

            t_batch = torch.full((shape[0],), int(t), device=device, dtype=torch.long)
            noise_pred = model(x, t_batch, condition=condition)

            # DDIM update
            alpha_t = alphas_cumprod[t]
            alpha_t_prev = (
                torch.ones((), device=device, dtype=alpha_t.dtype)
                if t_prev < 0 else alphas_cumprod[t_prev]
            )

            # Predict x_0
            x0_pred = (x - torch.sqrt(1 - alpha_t) * noise_pred) / torch.sqrt(alpha_t)
            if clip_value is not None and float(clip_value) > 0:
                x0_pred = torch.clamp(
                    x0_pred, -float(clip_value), float(clip_value)
                )
            if proto_prior is not None and proto_correction_eta is not None:
                eta_proto = proto_correction_eta
                if not torch.is_tensor(eta_proto):
                    eta_proto = torch.tensor(
                        eta_proto, device=x.device, dtype=x.dtype
                    )
                eta_proto = eta_proto.to(device=x.device, dtype=x.dtype)
                while eta_proto.dim() < x0_pred.dim():
                    eta_proto = eta_proto.unsqueeze(-1)
                eta_proto = eta_proto.clamp(0.0, 1.0)
                proto = proto_prior.to(device=x.device, dtype=x.dtype)
                if clip_value is not None and float(clip_value) > 0:
                    proto = proto.clamp(
                        -float(clip_value), float(clip_value)
                    )
                x0_pred = (1.0 - eta_proto) * x0_pred + eta_proto * proto
                if clip_value is not None and float(clip_value) > 0:
                    x0_pred = torch.clamp(
                        x0_pred, -float(clip_value), float(clip_value)
                    )

            # Direction pointing to x_t
            sigma = eta * torch.sqrt(
                (1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev)
            )
            dir_xt = torch.sqrt(1 - alpha_t_prev - sigma ** 2) * noise_pred

            # Sample
            noise = torch.randn_like(x) if sigma > 0 else 0
            x = torch.sqrt(alpha_t_prev) * x0_pred + dir_xt + sigma * noise

        return x
