"""Flow Matching for cross-modal feature generation.

Replaces DDPM's curved noise schedule (√ᾱ_t) with straight-line linear
interpolation, enabling 4-8 step Euler sampling instead of 20-step DDIM.

Key difference from DDPM:
  - DDPM: x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε      (curved path)
          predict noise ε, 20-step DDIM reverse
  - FM:   x_t = (1-t)·x_0 + t·ε                (straight line)
          predict velocity v = ε - x_0, 4-step Euler reverse

The MLPDenoiser architecture is UNCHANGED — only the loss target and
sampler change. The network is a universal function approximator; it
learns whatever the loss tells it to predict.

Reference:
  Lipman et al., "Flow Matching for Generative Modeling", ICLR 2023
  Esser et al., "Scaling Rectified Flow Transformers (SD3)", CVPR 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowMatchingLoss:
    """Flow Matching training loss.

    L = E_{t,x_0,ε} || v_θ(x_t, t, c) - (ε - x_0) ||²

    where x_t = (1-t)·x_0 + t·ε, t ~ U[0, 1].

    Args:
        sigma_min: minimum noise level (0 = pure flow matching).
    """

    def __init__(self, sigma_min=0.0):
        self.sigma_min = sigma_min

    def training_loss(self, model, x_0, condition=None, num_timesteps=100):
        """Compute Flow Matching loss.

        Args:
            model: velocity prediction network (reuses MLPDenoiser).
            x_0: clean data, (B, C, L).
            condition: optional conditioning, (B, C, L).
            num_timesteps: used to scale continuous t to integer for
                           sinusoidal embedding (keeps MLPDenoiser unchanged).

        Returns:
            loss: scalar MSE between predicted and target velocity.
            noise: the sampled noise ε (for debugging).
        """
        B = x_0.size(0)
        device = x_0.device

        # Sample t ~ U[0, 1]
        t = torch.rand(B, device=device)

        # Sample noise
        noise = torch.randn_like(x_0)

        # Linear interpolation (straight line)
        # x_t = (1-t)*x_0 + t*noise
        t_expanded = t.view(B, 1, 1)  # broadcast to (B, C, L)
        x_t = (1.0 - t_expanded) * x_0 + t_expanded * noise

        # Target velocity: points from x_0 to noise
        # v = dx_t/dt = noise - x_0
        v_target = noise - x_0

        # Scale continuous t to integer [0, num_timesteps-1] for embedding.
        # This reuses MLPDenoiser's sinusoidal embedding without modification.
        t_scaled = (t * (num_timesteps - 1)).long()

        # Predict velocity
        v_pred = model(x_t, t_scaled, condition=condition)

        loss = F.mse_loss(v_pred, v_target)
        return loss, noise

    def bridge_training_loss(
        self, model, x_start, x_target, condition=None,
        num_timesteps=100, noise_scale=0.0,
    ):
        """Prototype-anchored bridge flow loss.

        Learns the ODE from an informative prior at t=1 to the target feature
        at t=0:
            x_t = (1 - t) * x_target + t * x_start
            v = dx_t / dt = x_start - x_target

        Optional bridge noise is zero at both endpoints, so the trajectory
        remains anchored on the prior and target.
        """
        B = x_target.size(0)
        device = x_target.device

        t = torch.rand(B, device=device)
        t_expanded = t.view(B, 1, 1)

        x_t = (1.0 - t_expanded) * x_target + t_expanded * x_start
        v_target = x_start - x_target

        if noise_scale > 0:
            noise = torch.randn_like(x_target)
            sigma_t = noise_scale * t_expanded * (1.0 - t_expanded)
            x_t = x_t + sigma_t * noise
            v_target = v_target + noise_scale * (1.0 - 2.0 * t_expanded) * noise

        t_scaled = (t * (num_timesteps - 1)).long()
        v_pred = model(x_t, t_scaled, condition=condition)

        loss = F.mse_loss(v_pred, v_target)
        return loss, x_t


class FlowEulerSampler:
    """Euler sampler for Flow Matching inference.

    Integrates the ODE dx/dt = v_θ(x_t, t, c) from t=1 (noise) to t=0 (data).
    Due to straight-line trajectory, only 4-8 steps suffice (vs DDIM's 20).

    Args:
        num_steps: Number of Euler steps (default: 4).
    """

    def __init__(self, num_steps=4):
        self.num_steps = num_steps

    @torch.no_grad()
    def sample(self, model, shape, condition=None, device=None,
               x_start=None, num_timesteps=100):
        """Generate via Euler integration (no gradient).

        Args:
            model: velocity prediction network.
            shape: (B, C, L) output shape.
            condition: optional (B, C, L).
            device: torch device.
            x_start: optional (B, C, L) prior. If given, starts from
                     partially-noised prior at t=0.5 (analogous to DDIM's
                     prior start).
            num_timesteps: for scaling t to embedding range.

        Returns:
            x_0: generated data, (B, C, L).
        """
        B = shape[0]

        if x_start is not None:
            # Start from partially-noised prior at t=0.5
            t_start = 0.5
            noise = torch.randn_like(x_start)
            t_expanded = torch.tensor(t_start, device=device).view(1, 1, 1)
            x = (1.0 - t_expanded) * x_start + t_expanded * noise
            t_curr = float(t_start)
            steps = max(2, self.num_steps // 2)
        else:
            # Start from pure noise at t=1
            x = torch.randn(shape, device=device)
            t_curr = 1.0
            steps = self.num_steps

        dt = -t_curr / steps  # negative step: t goes from t_curr → 0

        for _ in range(steps):
            # Scale t for embedding
            t_scaled = torch.full(
                (B,), int(round(t_curr * (num_timesteps - 1))),
                device=device, dtype=torch.long,
            )
            # Predict velocity
            v_pred = model(x, t_scaled, condition=condition)
            # Euler step
            x = x + dt * v_pred
            t_curr += dt

        return x

    def sample_with_grad(self, model, shape, condition=None, device=None,
                         num_timesteps=100, num_steps=None, x_start=None):
        """Differentiable Euler sampling for cycle consistency training.

        Gradients flow through both the model and condition. Uses fewer
        steps (default: same as self.num_steps) for efficiency.

        Args:
            model: velocity prediction network.
            shape: (B, C, L).
            condition: optional (B, C, L).
            device: torch device.
            num_timesteps: for embedding scaling.
            num_steps: override number of steps.

        Returns:
            x_0: generated data, (B, C, L), with grad.
        """
        requested_steps = num_steps or self.num_steps
        B = shape[0]

        if x_start is not None:
            # Match sample(): a prototype prior is treated as a mid-trajectory
            # anchor, not as pure t=1 noise. Keeping this path consistent makes
            # anchor/cycle training optimize the same generation process used at
            # inference.
            t_start = 0.5
            noise = torch.randn_like(x_start)
            t_expanded = torch.tensor(t_start, device=device).view(1, 1, 1)
            x = (1.0 - t_expanded) * x_start + t_expanded * noise
            t_curr = float(t_start)
            steps = max(2, requested_steps // 2)
        else:
            x = torch.randn(shape, device=device)
            t_curr = 1.0
            steps = requested_steps
        dt = -t_curr / steps

        for _ in range(steps):
            t_scaled = torch.full(
                (B,), int(round(t_curr * (num_timesteps - 1))),
                device=device, dtype=torch.long,
            )
            v_pred = model(x, t_scaled, condition=condition)
            x = x + dt * v_pred
            t_curr += dt

        return x

    @torch.no_grad()
    def sample_bridge(self, model, x_start, condition=None, num_timesteps=100,
                      num_steps=None):
        """Integrate from prototype prior at t=1 to generated feature at t=0."""
        return self.sample_bridge_with_grad(
            model, x_start, condition=condition,
            num_timesteps=num_timesteps, num_steps=num_steps,
        )

    def sample_bridge_with_grad(self, model, x_start, condition=None,
                                num_timesteps=100, num_steps=None):
        """Differentiable bridge sampler from prior at t=1 to target at t=0."""
        steps = num_steps or self.num_steps
        B = x_start.size(0)
        device = x_start.device
        x = x_start
        t_curr = 1.0
        dt = -1.0 / steps

        for _ in range(steps):
            t_scaled = torch.full(
                (B,), int(round(t_curr * (num_timesteps - 1))),
                device=device, dtype=torch.long,
            )
            v_pred = model(x, t_scaled, condition=condition)
            x = x + dt * v_pred
            t_curr += dt

        return x
