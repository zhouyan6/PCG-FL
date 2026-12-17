"""Optimizer and scheduler utilities for BEiT3 training.

Provides:
- LayerDecayValueAssigner: assigns per-layer LR scale based on parameter name
- create_optimizer: AdamW with layer-wise LR decay
- cosine_scheduler: cosine annealing with linear warmup
- NativeScalerWithGradNormCount: AMP gradient scaler that tracks grad norm
"""

import numpy as np
import torch
from torch.optim import AdamW
from torch.cuda.amp import GradScaler


def get_is_head_flag(var_name):
    """Return 1 for head parameters, 0 for backbone. (Legacy, kept for
    backward compatibility. New code should use get_layer_id_for_beit3.)
    """
    return 1 if var_name.startswith('head') else 0


def get_num_layers_from_model(model):
    """Probe model for BEiT3 encoder depth.

    Looks for `model.beit3.encoder.layers` (torchscale naming) or
    `model.beit3.encoder.blocks` (alternative naming). Falls back to
    BEiT3-base default of 12 if probing fails.
    """
    try:
        beit3 = getattr(model, 'beit3', None)
        if beit3 is not None:
            encoder = getattr(beit3, 'encoder', None)
            if encoder is not None:
                for attr in ('layers', 'blocks'):
                    seq = getattr(encoder, attr, None)
                    if isinstance(seq, (list,)) or hasattr(seq, '__len__'):
                        return len(seq)
    except Exception:
        pass
    return 12  # BEiT3-base default


def get_layer_id_for_beit3(var_name, max_layer_id):
    """Map a parameter name to its layer id for layer-wise LR decay.

    Convention follows official BEiT/BEiT3 implementation:
      - Encoder blocks (encoder.layers.N / encoder.blocks.N) -> layer N
      - Embeddings (patch/token/position) -> layer 0 (shallowest)
      - Everything else (head, fusion, clip_logits_scale, diffusion
        generators, etc.) -> max_layer_id (head, treated as newly
        initialized and given the full base LR)

    Args:
        var_name: Parameter name from model.named_parameters().
        max_layer_id: Layer id assigned to head modules (== num_layers).

    Returns:
        int layer id in [0, max_layer_id].
    """
    # Backbone encoder layers (torchscale uses "layers", some forks use "blocks")
    for key in ('encoder.layers.', 'encoder.blocks.'):
        if key in var_name:
            try:
                return int(var_name.split(key)[1].split('.')[0])
            except (IndexError, ValueError):
                pass

    # Embeddings: shallowest
    if any(s in var_name for s in (
            'embed_tokens', 'embed_positions', 'patch_embedding',
            'cls_token', 'pos_embed')):
        return 0

    # All other params (head, fusion, clip_logits_scale, diffusion, etc.)
    return max_layer_id


def get_layer_decay_values(num_layers, layer_decay=0.65):
    """Build per-layer LR scale list.

    Standard BEiT convention: deepest layer gets scale=1.0, shallowest
    gets layer_decay^(num_layers-1). Head (newly initialized) also
    gets 1.0 so that new modules train at the full base LR.

    For BEiT3-base (num_layers=12, layer_decay=0.65):
        layer 0  (shallowest): 0.65^11 ≈ 0.0087
        layer 6  (middle):     0.65^5  ≈ 0.1160
        layer 11 (deepest):    0.65^0  = 1.0
        head:                  1.0

    Returns:
        List of num_layers + 1 scales, indexed by layer id.
    """
    return [
        layer_decay ** (num_layers - 1 - i) for i in range(num_layers)
    ] + [1.0]


class LayerDecayValueAssigner:
    """Assigns LR scale values to model parameters based on their names.

    Args:
        values: List of scale values, indexed by flag from scale_handler.
        scale_handler: Callable(str) -> int, maps parameter name to index.
    """

    def __init__(self, values, scale_handler=None):
        self.values = values
        self.scale_handler = scale_handler

    def get_scale(self, var_name):
        if self.scale_handler is not None:
            flag = self.scale_handler(var_name)
            return self.values[flag]
        return 1.0


def create_optimizer(
    args, model, base_lr=3e-5, weight_decay=1e-4,
    betas=(0.9, 0.98), layer_decay=0.65,
    generator_lr_mult=1.0, head_lr_mult=1.0,
):
    """Create AdamW optimizer with per-layer LR decay.

    Uses standard BEiT layer-wise decay schedule: shallow encoder layers
    get exponentially smaller LR (layer_decay^(depth-1-layer_id)), the
    deepest layer gets the full base_lr, and all newly-initialized modules
    (head, fusion, clip_logits_scale, diffusion generators) also get the
    full base_lr.

    Args:
        args: Namespace. Reads `layer_decay` if present.
        model: The model to optimize.
        base_lr: Base learning rate (applied to deepest layer + head).
        weight_decay: Weight decay for non-bias/non-LN parameters.
        betas: Adam betas.
        layer_decay: Per-layer decay rate (BEiT3-base default: 0.65).
        generator_lr_mult: LR multiplier for diffusion generator params
            (img_to_text_diff / text_to_img_diff). Default 1.0 (no change).
        head_lr_mult: LR multiplier for ``head.*`` parameters. The official
            PmcmFL implementation uses 20.0 while leaving other non-backbone
            modules at the base learning rate.

    Returns:
        AdamW optimizer with per-parameter LR scaling.
    """
    # Allow args.layer_decay to override the function default
    if args is not None and hasattr(args, 'layer_decay') \
            and args.layer_decay is not None:
        layer_decay = args.layer_decay
    if generator_lr_mult <= 0:
        raise ValueError('generator_lr_mult must be positive')
    if head_lr_mult <= 0:
        raise ValueError('head_lr_mult must be positive')

    num_layers = get_num_layers_from_model(model)
    max_layer_id = num_layers  # head id
    values = get_layer_decay_values(num_layers, layer_decay)

    def scale_handler(var_name):
        return get_layer_id_for_beit3(var_name, max_layer_id)

    assigner = LayerDecayValueAssigner(values, scale_handler=scale_handler)

    skip = {}
    if hasattr(model, 'no_weight_decay'):
        skip = model.no_weight_decay()

    param_groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Skip weight decay for bias, LayerNorm, and model-specific params
        if any(nd in name for nd in ['bias', 'layer_norm']) or name in skip:
            wd = 0.0
        else:
            wd = weight_decay

        scale = assigner.get_scale(name)
        lr = base_lr * scale

        # Match the official PmcmFL optimizer protocol: only the VQA
        # classification head receives the 20x scale. Fusion and diffusion
        # modules remain independently controlled.
        if name.startswith('head.'):
            lr = lr * head_lr_mult

        # Generator params get independent LR multiplier
        if generator_lr_mult != 1.0 and (
            'img_to_text_diff' in name or 'text_to_img_diff' in name
        ):
            lr = lr * generator_lr_mult

        param_groups.append({
            'params': [param],
            'lr': lr,
            'weight_decay': wd,
        })

    return AdamW(param_groups, betas=betas)


def cosine_scheduler(
    base_value, final_value, epochs, niter_per_ep,
    warmup_epochs=0, start_warmup_value=0, sched_type="cos",
):
    """LR schedule with linear warmup.

    Args:
        base_value: Peak LR after warmup.
        final_value: Minimum LR at end of training.
        epochs: Total number of epochs.
        niter_per_ep: Iterations per epoch.
        warmup_epochs: Number of warmup epochs.
        start_warmup_value: LR at start of warmup.
        sched_type: "cos" for cosine annealing, "linear" for linear decay.

    Returns:
        np.ndarray of LR values, one per iteration.
    """
    warmup_iters = int(warmup_epochs * niter_per_ep)
    if warmup_iters > 0:
        warmup_schedule = np.linspace(
            start_warmup_value, base_value, warmup_iters
        )
    else:
        warmup_schedule = np.array([])

    iters = np.arange(
        epochs * niter_per_ep - warmup_iters, dtype=np.float32
    )

    if sched_type == "cos":
        schedule = (
            final_value
            + 0.5 * (base_value - final_value)
            * (1 + np.cos(np.pi * iters / len(iters)))
        )
    elif sched_type == "linear":
        schedule = np.linspace(base_value, final_value, len(iters))
    else:
        raise NotImplementedError(f"Unknown sched_type: {sched_type}")

    schedule = np.concatenate((warmup_schedule, schedule))
    assert len(schedule) == epochs * niter_per_ep
    return schedule


def get_grad_norm_(parameters, norm_type=2.0):
    """Compute total gradient norm across parameters (for logging)."""
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == float('inf'):
        total_norm = max(
            p.grad.detach().abs().max().to(device) for p in parameters
        )
    else:
        total_norm = torch.norm(
            torch.stack([
                torch.norm(p.grad.detach(), norm_type).to(device)
                for p in parameters
            ]),
            norm_type,
        )
    return total_norm


class NativeScalerWithGradNormCount:
    """AMP gradient scaler matching official PmcmFL implementation.

    Official repo (src/utils/utils.py): wraps GradScaler and ALWAYS calls
    unscale_() before step(), even without gradient clipping. This is
    critical for AMP to detect inf/nan gradients.

    Usage:
        scaler = NativeScalerWithGradNormCount()
        # With gradient accumulation:
        scaler(loss, optimizer, clip_grad=None, parameters=model.parameters(),
               update_grad=(it + 1) % accum_steps == 0)
    """

    state_dict_key = "amp_scaler"

    def __init__(self, init_scale=2.0 ** 16, growth_interval=2000):
        init_scale = float(init_scale)
        growth_interval = int(growth_interval)
        if init_scale <= 0:
            raise ValueError('AMP init_scale must be positive')
        if growth_interval <= 0:
            raise ValueError('AMP growth_interval must be positive')
        self._scaler = GradScaler(
            init_scale=init_scale,
            growth_interval=growth_interval,
        )
        self._grad_norm = 0.0
        self._scale = init_scale
        self._step_skipped = False

    def __call__(
        self, loss, optimizer, clip_grad=None, parameters=None,
        create_graph=False, update_grad=True,
    ):
        self._scaler.scale(loss).backward(create_graph=create_graph)
        if update_grad:
            scale_before = float(self._scaler.get_scale())
            self._scaler.unscale_(optimizer)
            if clip_grad is not None:
                assert parameters is not None
                norm = torch.nn.utils.clip_grad_norm_(
                    parameters, clip_grad
                )
            else:
                norm = get_grad_norm_(parameters) if parameters else 0.0
            self._scaler.step(optimizer)
            self._scaler.update()
            scale_after = float(self._scaler.get_scale())
            self._grad_norm = norm.item() if torch.is_tensor(norm) else norm
            # GradScaler backs the scale off only when non-finite gradients
            # caused optimizer.step() to be skipped.  Recording this is more
            # informative than an epoch average poisoned by one inf norm.
            self._step_skipped = scale_after < scale_before
            self._scale = scale_after
        return self._grad_norm

    @property
    def grad_norm(self):
        return self._grad_norm

    @property
    def scale(self):
        return self._scale

    @property
    def step_skipped(self):
        return self._step_skipped

    def state_dict(self):
        return self._scaler.state_dict()

    def load_state_dict(self, state_dict):
        self._scaler.load_state_dict(state_dict)
