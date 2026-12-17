"""ClipLossHalf: per-sample prototype contrastive loss.

Matches official PmcmFL implementation: B×B similarity matrix where each
sample matches its own class prototype among all batch samples.
Supports distributed training via GatherLayer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatherLayer(torch.autograd.Function):
    """Gather features from all workers with gradient support (DDP)."""

    @staticmethod
    def forward(ctx, x):
        output = [torch.zeros_like(x) for _ in range(
            torch.distributed.get_world_size())]
        torch.distributed.all_gather(output, x)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        all_grads = []
        for i in range(torch.distributed.get_world_size()):
            all_grads.append(grads[i].to(torch.cuda.current_device()))
        return all_grads[torch.distributed.get_rank()]


def gather_features(features):
    """Gather features from all GPUs with gradient flow."""
    if torch.distributed.is_initialized():
        gathered = GatherLayer.apply(features)
        return torch.cat(gathered, dim=0), torch.cat(gathered, dim=0)
    return features, features


class ClipLossHalf(nn.Module):
    """Per-sample prototype contrastive loss (official PmcmFL).

    Computes B×B similarity matrix between features and target prototypes.
    Each sample's positive is its own class prototype (diagonal).
    Target labels = torch.arange(B), with rank offset in DDP mode.

    Args:
        world_size: Total number of processes. 1 for non-distributed.
        rank: Current process rank. 0 for non-distributed.
    """

    def __init__(self, world_size=1, rank=0):
        super().__init__()
        self.world_size = world_size
        self.rank = rank

    def forward(self, image_features, text_features, logit_scale):
        """Compute per-sample contrastive loss.

        Args:
            image_features: (B, dim) sample representations.
            text_features: (B, dim) per-sample target prototypes.
            logit_scale: Exponentiated temperature scalar.

        Returns:
            Scalar contrastive loss.
        """
        # L2-normalize features before dot product to prevent numerical
        # overflow (matches clip_loss.py convention). Without this, raw
        # BEiT3 CLS tokens (magnitude ~10-50) dotted with raw prototypes
        # produce logits ~±2500, which after exp() in cross_entropy become
        # inf/NaN — collapsing the global model after a few rounds.
        image_features = F.normalize(image_features, dim=1)
        text_features = F.normalize(text_features, dim=1)

        if self.world_size > 1 and torch.distributed.is_initialized():
            all_image_features, all_text_features = gather_features(
                image_features, text_features
            )
            logits_per_image = logit_scale * image_features @ all_text_features.T
            num_logits = logits_per_image.shape[0]
            labels = torch.arange(
                num_logits, device=image_features.device, dtype=torch.long
            )
            labels = labels + num_logits * self.rank
        else:
            logits_per_image = logit_scale * image_features @ text_features.T
            num_logits = logits_per_image.shape[0]
            labels = torch.arange(
                num_logits, device=image_features.device, dtype=torch.long
            )

        return F.cross_entropy(logits_per_image, labels)
