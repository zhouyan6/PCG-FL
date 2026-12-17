"""BEiT3Wrapper: thin wrapper around torchscale BEiT3."""

import torch
import torch.nn as nn
from torchscale.model.BEiT3 import BEiT3

from .config import get_beit3_base_config


class BEiT3Wrapper(nn.Module):
    """Wraps torchscale BEiT3 with convenience methods.

    The BEiT3 model from torchscale is a Multiway Transformer that can
    process image patches, text tokens, or both simultaneously.

    Args:
        args: An object with at least `img_size` attribute. Will be
            augmented with all config fields by `_get_base_config()`.
    """

    def __init__(self, args, **kwargs):
        super().__init__()
        if not hasattr(args, 'encoder_embed_dim'):
            config = get_beit3_base_config(
                img_size=getattr(args, 'img_size', 480),
                patch_size=getattr(args, 'patch_size', 16),
                drop_path_rate=getattr(args, 'drop_path_rate', 0.1),
                vocab_size=getattr(args, 'vocab_size', 64010),
            )
            for k, v in config.__dict__.items():
                setattr(args, k, v)
        self.beit3 = BEiT3(args)

    def forward(self, image=None, language_tokens=None, padding_mask=None):
        """Forward through BEiT3 encoder.

        Args:
            image: (B, 3, H, W) pixel values or None.
            language_tokens: (B, seq_len) token IDs or None.
            padding_mask: (B, seq_len) bool mask (True = pad) or None.

        Returns:
            (B, total_tokens, embed_dim) encoder output.
        """
        # torchscale BEiT3 signature: (textual_tokens, visual_tokens, text_padding_position)
        result = self.beit3(
            textual_tokens=language_tokens,
            visual_tokens=image,
            text_padding_position=padding_mask,
        )
        return result["encoder_out"]
