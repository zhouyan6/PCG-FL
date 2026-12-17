"""BEiT3-base configuration factory."""


def get_beit3_base_config(
    img_size=480,
    patch_size=16,
    drop_path_rate=0.1,
    vocab_size=64010,
    mlp_ratio=4,
):
    """Return EncoderConfig for BEiT3-base with given image size."""
    from torchscale.architecture.config import EncoderConfig

    return EncoderConfig(
        img_size=img_size,
        patch_size=patch_size,
        vocab_size=vocab_size,
        multiway=True,
        layernorm_embedding=False,
        normalize_output=True,
        no_output_layer=True,
        drop_path_rate=drop_path_rate,
        encoder_embed_dim=768,
        encoder_attention_heads=12,
        encoder_ffn_embed_dim=int(768 * mlp_ratio),
        encoder_layers=12,
        encoder_layerdrop=0.0,
        encoder_attention_type='unidi',
        encoder_gradient_checkpointing=False,
        encoder_norm_type='layernorm',
    )
