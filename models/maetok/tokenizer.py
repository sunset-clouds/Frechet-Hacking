from safetensors.torch import load_file
from torch import nn

from models.adapter import DecoderAdapter
from models.maetok import registry
from models.maetok.arch import TimmViTDecoder, TimmViTEncoder

# training-only heads of upstream's MaskAEModel, dropped from a checkpoint if present
_AUX_PREFIXES = ("decoder_hog.", "decoder_dino.", "decoder_clip.", "post_quant_conv_hog.",
                 "post_quant_conv_dino.", "post_quant_conv_clip.", "to_pixel_hog.", "to_pixel_dino.",
                 "to_pixel_clip.", "hog_generator.", "repa_model.", "clip_model.", "projection.")


class AEModel(nn.Module):
    """Upstream's AEModel, enc_type = dec_type = 'vit': encoder -> quant_conv -> latent ->
    post_quant_conv -> decoder (MoVQ-conditioned on the latent)."""

    def __init__(self, image_size, base_image_size, codebook_embed_dim, num_latent_tokens,
                 enc_type, dec_type, encoder_model, decoder_model, to_pixel,
                 enc_tuning_method, dec_tuning_method, enc_pretrained, dec_pretrained,
                 enc_patch_size, dec_patch_size, enc_drop_path_rate, dec_drop_path_rate,
                 dec_cls_token, use_ape, use_rope, rope_mixed, rope_theta,
                 enc_token_drop, enc_token_drop_max):
        super(AEModel, self).__init__()
        if enc_type != "vit" or dec_type != "vit":
            raise ValueError(f"only the ViT encoder/decoder are ported, got {enc_type}/{dec_type}")
        self.encoder = TimmViTEncoder(
            in_channels=3, num_latent_tokens=num_latent_tokens, model_name=encoder_model,
            model_kwargs={"img_size": image_size, "patch_size": enc_patch_size,
                          "drop_path_rate": enc_drop_path_rate},
            pretrained=enc_pretrained, tuning_method=enc_tuning_method, tuning_kwargs={"r": 8},
            use_ape=use_ape, use_rope=use_rope, rope_mixed=rope_mixed, rope_theta=rope_theta,
            token_drop=enc_token_drop, token_drop_max=enc_token_drop_max,
            base_img_size=base_image_size)
        self.quant_conv = nn.Linear(self.encoder.embed_dim, codebook_embed_dim)
        self.decoder = TimmViTDecoder(
            in_channels=3, num_latent_tokens=num_latent_tokens, model_name=decoder_model,
            model_kwargs={"img_size": image_size, "patch_size": dec_patch_size,
                          "drop_path_rate": dec_drop_path_rate, "latent_dim": codebook_embed_dim},
            pretrained=dec_pretrained, tuning_method=dec_tuning_method, tuning_kwargs={"r": 8},
            use_ape=use_ape, use_rope=use_rope, rope_mixed=rope_mixed, rope_theta=rope_theta,
            cls_token=dec_cls_token, codebook_embed_dim=codebook_embed_dim, to_pixel=to_pixel,
            base_img_size=base_image_size)
        self.post_quant_conv = nn.Linear(codebook_embed_dim, self.decoder.embed_dim)
        self.use_movq = "movq" in decoder_model

    def encode(self, x):
        return self.quant_conv(self.encoder(x))

    def decode(self, quant, x=None, h=None, w=None):
        tmp_quant = quant
        quant = self.post_quant_conv(quant)
        if self.use_movq:
            dec = self.decoder(quant, tmp_quant, h, w)
        else:
            dec = self.decoder(quant, None, h, w)
        return dec


def load_weights(module, ckpt_path, description):
    """Load model.safetensors; aux-decoder keys are dropped, every other key must load."""
    weights = load_file(ckpt_path)
    dropped = [k for k in weights if k.startswith(_AUX_PREFIXES)]
    if dropped:
        print(f"[ckpt] {description}: ignoring {len(dropped)} auxiliary-decoder keys", flush=True)
        weights = {k: v for k, v in weights.items() if k not in dropped}
    missing, unexpected = module.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch for {description} at '{ckpt_path}': "
                           f"missing={missing[:8]}, unexpected={unexpected[:8]}")


class MAETokTokenizer(DecoderAdapter):
    """MAETok-B-128: 128 continuous tokens of dim 32."""

    DECODER_MODULES = ("post_quant_conv", "decoder")
    # never applied: the decoder starts from mask tokens and use_ape is False
    EXCLUDE = ("decoder.model.patch_embed", "decoder.model.pos_embed")

    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
        super(MAETokTokenizer, self).__init__(training_mode)
        self.tokenizer_name = tokenizer_name
        self.resolution = resolution or registry.EVAL_SIZE
        params = registry.model_params("tokenizer", tokenizer_name)
        if self.resolution != params["image_size"]:
            raise ValueError(f"{tokenizer_name} is trained at {params['image_size']}; "
                             f"got resolution {self.resolution}")
        self.num_latent_tokens = params["num_latent_tokens"]
        self.embed_dim = params["codebook_embed_dim"]
        self.model = AEModel(**params)
        if self.pretrained:
            load_weights(self.model, ckpt_path or registry.ckpt_path("tokenizer", tokenizer_name),
                         f"tokenizer {tokenizer_name}")
        self.train_mode()

    @property
    def last_layer(self):
        return self.model.decoder.to_pixel.model.weight

    def token_stats(self):
        """(tokens x channels, None)."""
        return self.num_latent_tokens * self.embed_dim, None

    def extract_latents(self, x):
        """(B, 3, H, W) in [-1, 1] -> (B, T, C) float."""
        return self.model.encode(x)

    def latent_to_image(self, latents):
        """(B, T, C) float -> (B, 3, H, W) in [-1, 1]."""
        device = next(self.model.parameters()).device
        return self.model.decode(latents.to(device)).clamp(-1, 1)


TOKENIZER = MAETokTokenizer
