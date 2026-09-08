import torch

from models.adapter import DecoderAdapter
from models.ckpt_load import load_weights
from models.var import registry
from models.var.arch import VQVAE


class VARTokenizer(DecoderAdapter):
    """VAR's multi-scale VQVAE: (B, 680) long, the ten scale maps in scale order."""

    DECODER_MODULES = ("quantize", "post_quant_conv", "decoder")

    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
        super(VARTokenizer, self).__init__(training_mode)
        self.tokenizer_name = tokenizer_name
        self.resolution = resolution or registry.EVAL_SIZE
        self.patch_nums = registry.PATCH_NUMS
        self.model = VQVAE(**registry.VQVAE_ARGS)
        if self.pretrained:
            load_weights(self.model, ckpt_path or registry.ckpt_path("tokenizer", tokenizer_name),
                         f"tokenizer {tokenizer_name}")
        self.train_mode()

    @property
    def last_layer(self):
        return self.model.decoder.conv_out.weight

    def token_stats(self):
        return registry.token_length(self.resolution), registry.CODEBOOK_SIZE

    def extract_latents(self, x):
        """(B, 3, H, W) in [-1, 1] -> (B, 680) long, all scales concatenated."""
        return torch.cat(self.model.img_to_idxBl(x), dim=1)

    def latent_to_image(self, latents):
        """(B, 680) long -> (B, 3, H, W) in [-1, 1], via upstream's idxBl_to_img inference path."""
        device = next(self.model.parameters()).device
        scales = list(latents.to(device).split([p * p for p in self.patch_nums], dim=1))
        return self.model.idxBl_to_img(scales, same_shape=True, last_one=True)

    def encode_decode(self, x):
        """Upstream's training forward (straight-through multi-scale quantisation)."""
        return self.model(x)[0].clamp(-1, 1)


TOKENIZER = VARTokenizer
