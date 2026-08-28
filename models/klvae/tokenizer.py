import torch
from diffusers import AutoencoderKL

from models.adapter import DecoderAdapter
from models.klvae import registry


class KLVAETokenizer(DecoderAdapter):
    """diffusers AutoencoderKL: the latent is the posterior mean, (B, C, H/f, W/f) float."""

    DECODER_MODULES = ("post_quant_conv", "decoder")

    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
        super(KLVAETokenizer, self).__init__(training_mode)
        self.tokenizer_name = tokenizer_name
        self.resolution = resolution or registry.EVAL_SIZE
        path = ckpt_path or registry.ckpt_path("tokenizer", tokenizer_name)
        if self.pretrained:
            self.model = AutoencoderKL.from_pretrained(path)
        else:
            self.model = AutoencoderKL.from_config(AutoencoderKL.load_config(path))
        self.latent_shape = None
        self.train_mode()

    @property
    def last_layer(self):
        return self.model.decoder.conv_out.weight

    def token_stats(self):
        """(positions x channels, None)."""
        if self.latent_shape is None:
            with torch.no_grad():
                probe = torch.zeros(1, 3, self.resolution, self.resolution,
                                    device=next(self.model.parameters()).device)
                self.latent_shape = tuple(self.model.encode(probe).latent_dist.mean.shape[1:])
        c, h, w = self.latent_shape
        return c * h * w, None

    def extract_latents(self, x):
        """(B, 3, H, W) in [-1, 1] -> (B, C, H/f, W/f) posterior mean."""
        return self.model.encode(x).latent_dist.mean

    def latent_to_image(self, latents):
        return self.model.decode(latents).sample.clamp(-1, 1)


TOKENIZER = KLVAETokenizer
