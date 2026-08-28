import torch
from torch import nn
from transformers import Dinov2WithRegistersModel

from models.ckpt_load import load_weights
from models.rae import registry
from models.rae.arch import GeneralDecoder, ViTMAEConfig
from models.adapter import DecoderAdapter


class RAE(nn.Module):
    """Upstream RAE.encode/decode with noise_tau=0, no latent normalisation, reshape_to_2d=True.
    Pixels in [0, 1]."""

    def __init__(self, encoder, encoder_input_size, decoder_config):
        super(RAE, self).__init__()
        self.encoder = Dinov2WithRegistersModel.from_pretrained(encoder, local_files_only=True)
        # Dinov2withNorm: final layernorm without affine
        self.encoder.layernorm.elementwise_affine = False
        self.encoder.layernorm.weight = None
        self.encoder.layernorm.bias = None
        self.encoder_input_size = encoder_input_size
        self.latent_dim = self.encoder.config.hidden_size
        self.num_patches = (encoder_input_size // self.encoder.config.patch_size) ** 2
        self.decoder = GeneralDecoder(ViTMAEConfig(**decoder_config), num_patches=self.num_patches)
        self.register_buffer("pixel_mean", torch.tensor(registry.PIXEL_MEAN).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("pixel_std", torch.tensor(registry.PIXEL_STD).view(1, 3, 1, 1),
                             persistent=False)

    def encode(self, x):
        """(B, 3, H, W) in [0, 1] -> (B, C, h, w)."""
        if x.shape[-2:] != (self.encoder_input_size, self.encoder_input_size):
            x = nn.functional.interpolate(x, size=(self.encoder_input_size,) * 2,
                                          mode="bicubic", align_corners=False)
        x = (x - self.pixel_mean) / self.pixel_std
        z = self.encoder(x, output_hidden_states=True).last_hidden_state[:, 5:]  # 1 CLS + 4 registers
        b, n, c = z.shape
        h = w = int(n ** 0.5)
        return z.transpose(1, 2).view(b, c, h, w)

    def decode(self, z):
        """(B, C, h, w) -> (B, 3, H, W) in [0, 1] (unclamped)."""
        b, c, h, w = z.shape
        z = z.view(b, c, h * w).transpose(1, 2)
        x_rec = self.decoder.unpatchify(self.decoder(z, drop_cls_token=False).logits)
        return x_rec * self.pixel_std + self.pixel_mean


class RAETokenizer(DecoderAdapter):
    """RAE with DINOv2-B: the latent is the encoder's patch features, (B, 768, 16, 16) float."""

    DECODER_MODULES = ("decoder",)
    EXCLUDE = ("decoder_pos_embed",)   # fixed sin-cos table

    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
        super(RAETokenizer, self).__init__(training_mode)
        self.tokenizer_name = tokenizer_name
        self.resolution = resolution or registry.EVAL_SIZE
        self.model = RAE(**registry.model_params("tokenizer", tokenizer_name))
        if self.pretrained:
            load_weights(self.model.decoder,
                         ckpt_path or registry.ckpt_path("tokenizer", tokenizer_name),
                         f"tokenizer {tokenizer_name}")
        self.train_mode()

    @property
    def last_layer(self):
        return self.model.decoder.decoder_pred.weight

    def token_stats(self):
        """(positions x channels, None)."""
        return self.model.num_patches * self.model.latent_dim, None

    def extract_latents(self, x):
        """(B, 3, H, W) in [-1, 1] -> (B, 768, 16, 16) patch features."""
        return self.model.encode((x + 1) / 2)

    def latent_to_image(self, latents):
        return (self.model.decode(latents) * 2 - 1).clamp(-1, 1)


TOKENIZER = RAETokenizer
