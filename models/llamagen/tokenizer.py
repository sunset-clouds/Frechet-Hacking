from torch import nn

from models.adapter import DecoderAdapter
from models.ckpt_load import load_weights
from models.llamagen import registry
from models.llamagen.arch import Decoder, Encoder, VectorQuantizer


class VQModel(nn.Module):
    def __init__(self, codebook_size, codebook_embed_dim, codebook_l2_norm,
                 encoder_ch_mult, decoder_ch_mult, z_channels, dropout_p):
        super(VQModel, self).__init__()
        self.encoder = Encoder(ch_mult=encoder_ch_mult, z_channels=z_channels, dropout=dropout_p)
        self.decoder = Decoder(ch_mult=decoder_ch_mult, z_channels=z_channels, dropout=dropout_p)
        self.quantize = VectorQuantizer(codebook_size, codebook_embed_dim, codebook_l2_norm)
        self.quant_conv = nn.Conv2d(z_channels, codebook_embed_dim, 1)
        self.post_quant_conv = nn.Conv2d(codebook_embed_dim, z_channels, 1)

    def encode(self, x):
        return self.quantize(self.quant_conv(self.encoder(x)))

    def decode(self, z_q):
        return self.decoder(self.post_quant_conv(z_q))


class LlamaGenTokenizer(DecoderAdapter):
    """LlamaGen VQ-16 / VQ-8: a 2D grid of tokens."""

    DECODER_MODULES = ("quantize", "post_quant_conv", "decoder")

    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
        super(LlamaGenTokenizer, self).__init__(training_mode)
        self.tokenizer_name = tokenizer_name
        self.resolution = resolution or registry.EVAL_SIZE
        params = registry.model_params("tokenizer", tokenizer_name)
        self.codebook_size = params["codebook_size"]
        self.embed_dim = params["codebook_embed_dim"]
        self.latent_resolution = registry.latent_resolution(tokenizer_name, self.resolution)
        self.model = VQModel(**params)
        if self.pretrained:
            load_weights(self.model, ckpt_path or registry.ckpt_path("tokenizer", tokenizer_name),
                         f"tokenizer {tokenizer_name}", allow_missing=("codebook_used",))
        self.train_mode()

    @property
    def last_layer(self):
        return self.model.decoder.conv_out.weight

    def token_stats(self):
        return registry.token_length(self.tokenizer_name, self.resolution), self.codebook_size

    def extract_latents(self, x):
        """(B, 3, H, W) in [-1, 1] -> (B, T) long token indices."""
        _, indices = self.model.encode(x)
        return indices.reshape(x.shape[0], -1)

    def latent_to_image(self, latents):
        """(B, T) long -> (B, 3, H, W) in [-1, 1]."""
        height, width = self.latent_resolution
        shape = (latents.shape[0], self.embed_dim, height, width)
        device = next(self.model.parameters()).device
        z_q = self.model.quantize.get_codebook_entry(latents.reshape(-1).to(device), shape)
        return self.model.decode(z_q).clamp(-1, 1)

    def encode_decode(self, x):
        """Encode with the straight-through quantiser and decode."""
        z_q, _ = self.model.encode(x)
        return self.model.decode(z_q).clamp(-1, 1)


TOKENIZER = LlamaGenTokenizer
