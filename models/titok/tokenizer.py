from models.adapter import DecoderAdapter
from models.ckpt_load import load_weights
from models.titok import registry
from models.titok.arch import TiTok


class TiTokTokenizer(DecoderAdapter):
    """TiTok L-32 / B-64: 32 or 64 1D tokens. Upstream works in [0, 1]; converted here. With
    finetune_decoder (both released configs) upstream keeps the encoder under no_grad."""

    DECODER_MODULES = ("quantize", "decoder", "pixel_quantize", "pixel_decoder")

    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
        super(TiTokTokenizer, self).__init__(training_mode)
        self.tokenizer_name = tokenizer_name
        self.resolution = resolution or registry.EVAL_SIZE
        self.token_length = registry.token_length(tokenizer_name)
        self.model = TiTok(registry.config("tokenizer", tokenizer_name))
        if self.pretrained:
            load_weights(self.model, ckpt_path or registry.ckpt_path("tokenizer", tokenizer_name),
                         f"tokenizer {tokenizer_name}")
        self.train_mode()

    @property
    def last_layer(self):
        return self.model.pixel_decoder.conv_out.weight

    def token_stats(self):
        return self.token_length, registry.CODEBOOK_SIZE

    def extract_latents(self, x):
        """(B, 3, H, W) in [-1, 1] -> (B, T) long token indices."""
        _, result = self.model.encode((x + 1) / 2)
        return result["min_encoding_indices"].reshape(x.shape[0], -1)

    def latent_to_image(self, latents):
        """(B, T) long -> (B, 3, H, W) in [-1, 1]."""
        device = next(self.model.parameters()).device
        decoded = self.model.decode_tokens(latents.to(device).reshape(latents.shape[0], -1))
        return (decoded * 2 - 1).clamp(-1, 1)

    def encode_decode(self, x):
        """Round trip with gradient into the encoder; TiTok.encode runs under no_grad when
        finetune_decoder is set, so the encoder and quantiser are called directly."""
        model = self.model
        if self.training_mode == "decoder_only":
            z_q, _ = model.encode((x + 1) / 2)
        else:
            z = model.encoder(pixel_values=(x + 1) / 2, latent_tokens=model.latent_tokens)
            z_q, _ = model.quantize(z)
        return (model.decode(z_q) * 2 - 1).clamp(-1, 1)


TOKENIZER = TiTokTokenizer
