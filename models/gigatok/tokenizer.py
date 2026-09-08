from models.adapter import DecoderAdapter
from models.ckpt_load import load_weights
from models.gigatok import registry
from models.gigatok.arch import VQVitModelPlus, VQVitModelPlusArgs


class GigaTokTokenizer(DecoderAdapter):
    """GigaTok VQ_SS256: 256 1D tokens; decoder = s1to2decoder (1D -> 2D) + pixel decoder."""

    DECODER_MODULES = ("quantize", "post_quant_conv", "s1to2decoder", "decoder")
    EXCLUDE = ("distill_mlp",)   # DINOv2 distillation head

    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
        super(GigaTokTokenizer, self).__init__(training_mode)
        self.tokenizer_name = tokenizer_name
        self.resolution = resolution or registry.EVAL_SIZE
        self.embed_dim = registry.CODEBOOK_EMBED_DIM
        self.latent_shape = registry.LATENT_SHAPE
        self.model = VQVitModelPlus(VQVitModelPlusArgs(**registry.TOK_INIT_ARGS))
        if self.pretrained:
            load_weights(self.model, ckpt_path or registry.ckpt_path("tokenizer", tokenizer_name),
                         f"tokenizer {tokenizer_name}", allow_missing=("codebook_used",))
        self.train_mode()

    @property
    def last_layer(self):
        return self.model.decoder.conv_out.weight

    def token_stats(self):
        return registry.token_length(self.resolution), registry.CODEBOOK_SIZE

    def extract_latents(self, x):
        """(B, 3, H, W) in [-1, 1] -> (B, T) long token indices."""
        _, _, info = self.model.encode(x, return_code=True)
        return info[2].reshape(x.shape[0], -1)

    def latent_to_image(self, latents):
        """(B, T) long -> (B, 3, H, W) in [-1, 1]."""
        height, width = self.latent_shape
        shape = (latents.shape[0], self.embed_dim, height, width)
        device = next(self.model.parameters()).device
        z_q = self.model.quantize.get_codebook_entry(latents.reshape(-1).to(device), shape)
        return self.model.decode(z_q)[0].clamp(-1, 1)

    def encode_decode(self, x):
        quant, _, _ = self.model.encode(x)
        return self.model.decode(quant)[0].clamp(-1, 1)


TOKENIZER = GigaTokTokenizer
