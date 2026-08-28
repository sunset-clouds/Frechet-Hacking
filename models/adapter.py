from importlib import import_module

import torch
from torch import nn

TRAINING_MODES = ("decoder_only", "encoder_decoder", "from_scratch")

# tokenizer-name prefix -> models/<directory>; longer prefixes listed first
FAMILIES = {"llamagen": "llamagen", "gigatok": "gigatok", "titok": "titok", "var": "var",
            "repae": "klvae", "sdvae": "klvae", "vavae": "klvae", "maetok": "maetok", "rae": "rae"}


def family(tokenizer_name):
    for prefix, directory in FAMILIES.items():
        if tokenizer_name.startswith(prefix):
            return directory
    raise ValueError(f"Unsupported tokenizer_name: {tokenizer_name}")


def build(tokenizer_name, ckpt_path="", training_mode="decoder_only", resolution=None):
    """Instantiate models/<family>/tokenizer.TOKENIZER for this name."""
    module = import_module(f"models.{family(tokenizer_name)}.tokenizer")
    return module.TOKENIZER(tokenizer_name, ckpt_path, training_mode, resolution)


def tokenizer_names():
    names = []
    for directory in dict.fromkeys(FAMILIES.values()):
        names.extend(import_module(f"models.{directory}.registry").MODELS["tokenizer"])
    return names


class DecoderAdapter(nn.Module):
    """Base of every family adapter. Subclasses provide:

        extract_latents(x)        (B, 3, H, W) in [-1, 1] -> latents
        latent_to_image(latents)  latents -> (B, 3, H, W) in [-1, 1]
        encode_decode(x)          differentiable round trip, used when the encoder trains
        token_stats()             (tokens, codebook); codebook None for continuous latents
        last_layer                weight of the final pixel layer

    training_mode: decoder_only trains DECODER_MODULES with the encoder under no_grad;
    encoder_decoder trains every parameter; from_scratch is encoder_decoder from random init.
    """

    DECODER_MODULES = ()
    EXCLUDE = ()   # parameter-name fragments never trained

    def __init__(self, training_mode="decoder_only"):
        super(DecoderAdapter, self).__init__()
        if training_mode not in TRAINING_MODES:
            raise ValueError(f"training_mode must be one of {TRAINING_MODES}, got {training_mode}")
        self.training_mode = training_mode
        self.pretrained = training_mode != "from_scratch"

    def trainable_parameters(self):
        if self.training_mode == "decoder_only":
            named = [(f"{m}.{n}", p) for m in self.DECODER_MODULES
                     for n, p in getattr(self.model, m).named_parameters()]
        else:
            named = list(self.model.named_parameters())
        return [p for n, p in named if not any(e in n for e in self.EXCLUDE)]

    def train_mode(self):
        trainable = {id(p) for p in self.trainable_parameters()}
        self.model.train()
        if self.training_mode == "decoder_only":
            self.model.eval()
            for name in self.DECODER_MODULES:
                getattr(self.model, name).train()
        for param in self.model.parameters():
            param.requires_grad = id(param) in trainable

    def eval_mode(self):
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def encode_decode(self, x):
        return self.latent_to_image(self.extract_latents(x))

    def standard_reconstruction(self, x):
        if self.training_mode != "decoder_only":
            return self.encode_decode(x)
        with torch.no_grad():
            latents = self.extract_latents(x)
        return self.latent_to_image(latents)

    def forward(self, x):
        return self.standard_reconstruction(x)
