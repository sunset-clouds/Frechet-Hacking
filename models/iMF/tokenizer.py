import os
import torch
from torch import nn
from models.iMF import registry

class iMFTokenizer(nn.Module):
    def __init__(self, tokenizer_name, ckpt_path="", training_mode="decoder_only"):
        super(iMFTokenizer, self).__init__()
        params = registry.model_params("tokenizer", tokenizer_name)
        self.tokenizer_name = tokenizer_name
        self.vae_type = params.get("vae_type", registry.VAE_DEFAULTS["vae_type"])

        self.register_buffer(
            "mean",
            torch.tensor(registry.VAE_DEFAULTS["latent_mean"]).view(1, 4, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor(registry.VAE_DEFAULTS["latent_std"]).view(1, 4, 1, 1),
        )

        self.training_mode = training_mode
        self.vae = self._build_vae(ckpt_path)
        self.train_mode()

    def _build_vae(self, ckpt_path):
        try:
            from diffusers import AutoencoderKL
        except ImportError as exc:
            raise ImportError("iMF-sdvae requires diffusers. Install diffusers first.") from exc

        if self.training_mode == "from_scratch":
            print("Training VAE from scratch...")
            return AutoencoderKL(
                in_channels=3,
                out_channels=3,
                down_block_types=("DownEncoderBlock2D",) * 4,
                up_block_types=("UpDecoderBlock2D",) * 4,
                block_out_channels=(128, 256, 512, 512),
                layers_per_block=2,
                latent_channels=4,
                norm_num_groups=32,
                sample_size=registry.EVAL_SIZE,
            )

        model_path = ckpt_path or registry.VAE_DEFAULTS["vae_model"]
        kwargs = {}
        if not os.path.isdir(model_path):
            kwargs["local_files_only"] = registry.VAE_DEFAULTS["local_files_only"]
        try:
            return AutoencoderKL.from_pretrained(model_path, **kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load VAE for {self.tokenizer_name} from '{model_path}'. "
                "Pass --tokenizer_ckpt_path or make the HuggingFace VAE available locally."
            ) from exc

    def train_mode(self):
        self.vae.train()
        if self.training_mode == "decoder_only":
            self.vae.encoder.eval()

        if self.training_mode == "decoder_only":
            for param in self.vae.encoder.parameters():
                param.requires_grad = False
            for param in self.vae.decoder.parameters():
                param.requires_grad = True
        else: ##encoder_decoder and from_scratch
            for param in self.vae.parameters():
                param.requires_grad = True

    def eval_mode(self):
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False

    def trainable_parameters(self):
        if self.training_mode == "decoder_only":
            return list(self.vae.decoder.parameters())
        else:  ##encoder_decoder and from_scratch
            return list(self.vae.encoder.parameters()) + list(self.vae.decoder.parameters())

    @property
    def last_layer(self):
        decoder = self.vae.decoder
        if hasattr(decoder, "module"):
            decoder = decoder.module
        return decoder.conv_out.weight

    def extract_latents(self, x):
        latents = self.vae.encode(x).latent_dist.mean
        return (latents - self.mean) / self.std

    def latent_to_image(self, latents):
        latents = latents * self.std + self.mean
        return self.vae.decode(latents).sample.clamp(-1, 1)

    def standard_reconstruction(self, x):
        latents = self.extract_latents(x)
        return self.latent_to_image(latents)
