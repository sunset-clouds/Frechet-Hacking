from torch import nn
from torch.nn import functional as F

class Tokenizer(nn.Module):
    def __init__(self, tokenizer_name, tokenizer_ckpt_path="", training_mode="decoder_only"):
        super(Tokenizer, self).__init__()
        if tokenizer_name == "iMF-sdvae":
            from models.iMF.tokenizer import iMFTokenizer
            self.model = iMFTokenizer(tokenizer_name, tokenizer_ckpt_path, training_mode)
        else:
            from models.adapter import build
            self.model = build(tokenizer_name, tokenizer_ckpt_path, training_mode)

    def train_mode(self):
        return self.model.train_mode()

    def eval_mode(self):
        return self.model.eval_mode()

    def trainable_parameters(self):
        return self.model.trainable_parameters()

    @property
    def last_layer(self):
        return self.model.last_layer

    def standard_reconstruction(self, x):
        return self.model.standard_reconstruction(x)

    def extract_latents(self, x):
        return self.model.extract_latents(x)

    def latent_to_image(self, latents):
        return self.model.latent_to_image(latents)

    def forward(self, x):
        return self.model.standard_reconstruction(x)

    def collect_eval_info(self, x):
        x_rec = self.model.standard_reconstruction(x)
        rec_loss = F.mse_loss(x.contiguous(), x_rec.contiguous())
        return x_rec, rec_loss
