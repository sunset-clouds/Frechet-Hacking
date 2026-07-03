import torch
import torch.nn as nn
import torch.nn.functional as F

from models.FDloss.fd_loss import FrechetLoss
from models.discriminators import DinoDiscriminator
from models.perceptual_loss import PerceptualLoss
from utils.diff_aug import DiffAugment
from utils.util import Pack


def hinge_d_loss(logits_real, logits_fake):
    loss_real = torch.mean(F.relu(1.0 - logits_real))
    loss_fake = torch.mean(F.relu(1.0 + logits_fake))
    return 0.5 * (loss_real + loss_fake)


def hinge_gen_loss(logits_fake):
    return -torch.mean(logits_fake)


def adopt_weight(weight, cur_epoch, threshold=0, value=0.0):
    return value if cur_epoch < threshold else weight


class LeCAMEMA(object):
    def __init__(self, init=0.0, decay=0.999):
        self.logits_real_ema = init
        self.logits_fake_ema = init
        self.decay = decay

    def update(self, logits_real, logits_fake):
        self.logits_real_ema = self.logits_real_ema * self.decay + torch.mean(logits_real).item() * (1 - self.decay)
        self.logits_fake_ema = self.logits_fake_ema * self.decay + torch.mean(logits_fake).item() * (1 - self.decay)


def lecam_reg(real_pred, fake_pred, lecam_ema):
    return torch.mean(F.relu(real_pred - lecam_ema.logits_fake_ema).pow(2)) + torch.mean(
        F.relu(lecam_ema.logits_real_ema - fake_pred).pow(2)
    )


class GroundedFrechetTrainingLoss(nn.Module):
    def __init__(self, args):
        super(GroundedFrechetTrainingLoss, self).__init__()
        self.args = args
        self.fd_loss = FrechetLoss(args.extractor_name, args.fd_loss_type) if args.fd_weight > 0 else None
        self.perceptual_loss = PerceptualLoss(model_name="lpips-convnext_s-1.0-0.1").eval() if args.perceptual_weight > 0 else None
        self.discriminator = DinoDiscriminator() if args.disc_weight > 0 else None
        self.lecam_ema = LeCAMEMA()

    @property
    def has_discriminator(self):
        return self.discriminator is not None

    def calculate_adaptive_weight(self, base_loss, g_loss, last_layer):
        if last_layer is None:
            return torch.tensor(1.0, device=g_loss.device)
        base_grads = torch.autograd.grad(base_loss, last_layer, retain_graph=True)[0]
        g_grads = torch.autograd.grad(g_loss, last_layer, retain_graph=True)[0]
        d_weight = torch.norm(base_grads) / (torch.norm(g_grads) + 1e-4)
        return torch.clamp(d_weight, 0.0, 1e4).detach()

    def forward(self, inputs, reconstructions, optimizer_idx, cur_epoch, last_layer=None):
        disc_active = self.has_discriminator and cur_epoch >= self.args.disc_start_epoch

        if optimizer_idx == 0:
            rec_loss = F.mse_loss(inputs.contiguous(), reconstructions.contiguous())
            p_loss = _zero_like(rec_loss)
            fd_loss = _zero_like(rec_loss)

            if self.perceptual_loss is not None:
                p_loss = torch.mean(self.perceptual_loss(inputs.contiguous(), reconstructions.contiguous()))
            if self.fd_loss is not None:
                fd_loss = self.fd_loss(reconstructions.contiguous())

            base_loss = self.args.rec_weight * rec_loss + self.args.perceptual_weight * p_loss + self.args.fd_weight * fd_loss
            gen_loss = base_loss
            loss_pack = Pack(gen_loss=gen_loss, rec_loss=rec_loss, perceptual_loss=p_loss, fd_loss=fd_loss)

            if disc_active:
                reconstructions_aug = DiffAugment(reconstructions.contiguous(), policy="color,translation,cutout_0.2", prob=0.5)
                logits_fake = self.discriminator(reconstructions_aug.contiguous())
                g_loss = hinge_gen_loss(logits_fake)
                disc_weight = adopt_weight(self.args.disc_weight, cur_epoch, threshold=self.args.disc_start_epoch)
                adaptive_weight = self.calculate_adaptive_weight(base_loss, g_loss, last_layer)
                gen_loss = gen_loss + adaptive_weight * disc_weight * g_loss
                loss_pack.update(
                    gen_loss=gen_loss,
                    g_loss=g_loss,
                    disc_weight=disc_weight,
                    disc_adaptive_weight=adaptive_weight,
                )

            return gen_loss, loss_pack

        if optimizer_idx == 1:
            if not disc_active:
                d_loss = _zero_like(inputs)
                return d_loss, Pack(d_loss=d_loss)

            logits_real = self.discriminator(DiffAugment(inputs.contiguous().detach(), policy="color,translation,cutout_0.2", prob=0.5))
            logits_fake = self.discriminator(DiffAugment(reconstructions.contiguous().detach(), policy="color,translation,cutout_0.2", prob=0.5))
            self.lecam_ema.update(logits_real, logits_fake)

            disc_weight = adopt_weight(self.args.disc_weight, cur_epoch, threshold=self.args.disc_start_epoch)
            adversarial_loss = hinge_d_loss(logits_real, logits_fake)
            lecam_loss = lecam_reg(logits_real, logits_fake, self.lecam_ema)
            d_loss = disc_weight * (adversarial_loss + self.args.lecam_loss_weight * lecam_loss)

            logits_real_s = self.discriminator(DiffAugment(inputs.contiguous().detach(), policy="color,translation,cutout_0.5", prob=1.0))
            logits_fake_s = self.discriminator(DiffAugment(reconstructions.contiguous().detach(), policy="color,translation,cutout_0.5", prob=1.0))
            d_cr = F.mse_loss(torch.cat([logits_real, logits_fake], dim=0), torch.cat([logits_real_s, logits_fake_s], dim=0))
            d_loss = d_loss + self.args.disc_cr_loss_weight * d_cr

            return d_loss, Pack(
                d_loss=d_loss,
                logits_real=logits_real.detach().mean(),
                logits_fake=logits_fake.detach().mean(),
                d_cr=d_cr.detach(),
            )

        raise ValueError(f"Unknown optimizer_idx: {optimizer_idx}")


def _zero_like(tensor):
    return tensor.sum() * 0.0
