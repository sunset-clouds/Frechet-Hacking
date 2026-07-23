import torch
from torch import nn
from models.FDloss.feature_extractor import FeatureExtractor

from models.FDloss.feature_extractor import FeatureExtractor
from models.FDloss.registry import get_fd_loss_default
from models.FDloss.utils import (
    EMAFeatureStats,
    FeatureQueue,
    diff_all_gather,
    frechet_distance_loss,
    load_reference_stats,
    precompute_sigma_sqrt,
)


class FrechetLoss(nn.Module):
    def __init__(self, extractor_name, fd_loss_type):
        super(FrechetLoss, self).__init__()

        self.extractor = FeatureExtractor(extractor_name=extractor_name)
        self.fd_loss_type = fd_loss_type.lower()
        self.fid_norm_eps = get_fd_loss_default("fid_norm_eps")

        cfg = self.extractor.config
        mu_ref, sigma_ref = load_reference_stats(
            cfg.stats_path,
            cfg.pool_type,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        self.register_buffer("mu_ref", mu_ref)
        self.register_buffer("sigma_ref", sigma_ref)

        sigma_ref_sqrt = None
        if get_fd_loss_default("use_sigma_ref_sqrt"):
            sigma_ref_sqrt = precompute_sigma_sqrt(sigma_ref)
        self.register_buffer("sigma_ref_sqrt", sigma_ref_sqrt)

        if self.fd_loss_type == "queue":
            queue_size = get_fd_loss_default("queue_size")
            self.feature_queue = FeatureQueue(queue_size, self.extractor.feat_dim)
            self.ema_stats = None
        elif self.fd_loss_type == "ema":
            ema_beta = get_fd_loss_default("ema_beta")
            self.feature_queue = None
            self.ema_stats = EMAFeatureStats(self.extractor.feat_dim, ema_beta)
        else:
            raise ValueError("fd_loss_type must be either 'ema' or 'queue'")

    def forward(self, x):
        embeds = self.extractor(x)
        embeds = diff_all_gather(embeds)

        if self.fd_loss_type == "ema":
            mu, sigma = self.ema_stats.stats_with(embeds)
            fd_loss = frechet_distance_loss(
                self.mu_ref,
                self.sigma_ref,
                mu=mu,
                sigma=sigma,
                sigma_ref_sqrt=self.sigma_ref_sqrt,
            )
            self.ema_stats.update(embeds)
            return fd_loss / (fd_loss.detach() + self.fid_norm_eps)

        elif self.fd_loss_type == "queue":
            all_embeds = self.feature_queue.snapshot_with(embeds)
            fd_loss = frechet_distance_loss(
                self.mu_ref,
                self.sigma_ref,
                feats=all_embeds,
                sigma_ref_sqrt=self.sigma_ref_sqrt,
            )
            self.feature_queue.enqueue(embeds)
            return fd_loss / (fd_loss.detach() + self.fid_norm_eps)

        raise RuntimeError(f"Unexpected fd_loss_type '{self.fd_loss_type}'")
