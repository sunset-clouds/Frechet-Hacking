import torch, os
from torch import nn
from models.FDloss.feature_extractor import FeatureExtractor
from models.FDloss.registry import get_fd_loss_default, get_extractor_config
from models.FDloss.fd_loss_util import FeatureQueue, compute_frechet_distance_loss, diff_all_gather, precompute_sigma_ref_sqrt, load_mu_and_sigma_reference

class FrechetLoss(nn.Module):
    def __init__(self, extractor_name, fd_loss_type, fid_stats_dir):
        super(FrechetLoss, self).__init__()
        self.extractor = FeatureExtractor(extractor_name=extractor_name)
        self.config = get_extractor_config(extractor_name)
        self.fd_loss_type = fd_loss_type.lower()

        ### hyperparameter configuration according to the extractor_name
        self.ema_beta = get_fd_loss_default("ema_beta")
        self.queue_size = get_fd_loss_default("queue_size")
        self.use_sigma_ref_sqrt = get_fd_loss_default("use_sigma_ref_sqrt") 
        self.online_accumulate = get_fd_loss_default("online_accumulate") 
        self.ref_stats_path = os.path.join(fid_stats_dir, self.config.rec_stats_path) 
        self.pool_type = self.config.pool_type
        self.feat_dim = self.config.feat_dim

        ### load reference stats 
        mu_ref, sigma_ref = load_mu_and_sigma_reference(fid_stats_path=self.ref_stats_path, pool_type=self.pool_type)
        self.register_buffer("mu_ref", mu_ref)
        self.register_buffer("sigma_ref", sigma_ref)

        if self.use_sigma_ref_sqrt:
            sigma_ref_sqrt = precompute_sigma_ref_sqrt(sigma_ref)
            self.register_buffer("sigma_ref_sqrt", sigma_ref_sqrt)

        ### feature queue configuration
        if self.fd_loss_type == "queue":
            self.feature_queue = FeatureQueue(size=self.queue_size, feat_dim=self.feat_dim, online_accum=self.online_accumulate, ema_beta=0.0)
        elif self.fd_loss_type == "ema":
            self.feature_queue = FeatureQueue(size=self.queue_size, feat_dim=self.feat_dim, online_accum=self.online_accumulate, ema_beta=self.ema_beta)
        else:
            raise ValueError("fd_loss_type must be either 'ema' or 'queue'")

    def forward(self, x):
        embeds = self.extractor(x)
        embeds = diff_all_gather(embeds)

        if self.fd_loss_type == "ema":
            mu, sigma = self.ema_stats.stats_with(embeds)
            fd_loss = compute_frechet_distance_loss(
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
            fd_loss = compute_frechet_distance_loss(
                self.mu_ref,
                self.sigma_ref,
                feats=all_embeds,
                sigma_ref_sqrt=self.sigma_ref_sqrt,
            )
            self.feature_queue.enqueue(embeds)
            return fd_loss / (fd_loss.detach() + self.fid_norm_eps)

        raise RuntimeError(f"Unexpected fd_loss_type '{self.fd_loss_type}'")
