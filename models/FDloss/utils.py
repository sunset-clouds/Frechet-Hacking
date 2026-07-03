import importlib.util
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from models.FDloss.registry import ExtractorConfig


logger = logging.getLogger("FD_loss")


class _DiffAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor):
        world_size = dist.get_world_size()
        ctx.rank = dist.get_rank()
        ctx.batch_size = tensor.shape[0]
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(gathered, tensor.contiguous())
        gathered[ctx.rank] = tensor
        return torch.cat(gathered, dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        start = ctx.rank * ctx.batch_size
        end = start + ctx.batch_size
        return grad_output[start:end].contiguous()


def diff_all_gather(tensor: torch.Tensor) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return _DiffAllGather.apply(tensor)
    return tensor


def normalize_image_range(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    if x.detach().min() < 0:
        x = x * 0.5 + 0.5
    return x.clamp(0.0, 1.0)


def preprocess_images(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    target_size: Optional[int],
) -> torch.Tensor:
    x = normalize_image_range(x)
    if target_size is not None and x.shape[-2:] != (target_size, target_size):
        x = F.interpolate(
            x,
            size=(target_size, target_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
    return (x - mean) / std


class TimmFeatureModel(torch.nn.Module):
    def __init__(self, model_name: str, target_size: Optional[int] = None):
        super().__init__()
        import timm
        from timm.data import resolve_data_config

        kwargs = {"pretrained": True, "num_classes": 0}
        try:
            self.model = timm.create_model(
                model_name,
                dynamic_img_size=True,
                dynamic_img_pad=True,
                **kwargs,
            )
        except TypeError:
            self.model = timm.create_model(model_name, **kwargs)

        self.model.eval().requires_grad_(False)
        self.num_prefix_tokens = getattr(self.model, "num_prefix_tokens", 0)
        self.has_attn_pool = hasattr(self.model, "attn_pool") and self.model.attn_pool is not None
        self.feat_dim = self.model.num_features

        data_cfg = resolve_data_config(self.model.pretrained_cfg)
        native_size = data_cfg["input_size"][-1]
        if "naflex" in model_name.lower():
            native_size = 256
        self.target_size = target_size if target_size is not None else native_size

        mean = torch.tensor(data_cfg["mean"]).view(1, 3, 1, 1)
        std = torch.tensor(data_cfg["std"]).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = preprocess_images(x, self.mean, self.std, self.target_size)
        feats = self.model.forward_features(x)

        if feats.ndim == 4:
            return feats.mean(dim=(2, 3)), None

        patch_tokens = feats[:, self.num_prefix_tokens :]
        mean_token = patch_tokens.mean(dim=1)
        if self.num_prefix_tokens > 0:
            cls_token = feats[:, 0]
        elif self.has_attn_pool:
            pool = getattr(self.model, "pool", None) or getattr(self.model, "_pool", None)
            cls_token = pool(feats)
        else:
            cls_token = mean_token
        return cls_token, mean_token


def _inception_loader_candidates():
    repo_root = Path(__file__).resolve().parents[2]
    return [
        repo_root / "FD-Loss-main" / "FD-Loss-main" / "utils" / "perception_util.py",
        repo_root / "FD-Loss-main" / "utils" / "perception_util.py",
        repo_root.parent / "FD-Loss-main" / "FD-Loss-main" / "utils" / "perception_util.py",
        repo_root.parent / "FD-Loss-main" / "utils" / "perception_util.py",
        repo_root.parent / "FD-Loss" / "utils" / "perception_util.py",
    ]


def _load_reference_inception():
    try:
        from utils.perception_util import load_inception

        return load_inception(device="cpu", normalize=False)
    except Exception:
        pass

    for module_path in _inception_loader_candidates():
        if module_path.exists():
            spec = importlib.util.spec_from_file_location("_fd_reference_perception_util", module_path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module.load_inception(device="cpu", normalize=False)

    searched = "\n".join(str(path) for path in _inception_loader_candidates())
    raise FileNotFoundError(f"Cannot find FD-Loss Inception implementation. Searched:\n{searched}")


class InceptionFeatureModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _load_reference_inception()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.model(normalize_image_range(x))


def build_feature_extractor_model(config: ExtractorConfig) -> torch.nn.Module:
    if config.is_inception:
        return InceptionFeatureModel()
    return TimmFeatureModel(config.model_name, target_size=config.target_size)


def extract_embeddings(
    model: torch.nn.Module,
    x: torch.Tensor,
    pool_type: str = "cls",
) -> torch.Tensor:
    primary, secondary = model(x)
    if pool_type == "avg":
        if secondary is None:
            raise ValueError("pool_type='avg' requires token features, but this extractor returned none")
        return secondary
    return primary


def load_reference_stats(
    stats_path: str,
    pool_type: str,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    path = Path(stats_path)
    if not path.exists():
        raise FileNotFoundError(
            f"FD reference stats not found: {stats_path}. "
            "Place the matching .npz file there or update EXTRACTOR_REGISTRY."
        )

    ref = np.load(path)
    mu_key, sigma_key = ("avg_mu", "avg_sigma") if pool_type == "avg" else ("mu", "sigma")
    if mu_key not in ref or sigma_key not in ref:
        raise KeyError(f"{stats_path} must contain '{mu_key}' and '{sigma_key}'")

    mu = torch.tensor(ref[mu_key], device=device, dtype=torch.float64)
    sigma = torch.tensor(ref[sigma_key], device=device, dtype=torch.float64)
    return mu, sigma


def _eigvalsh(matrix: torch.Tensor) -> torch.Tensor:
    if hasattr(torch, "linalg"):
        return torch.linalg.eigvalsh(matrix)
    return torch.symeig(matrix, eigenvectors=True)[0]


def _eigh(matrix: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if hasattr(torch, "linalg"):
        return torch.linalg.eigh(matrix)
    eigvals, eigvecs = torch.symeig(matrix, eigenvectors=True)
    return eigvals, eigvecs


def _eigvals_real(matrix: torch.Tensor) -> torch.Tensor:
    if hasattr(torch, "linalg"):
        return torch.linalg.eigvals(matrix).real
    eigvals = torch.eig(matrix, eigenvectors=False)[0]
    return eigvals[:, 0]


def precompute_sigma_sqrt(sigma: torch.Tensor) -> torch.Tensor:
    eigvals, eigvecs = _eigh(sigma)
    eigvals = torch.clamp(eigvals, min=0)
    return eigvecs @ torch.diag(eigvals.sqrt()) @ eigvecs.t()


def covariance_from_features(feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    feats = feats.double()
    mu = feats.mean(dim=0)
    centered = feats - mu
    sigma = centered.t() @ centered / (feats.shape[0] - 1)
    return mu, sigma


def frechet_distance_loss(
    mu_ref: torch.Tensor,
    sigma_ref: torch.Tensor,
    feats: Optional[torch.Tensor] = None,
    mu: Optional[torch.Tensor] = None,
    sigma: Optional[torch.Tensor] = None,
    sigma_ref_sqrt: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if feats is not None:
        if feats.shape[0] < 2:
            return feats.sum() * 0.0 + 1e6
        mu, sigma = covariance_from_features(feats)
    elif mu is None or sigma is None:
        raise ValueError("Provide either feats or both mu and sigma")

    sigma_ref = sigma_ref.to(dtype=sigma.dtype, device=sigma.device)
    mu_ref = mu_ref.to(dtype=mu.dtype, device=mu.device)
    sigma_ref_sqrt = (
        sigma_ref_sqrt.to(dtype=sigma.dtype, device=sigma.device)
        if sigma_ref_sqrt is not None
        else None
    )

    mean_term = (mu - mu_ref).dot(mu - mu_ref)
    if sigma_ref_sqrt is not None:
        product = sigma_ref_sqrt @ sigma @ sigma_ref_sqrt
        product = 0.5 * (product + product.t())
        eigvals = _eigvalsh(product)
    else:
        product = sigma @ sigma_ref
        if not torch.isfinite(product).all():
            return mu.sum() * 0.0 + 1e6
        eigvals = _eigvals_real(product)

    covmean_trace = torch.sqrt(torch.clamp(eigvals, min=0)).sum()
    trace_term = torch.diagonal(sigma).sum() + torch.diagonal(sigma_ref).sum() - 2.0 * covmean_trace
    return (mean_term + trace_term).float()


class FeatureQueue(torch.nn.Module):
    def __init__(self, size: int, feat_dim: int):
        super().__init__()
        self.size = int(size)
        self.feat_dim = int(feat_dim)
        self.register_buffer("feats", torch.empty(self.size, self.feat_dim))
        self.register_buffer("ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("count", torch.zeros(1, dtype=torch.long))

    def snapshot_with(self, new_feats: torch.Tensor) -> torch.Tensor:
        new_feats = new_feats.float()
        if self.size == 0:
            return new_feats

        valid = int(self.count.item())
        n = min(new_feats.shape[0], self.size)
        new_feats = new_feats[-n:]

        if valid < self.size:
            old = self.feats[:valid].detach()
            return torch.cat([old, new_feats], dim=0)

        snap = self.feats.clone().detach()
        ptr = int(self.ptr.item())
        if ptr + n <= self.size:
            snap[ptr : ptr + n] = new_feats
        else:
            first = self.size - ptr
            snap[ptr:] = new_feats[:first]
            snap[: n - first] = new_feats[first:]
        return snap

    @torch.no_grad()
    def enqueue(self, new_feats: torch.Tensor) -> None:
        if self.size == 0:
            return

        new_feats = new_feats.detach().float()
        n = min(new_feats.shape[0], self.size)
        new_feats = new_feats[-n:]
        ptr = int(self.ptr.item())

        if ptr + n <= self.size:
            self.feats[ptr : ptr + n] = new_feats
        else:
            first = self.size - ptr
            self.feats[ptr:] = new_feats[:first]
            self.feats[: n - first] = new_feats[first:]

        self.ptr[0] = (ptr + n) % self.size
        self.count[0] = min(self.size, int(self.count.item()) + n)


class EMAFeatureStats(torch.nn.Module):
    def __init__(self, feat_dim: int, beta: float):
        super().__init__()
        self.beta = float(beta)
        self.register_buffer("mu", torch.zeros(feat_dim, dtype=torch.float64))
        self.register_buffer("m2", torch.zeros(feat_dim, feat_dim, dtype=torch.float64))
        self.register_buffer("initialized", torch.zeros(1, dtype=torch.bool))

    def stats_with(self, new_feats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        new_feats = new_feats.double()
        batch_mu = new_feats.mean(dim=0)
        batch_m2 = new_feats.t() @ new_feats / new_feats.shape[0]

        if bool(self.initialized.item()):
            mu = self.beta * self.mu.detach() + (1.0 - self.beta) * batch_mu
            m2 = self.beta * self.m2.detach() + (1.0 - self.beta) * batch_m2
        else:
            mu = batch_mu
            m2 = batch_m2

        sigma = m2 - mu.unsqueeze(1) * mu.unsqueeze(0)
        return mu, sigma

    @torch.no_grad()
    def update(self, new_feats: torch.Tensor) -> None:
        mu, sigma = self.stats_with(new_feats.detach())
        m2 = sigma.double() + mu.double().unsqueeze(1) * mu.double().unsqueeze(0)
        self.mu.copy_(mu.detach().double())
        self.m2.copy_(m2.detach().double())
        self.initialized[0] = True
