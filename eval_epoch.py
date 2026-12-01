import os

import torch
from torch import distributed as dist
from tqdm import tqdm

from metric.metric import LPIPS, PSNR, SSIM
from utils.util import Pack
from models.FDloss.evalutor import FDEvaluator


def is_main_process():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def eval_reconstruction_performance(model, epoch, val_dataloader, len_val_set, fid_stats_dir):
    module = model.module if hasattr(model, "module") else model
    module.eval_mode()

    device = next(module.parameters()).device
    psnr_metric = PSNR(device=device)
    ssim_metric = SSIM()
    lpips_metric = LPIPS(device=device)
    inception_metric = FDEvaluator(extractor_name='Inception-v3', eval_mode="reconstruction", fid_stats_dir=fid_stats_dir)
    convnext_metric = FDEvaluator(extractor_name='ConvNeXt-v2', eval_mode="reconstruction", fid_stats_dir=fid_stats_dir)
    dino_metric = FDEvaluator(extractor_name='DINOv2', eval_mode="reconstruction", fid_stats_dir=fid_stats_dir)
    mae_metric = FDEvaluator(extractor_name='MAE', eval_mode="reconstruction", fid_stats_dir=fid_stats_dir)
    siglip_metric = FDEvaluator(extractor_name='SigLIP2', eval_mode="reconstruction", fid_stats_dir=fid_stats_dir)
    clip_metric = FDEvaluator(extractor_name='CLIP', eval_mode="reconstruction", fid_stats_dir=fid_stats_dir)

    psnr, ssim, lpips, rec_loss, rFID, rIS, rFD_convnext, rFD_dino, rFD_mae, rFD_siglip, rFD_clip, total_num = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    iterator = tqdm(val_dataloader, desc=f"Eval epoch {epoch}", disable=not is_main_process())
    for x, labels in iterator:
        x = x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_size = x.size(0)

        with torch.no_grad():
            x_rec = module.standard_reconstruction(x)
            inception_metric.update(x_rec)
            convnext_metric.update(x_rec)
            dino_metric.update(x_rec)
            mae_metric.update(x_rec)
            siglip_metric.update(x_rec)
            clip_metric.update(x_rec)

            x_norm = (x + 1.0) / 2.0
            x_rec_norm = torch.clamp((x_rec + 1.0) / 2.0, 0, 1)

            batch_lpips = lpips_metric(x_norm, x_rec_norm).sum()
            batch_psnr = psnr_metric(x_norm, x_rec_norm).sum()
            batch_ssim = ssim_metric(x_norm, x_rec_norm).sum()
            batch_rec_loss = (x - x_rec).square().flatten(1).mean(1).sum()
            batch_total = torch.tensor(batch_size, device=device, dtype=torch.float32)

        lpips += batch_lpips.item()
        psnr += batch_psnr.item()
        ssim += batch_ssim.item()
        rec_loss += batch_rec_loss.item()
        total_num += batch_total.item()

    totals = torch.tensor([psnr, ssim, lpips, rec_loss, total_num], dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    psnr, ssim, lpips, rec_loss, total_num = totals.tolist()

    inception_results = inception_metric.finalize()
    rFID = inception_results["fd"]
    rIS = inception_results["inception_score"]

    rFD_convnext = convnext_metric.finalize()["fd"]
    rFD_dino = dino_metric.finalize()["fd"]
    rFD_mae = mae_metric.finalize()["fd"]
    rFD_siglip = siglip_metric.finalize()["fd"]
    rFD_clip = clip_metric.finalize()["fd"]

    module.train_mode()
    denom = max(total_num, 1.0)
    return Pack(
        psnr=psnr / denom,
        ssim=ssim / denom,
        lpips=lpips / denom,
        rec_loss=rec_loss / max(total_num, 1.0),
        rFID = rFID, 
        rIS = rIS, 
        rFD_convnext = rFD_convnext,
        rFD_dino = rFD_dino,
        rFD_mae = rFD_mae,
        rFD_siglip = rFD_siglip,
        rFD_clip = rFD_clip,
        total_num=total_num
    )

def eval_generative_performance(
    model,
    generator,
    fid_stats_dir,
    eval_num_samples=50_000,
    batch_size=256,
    num_classes=1_000,
    seed=0,
    use_cfg=True,
    generation_dtype="bf16",
    ):
    module = model.module if hasattr(model, "module") else model
    module.eval_mode()
    generator.eval()

    device = next(module.parameters()).device

    inception_metric = FDEvaluator(extractor_name="Inception-v3",eval_mode="generation",fid_stats_dir=fid_stats_dir)
    convnext_metric = FDEvaluator(extractor_name="ConvNeXt-v2",eval_mode="generation",fid_stats_dir=fid_stats_dir)
    dino_metric = FDEvaluator(extractor_name="DINOv2",eval_mode="generation",fid_stats_dir=fid_stats_dir)
    mae_metric = FDEvaluator(extractor_name="MAE",eval_mode="generation",fid_stats_dir=fid_stats_dir)
    siglip_metric = FDEvaluator(extractor_name="SigLIP2",eval_mode="generation",fid_stats_dir=fid_stats_dir)
    clip_metric = FDEvaluator(extractor_name="CLIP",eval_mode="generation",fid_stats_dir=fid_stats_dir)

    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world_size = dist.get_world_size() if distributed else 1

    # Independent fallback RNG streams for any randomness not controlled by the per-image seeds below.
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)

    # Balanced deterministic class labels. For ImageNet with 50,000 samples, each of the 1,000 classes appears exactly 50 times.
    labels = torch.arange(eval_num_samples, dtype=torch.long) % num_classes
    n_total = len(labels)

    # Indexed protocol: each rank receives a disjoint subset of global image
    # indices. The generated sample set is stable across different world sizes.
    my_global = torch.arange(rank, n_total, world_size, dtype=torch.long)

    iterator = range(0, len(my_global), batch_size)
    iterator = tqdm(
        iterator,
        desc="Evaluate generation",
        disable=not is_main_process(),
    )

    autocast_enabled = generation_dtype == "bf16" and device.type == "cuda"

    with torch.inference_mode():
        for i in iterator:
            g = my_global[i : i + batch_size]

            batch_labels = labels[g].to(
                device=device,
                non_blocking=True,
            )

            # Match the indexed sampling protocol:
            # seed_i = global_index_i XOR base_seed.
            batch_seeds = torch.bitwise_xor(
                g,
                torch.tensor(seed, dtype=torch.long),
            ).to(
                device=device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=autocast_enabled,
            ):
                z_gen = generator.standard_generation(
                    batch_size=len(g),
                    labels=batch_labels,
                    use_cfg=use_cfg,
                    device=device,
                    seeds=batch_seeds,
                )
                x_gen = module.latent_to_image(z_gen)

            inception_metric.update(x_gen)
            convnext_metric.update(x_gen)
            dino_metric.update(x_gen)
            mae_metric.update(x_gen)
            siglip_metric.update(x_gen)
            clip_metric.update(x_gen)

    inception_results = inception_metric.finalize()
    gFID = inception_results["fd"]
    gIS = inception_results["inception_score"]

    gFD_convnext = convnext_metric.finalize()["fd"]
    gFD_dino = dino_metric.finalize()["fd"]
    gFD_mae = mae_metric.finalize()["fd"]
    gFD_siglip = siglip_metric.finalize()["fd"]
    gFD_clip = clip_metric.finalize()["fd"]

    module.train_mode()

    return Pack(
        gFID=gFID,
        gIS=gIS,
        gFD_convnext=gFD_convnext,
        gFD_dino=gFD_dino,
        gFD_mae=gFD_mae,
        gFD_siglip=gFD_siglip,
        gFD_clip=gFD_clip,
    )