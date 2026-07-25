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


def eval_reconstruction_performance(model, epoch, val_dataloader, len_val_set):
    module = model.module if hasattr(model, "module") else model
    module.eval_mode()

    device = next(module.parameters()).device
    psnr_metric = PSNR(device=device)
    ssim_metric = SSIM()
    lpips_metric = LPIPS(device=device)
    inception_metric = FDEvaluator(extractor_name='Inception-v3', eval_mode="reconstruction")
    convnext_metric = FDEvaluator(extractor_name='ConvNeXt-v2', eval_mode="reconstruction")
    dino_metric = FDEvaluator(extractor_name='DINOv2', eval_mode="reconstruction")
    mae_metric = FDEvaluator(extractor_name='MAE', eval_mode="reconstruction")
    siglip_metric = FDEvaluator(extractor_name='SigLIP2', eval_mode="reconstruction")
    clip_metric = FDEvaluator(extractor_name='CLIP', eval_mode="reconstruction")

    psnr, ssim, lpips, rec_loss, rFID, rIS, rFD_convnext, rFD_dino, rFD_mae, rFD_siglip, rFD_clip, total_num = 0.0, 0.0, 0.0, 0.0, 0.0
    iterator = tqdm(val_dataloader, desc=f"Eval epoch {epoch}", disable=not is_main_process())
    for x, labels in iterator:
        x = x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_size = x.size(0)

        with torch.no_grad():
            x_rec = module.standard_reconstruction(x)
            inception_metric.updates(x_rec)
            convnext_metric.updates(x_rec)
            dino_metric.updates(x_rec)
            mae_metric.updates(x_rec)
            siglip_metric.updates(x_rec)
            clip_metric .updates(x_rec)

            x_norm = (x + 1.0) / 2.0
            x_rec_norm = torch.clamp((x_rec + 1.0) / 2.0, 0, 1)

            batch_lpips = lpips_metric(x_norm, x_rec_norm).sum()
            batch_psnr = psnr_metric(x_norm, x_rec_norm).sum()
            batch_ssim = ssim_metric(x_norm, x_rec_norm).sum()
            batch_rec_loss = rec_loss_eval.detach() * batch_size
            batch_total = torch.tensor(batch_size, device=device, dtype=torch.float32)

        if dist.is_available() and dist.is_initialized():
            for value in [batch_lpips, batch_psnr, batch_ssim, batch_rec_loss, batch_total]:
                dist.all_reduce(value, op=dist.ReduceOp.SUM)

        lpips += batch_lpips.item()
        psnr += batch_psnr.item()
        ssim += batch_ssim.item()
        rec_loss += batch_rec_loss.item()
        total_num += batch_total.item()

    rFID, rIS, _ = inception_metric.finalize()
    rFD_convnext, _, _ = convnext_metric.finalize()
    ..., etc

    module.train_mode()
    denom = max(float(len_val_set), 1.0)
    return Pack(
        psnr=psnr / len_val_set,
        ssim=ssim / len_val_set,
        lpips=lpips / len_val_set,
        rec_loss=rec_loss / total_num,
        rFID = rFID, 
        rIS = rIS, 
        rFD_convnext = rFD_convnext, ..., etc
    )

def eval_generative_performance(model, generator):
    module = model.module if hasattr(model, "module") else model
    module.eval_mode()
    generator.eval()

    inception_metric = FDEvaluator(extractor_name='Inception-v3', eval_mode="generation")
    convnext_metric = FDEvaluator(extractor_name='ConvNeXt-v2', eval_mode="generation")
    dino_metric = FDEvaluator(extractor_name='DINOv2', eval_mode="generation")
    mae_metric = FDEvaluator(extractor_name='MAE', eval_mode="generation")
    siglip_metric = FDEvaluator(extractor_name='SigLIP2', eval_mode="generation")
    clip_metric = FDEvaluator(extractor_name='CLIP', eval_mode="generation")

    ''' refer to standard generation process ''''
    while (generate 50k images):
        z_gen = generator.standard_generation(batch_size, labels=, use_cfg=True, device=, seeds=None)
        x_gen = module.latent_to_image(z_gen):
        inception_metric.updates(x_gen)
        convnext_metric.updates(x_gen)
        dino_metric.updates(x_gen)
        mae_metric.updates(x_gen)
        siglip_metric.updates(x_gen)
        clip_metric .updates(x_gen)


    gFID, gIS, _ = inception_metric.finalize()
    gFD_convnext, _, _ = convnext_metric.finalize()
    ..., etc

    return Pack(
        gFID= gFID,
        gIS= gIS,
        gFD_convnext=gFD_convnext,
        ..., etc
    )

