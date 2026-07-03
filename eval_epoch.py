import os

import torch
from torch import distributed as dist
from tqdm import tqdm

from metric.metric import LPIPS, PSNR, SSIM
from utils.util import Pack


def is_main_process():
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def eval_one_epoch(model, epoch, val_dataloader, len_val_set):
    module = model.module if hasattr(model, "module") else model
    module.eval_mode()

    device = next(module.parameters()).device
    psnr_metric = PSNR(device=device)
    ssim_metric = SSIM()
    lpips_metric = LPIPS(device=device)
    psnr, ssim, lpips, rec_loss, total_num = 0.0, 0.0, 0.0, 0.0, 0.0

    iterator = tqdm(val_dataloader, desc=f"Eval epoch {epoch}", disable=not is_main_process())
    for x, labels in iterator:
        x = x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        batch_size = x.size(0)

        with torch.no_grad():
            x_grounded, rec_loss_eval = module.collect_eval_info(x, labels=labels)
            x_norm = (x + 1.0) / 2.0
            x_grounded_norm = torch.clamp((x_grounded + 1.0) / 2.0, 0, 1)

            batch_lpips = lpips_metric(x_norm, x_grounded_norm).sum()
            batch_psnr = psnr_metric(x_norm, x_grounded_norm).sum()
            batch_ssim = ssim_metric(x_norm, x_grounded_norm).sum()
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

    module.train_mode()
    denom = max(float(len_val_set), 1.0)
    return Pack(
        psnr=psnr / denom,
        ssim=ssim / denom,
        lpips=lpips / denom,
        rec_loss=rec_loss / max(total_num, 1.0),
    )
