import os
import torch
import random
import numpy as np
import torch, torchvision
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch import nn, optim
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

from data.augmentation import center_crop_arr
from metric.metric import PSNR, LPIPS, SSIM
from models.pipeline import GroundedFrechetModel
from utils.npz import create_npz_from_sample_folder
from utils.distributed import init_distributed_mode
import config

class ShardWithIndex(Dataset):
    # this rank's strided slice of the dataset; yields (image, global_index) so PNGs keep global names
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices
    def __len__(self):
        return len(self.indices)
    def __getitem__(self, i):
        gi = int(self.indices[i])
        x, _ = self.dataset[gi]
        return x, gi

def load_dataset(args):
    transform = transforms.Compose([
        transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
    ])
    data_path = args.dataset_dir

    if args.dataset_name == "ImageNet":
        val_set = ImageFolder(root=os.path.join(data_path, 'val'), transform=transform)
    len_val_set = len(val_set)
    # strided shard: rank r owns indices r, r+world_size, ... ; the union is exactly [0, len_val_set), no padding/dups
    my_idx = np.arange(args.rank, len_val_set, args.world_size)
    shard = ShardWithIndex(val_set, my_idx)
    dataloader = DataLoader(shard, batch_size=args.batch_size, shuffle=False, num_workers=6, drop_last=False)
    return dataloader, len_val_set

## multi-node multi-card: each rank reconstructs its shard, metrics are all-reduced, rank 0 packs the npz
def main_worker(args):
    # only treat as distributed when launched via torchrun (sets RANK); plain `python` in a SLURM
    # job otherwise hits init_distributed_mode's SLURM_PROCID branch and needs SLURM_NTASKS.
    if "RANK" in os.environ:
        init_distributed_mode(args)                          # torchrun sets RANK/WORLD_SIZE/LOCAL_RANK
    else:                                                    # plain `python ...` -> single process
        args.rank, args.world_size, args.gpu, args.distributed = 0, 1, 0, False
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    val_dataloader, len_val_set = load_dataset(args)

    reconstruction_name = '{}_{}_{}'.format(args.dataset_name, args.tokenizer_name, args.resolution)
    reconstruction_path = os.path.join(args.reconstruction_dir, reconstruction_name)
    if args.rank == 0:
        os.makedirs(reconstruction_path, exist_ok=True)
    if args.distributed:
        dist.barrier()

    model = GroundedFrechetModel(args).to(device)
    if args.loaded_checkpoint != "":
        ### load new trained checkpoint instead of default checkpoint 
        ### loaded_checkpoint != "" implies decoder has been updated
        checkpoint = torch.load(args.loaded_checkpoint, map_location="cpu")
        state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        model.load_state_dict(state_dict, strict=False)
    model.eval_mode()

    psnr_metric = PSNR(device=device)
    ssim_metric = SSIM()
    lpips_metric = LPIPS(device=device)
    ssim, psnr, lpips, count = 0.0, 0.0, 0.0, 0
    iterator = tqdm(val_dataloader, desc="reconstruct") if args.rank == 0 else val_dataloader
    for x, gi in iterator:
        x = x.to(device, non_blocking=True)
        with torch.no_grad():
            x_rec = model.standard_reconstruction(x)
            samples = torch.clamp(127.5 * x_rec + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy() 

            # Save samples to disk as individual .png files, keyed by their global index
            for k, sample in enumerate(samples):
                Image.fromarray(sample).save(f"{reconstruction_path}/{int(gi[k]):06d}.png")

            x_norm = (x + 1.0)/2.0
            x_rec_norm = (x_rec + 1.0)/2.0

            batch_lpips = lpips_metric(x_norm, x_rec_norm).sum()
            batch_psnr = psnr_metric(x_norm, x_rec_norm).sum()
            batch_ssim = ssim_metric(x_norm, x_rec_norm).sum()

            ssim += batch_ssim.item()
            psnr += batch_psnr.item()
            lpips += batch_lpips.item()
            count += x.size(0)

    # sum metrics (and sample count) across ranks, then average on rank 0
    if args.distributed:
        stats = torch.tensor([psnr, ssim, lpips, float(count)], device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        psnr, ssim, lpips, count = stats.tolist()

    if args.rank == 0:
        print("PSNR:"+str(psnr/count)+"  SSIM:"+str(ssim/count)+ "  LPIPS:"+str(lpips/count))

    if args.distributed:
        dist.barrier()
    if args.rank == 0:
        create_npz_from_sample_folder(reconstruction_path, num=len_val_set)
    if args.distributed:
        dist.barrier()

if __name__ == '__main__':
    args = config.parse_arg()
    main_worker(args)
