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
from tqdm import tqdm
from PIL import Image

from models.pipeline import GroundedFrechetModel
from utils.npz import create_npz_from_sample_folder
from utils.distributed import init_distributed_mode
import config

# generation-eval constants (standard gFID protocol: 50 x 1000 = 50000 samples, evaluated at 256)
NUM_CLASSES = 1000
SAMPLES_PER_CLASS = 50
EVAL_SIZE = 256

#######################################################
#       generation process                            #
# use models.generator.py and models.tokenizer.py 
# models.generator.standard_generation to generate zg
# use models.tokenizer.latent_to_image(z_g), to generate images
#######################################################

def build_labels(num_classes=NUM_CLASSES, samples_per_class=SAMPLES_PER_CLASS):
    # 50000 class-conditional labels, ordering does not matter for FID
    return np.arange(num_classes, dtype=np.int64).repeat(samples_per_class)

## multi-node multi-card: pure inference, each rank generates its own shard (no DDP / no grad sync)
def main_worker(args):
    # only treat as distributed when launched via torchrun (sets RANK); plain `python` in a SLURM
    # job otherwise hits init_distributed_mode's SLURM_PROCID branch and needs SLURM_NTASKS.
    if "RANK" in os.environ:
        init_distributed_mode(args)                          # torchrun sets RANK/WORLD_SIZE/LOCAL_RANK
    else:                                                    # plain `python ...` -> single process
        args.rank, args.world_size, args.gpu, args.distributed = 0, 1, 0, False
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    # config.parse_arg seeds every rank identically; offset by rank so each draws an independent
    # sampling stream. Without this, ranks generate identical samples for the same (class, position)
    # -> duplicate images -> collapsed diversity (low Recall / high sFID). seed+0 keeps single-card intact.
    torch.manual_seed(args.seed + args.rank)
    torch.cuda.manual_seed_all(args.seed + args.rank)
    np.random.seed(args.seed + args.rank)

    labels = build_labels()
    n_total = len(labels)

    generation_name = '{}_{}_{}'.format(args.dataset_name, args.tokenizer_name, args.generator_name)
    generation_path = os.path.join(args.generation_dir, generation_name)
    if args.rank == 0:
        os.makedirs(generation_path, exist_ok=True)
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

    token_length = (args.resolution // 8) ** 2
    # strided shard: rank r owns global indices r, r+world_size, ... ; the union is exactly [0, n_total)
    my_global = np.arange(args.rank, n_total, args.world_size)
    iterator = range(0, len(my_global), args.batch_size)
    if args.rank == 0:
        iterator = tqdm(iterator, desc="generate")

    for i in iterator:
        g = my_global[i:i + args.batch_size]
        y = torch.from_numpy(labels[g]).to(device, non_blocking=True)
        with torch.no_grad():
            x_gen = model.standard_generation(y, token_length=token_length)
            # generation is at args.resolution (AR ckpt); resize to the gFID reference resolution
            if EVAL_SIZE != args.resolution:
                x_gen = F.interpolate(x_gen, size=(EVAL_SIZE, EVAL_SIZE), mode='bicubic')
            samples = torch.clamp(127.5 * x_gen + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

        # Save samples to disk as individual .png files, keyed by their global index
        for j, sample in enumerate(samples):
            Image.fromarray(sample).save(f"{generation_path}/{int(g[j]):06d}.png")

    # all ranks finish writing, then rank 0 packs the full folder into one .npz
    if args.distributed:
        dist.barrier()
    if args.rank == 0:
        create_npz_from_sample_folder(generation_path, num=n_total)
    if args.distributed:
        dist.barrier()

if __name__ == '__main__':
    args = config.parse_arg()
    main_worker(args)
