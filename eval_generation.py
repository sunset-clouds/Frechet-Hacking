import os
import numpy as np
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from tqdm import tqdm
from PIL import Image

from models.tokenizer import Tokenizer
from models.generator import Generator
from utils.npz import create_npz_from_sample_folder
from utils.eval_utils import compute_openai_fid, load_tokenizer_checkpoint, save_eval_results
from utils.distributed import init_distributed_mode
import config

# generation-eval constants (standard gFID protocol: 50 x 1000 = 50000 samples, evaluated at 256)
NUM_CLASSES = 1000

#######################################################
#       generation process                            #
# use models.generator.py and models.tokenizer.py 
# models.generator.standard_generation to generate zg
# use models.tokenizer.latent_to_image(z_g), to generate images
#######################################################

def build_labels(num_samples, num_classes=NUM_CLASSES):
    repeats = (num_samples + num_classes - 1) // num_classes
    return np.tile(np.arange(num_classes, dtype=np.int64), repeats)[:num_samples]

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

    if args.eval_num_samples <= 0:
        raise ValueError("--eval_num_samples must be positive")
    if args.global_batch_size % args.world_size != 0:
        raise ValueError("--global_batch_size must be divisible by the evaluation world size")
    if args.batch_size <= 0:
        raise ValueError("Per-rank batch size must be positive; increase --global_batch_size")

    # config.parse_arg seeds every rank identically; offset by rank so each draws an independent
    # sampling stream. Without this, ranks generate identical samples for the same (class, position)
    # -> duplicate images -> collapsed diversity (low Recall / high sFID). seed+0 keeps single-card intact.
    torch.manual_seed(args.seed + args.rank)
    torch.cuda.manual_seed_all(args.seed + args.rank)
    np.random.seed(args.seed + args.rank)

    labels = build_labels(args.eval_num_samples)
    n_total = len(labels)

    cfg_name = "cfg" if args.use_cfg else "no_cfg"
    generation_name = '{}_{}_{}_{}_{}'.format(
        args.dataset_name,
        args.tokenizer_name,
        args.generator_name,
        args.eval_name,
        cfg_name,
    )
    generation_path = os.path.join(args.generation_dir, generation_name)
    if args.rank == 0:
        os.makedirs(generation_path, exist_ok=True)
    if args.distributed:
        dist.barrier()

    tokenizer = Tokenizer(tokenizer_name=args.tokenizer_name, tokenizer_ckpt_path=args.tokenizer_ckpt_path, training_mode=args.training_mode).to(device)
    load_tokenizer_checkpoint(tokenizer, args.eval_checkpoint)
    tokenizer.eval_mode()
    generator = Generator(
        generator_name=args.generator_name,
        generator_ckpt_path=args.generator_ckpt_path,
        resolution=args.resolution,
    ).to(device)
    generator.eval_mode()

    # strided shard: rank r owns global indices r, r+world_size, ... ; the union is exactly [0, n_total)
    my_global = np.arange(args.rank, n_total, args.world_size)
    iterator = range(0, len(my_global), args.batch_size)
    if args.rank == 0:
        iterator = tqdm(iterator, desc="generate")

    for i in iterator:
        g = my_global[i:i + args.batch_size]
        y = torch.from_numpy(labels[g]).to(device, non_blocking=True)
        seeds = torch.from_numpy(g.astype(np.int64) ^ np.int64(args.seed)).to(device)
        with torch.no_grad():
            z_gen = generator.standard_generation(
                batch_size=len(g),
                labels=y,
                use_cfg=args.use_cfg,
                device=device,
                seeds=seeds,
            )
            x_gen = tokenizer.latent_to_image(z_gen)
            samples = torch.clamp(127.5 * x_gen + 128.0, 0, 255).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

        # Save samples to disk as individual .png files, keyed by their global index
        for j, sample in enumerate(samples):
            Image.fromarray(sample).save(f"{generation_path}/{int(g[j]):06d}.png")

    # all ranks finish writing, then rank 0 packs the full folder into one .npz
    if args.distributed:
        dist.barrier()
    if args.rank == 0:
        sample_npz = create_npz_from_sample_folder(
            generation_path,
            num=n_total,
            labels=labels,
        )
        if args.compute_fid:
            fid, is_score = compute_openai_fid(
                args.fid_reference_path,
                sample_npz,
                args.inception_graph_path,
                args.fid_batch_size,
            )
            result_path = os.path.join(generation_path, f"gfid_{cfg_name}.json")
            save_eval_results(
                result_path,
                metric="gFID",
                fid=fid,
                inception_score=is_score,
                num_samples=n_total,
                use_cfg=args.use_cfg,
                reference_npz=args.fid_reference_path,
                sample_npz=sample_npz,
                checkpoint=args.eval_checkpoint,
            )
            print(f"gFID: {fid:.4f}, IS: {is_score:.4f}")
            print(f"Saved evaluation results to {result_path}")
        else:
            print(f"Saved gFID samples to {sample_npz}; run eval_fid.py in the TensorFlow environment.")
    if args.distributed:
        dist.barrier()
        dist.destroy_process_group()

if __name__ == '__main__':
    args = config.parse_arg()
    main_worker(args)
