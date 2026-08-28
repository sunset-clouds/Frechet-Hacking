"""Train a tokenizer for a few steps on a handful of real images, in one training mode.

    python tools/smoke_train.py --tokenizer_name sdvae --training_mode decoder_only
    torchrun --standalone --nproc_per_node=2 tools/smoke_train.py --tokenizer_name sdvae

Checks the contract end to end: only trainable_parameters() receive gradients, the optimizer step
changes those and nothing else, the reconstruction loss goes down, and eval_mode restores a frozen
model that still reconstructs. Under torchrun the model is wrapped in DDP the way main.py does.
"""

import argparse
import glob
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.tokenizer import Tokenizer  # noqa: E402


def load_images(pattern, size, limit):
    from PIL import Image
    import torchvision.transforms as T
    paths = sorted(glob.glob(pattern))[:limit]
    if not paths:
        raise FileNotFoundError(f"no images matched {pattern}")
    prep = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor()])
    return torch.stack([prep(Image.open(p).convert("RGB")) for p in paths]) * 2 - 1


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return ok


def main(args):
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        torch.cuda.set_device(rank)
    else:
        rank = 0
    device = torch.device(f"cuda:{rank}")
    ok = True
    tok = Tokenizer(args.tokenizer_name, training_mode=args.training_mode).to(device)
    x = load_images(args.images, args.resolution, args.batch).to(device)
    psnr = lambda a, b: (-10 * torch.log10(((a - b) / 2).pow(2).mean())).item()

    tok.eval_mode()
    with torch.no_grad():
        before = psnr(tok.standard_reconstruction(x), x)
    tokens, codebook = tok.token_stats()
    if rank == 0:
        print(f"== {args.tokenizer_name} [{args.training_mode}{', ddp' if ddp else ''}]: "
              f"{tokens} latent {'tokens' if codebook else 'dims'}"
              f"{f', codebook {codebook}' if codebook else ''}, reconstruction {before:.2f} dB")

    params = tok.trainable_parameters()
    trainable = {id(p) for p in params}
    tok.train_mode()   # before DDP wraps it, as main.py does: DDP refuses an all-frozen module
    model = DDP(tok, device_ids=[rank], find_unused_parameters=True) if ddp else tok
    module = model.module if ddp else model
    ok &= check("train_mode marks exactly trainable_parameters()",
                all(p.requires_grad == (id(p) in trainable) for p in tok.parameters()),
                f"{sum(p.numel() for p in params) / 1e6:.1f}M trainable")
    frozen_before = {n: p.detach().clone() for n, p in tok.named_parameters() if id(p) not in trainable}

    opt = torch.optim.AdamW(params, lr=args.lr)
    losses = []
    for step in range(args.steps):
        rec = model(x)
        loss = F.mse_loss(rec, x)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:
            stray = [n for n, p in tok.named_parameters() if p.grad is not None and id(p) not in trainable]
            ok &= check("gradient stops at frozen parameters", not stray, f"stray: {stray[:3]}")
            got = sum(p.grad is not None for p in params)
            ok &= check("gradient reaches the trainable parameters", got > 0, f"{got}/{len(params)}")
            ok &= check("last_layer has a gradient", module.last_layer.grad is not None)
        opt.step()
        losses.append(loss.item())
    ok &= check("loss decreases", losses[-1] < losses[0], f"{losses[0]:.5f} -> {losses[-1]:.5f}")
    ok &= check("frozen weights unchanged",
                all(torch.equal(frozen_before[n], p.detach()) for n, p in tok.named_parameters()
                    if id(p) not in trainable))

    tok.eval_mode()
    with torch.no_grad():
        after = psnr(tok.standard_reconstruction(x), x)
    ok &= check("eval_mode after training", not any(p.requires_grad for p in tok.parameters()),
                f"{before:.2f} -> {after:.2f} dB on the training images")
    if rank == 0:
        print(f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        print("ALL PASS" if ok else "SOMETHING FAILED")
    if ddp:
        dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer_name", required=True)
    p.add_argument("--training_mode", default="decoder_only",
                   choices=["decoder_only", "encoder_decoder", "from_scratch"])
    p.add_argument("--images", default=os.environ.get("IMAGES", "/datasets/imagenet/val/n01440764/*.JPEG"))
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-5)
    raise SystemExit(main(p.parse_args()))
