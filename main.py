import os
import sys
import time

import torch
import pandas as pd
from torch import nn
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import config
from utils.util import Logger, LossManager, save_checkpoint
from utils.distributed import init_distributed_mode
from data.dataloader import build_dataloader
from models.losses import TrainingLoss
from models.tokenizer import Tokenizer
from models.generator import Generator 
from eval_epoch import eval_reconstruction_performance, eval_generative_performance

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

def is_main_process():
    """Check if current process is main (rank 0)."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank() == 0
    return int(os.environ.get('LOCAL_RANK', 0)) == 0

def main_worker(args):
    """Main training worker."""
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    # Setup DDP:
    init_distributed_mode(args)
    assert args.global_batch_size % dist.get_world_size() == 0, "Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    torch.cuda.set_device(device)
    
    model = Tokenizer(tokenizer_name=args.tokenizer_name, tokenizer_ckpt_path=args.tokenizer_ckpt_path, training_mode=args.training_mode)
    model = model.to(device)
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)

    loss_fn = TrainingLoss(args)

    # ============================================================
    # Setup Optimizers
    # ============================================================
    model_para = model.trainable_parameters()
    disc_para = list(loss_fn.discriminator.parameters()) if loss_fn.has_discriminator else []

    # print all trainable parameter names for debugging
    trainable_ids = {id(param) for param in model_para}
    for name, param in model.named_parameters():
        if id(param) in trainable_ids:
            print(name)
    
    optimizer = torch.optim.AdamW(model_para, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    optimizer_disc = torch.optim.AdamW(disc_para, lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay) if disc_para else None

    # ============================================================
    # Build Dataloaders
    # ============================================================
    train_dataloader, train_sampler, len_train_set = build_dataloader(args, split='train')
    val_dataloader, _, len_val_set = build_dataloader(args, split='val')
    
    if is_main_process():
        print(f"Train size: {len_train_set}, Val size: {len_val_set}")

    if getattr(args, "distributed", False):
        model = DDP(model.to(device), device_ids=[args.gpu], find_unused_parameters=True)
    model_module = model.module if hasattr(model, "module") else model
    model_module.train_mode()

    loss_fn = loss_fn.to(device)
    if getattr(args, "distributed", False) and any(param.requires_grad for param in loss_fn.parameters()):
        loss_fn = DDP(loss_fn, device_ids=[args.gpu], find_unused_parameters=True)

    loss_fn.train()
    loss_module = loss_fn.module if hasattr(loss_fn, "module") else loss_fn
    if loss_module.perceptual_loss is not None:
        loss_module.perceptual_loss.eval()
    if loss_module.fd_loss is not None:
        loss_module.fd_loss.eval_extractors()

    reconstruction_results_eval = {'epoch': [], 'rec_loss': [], 'psnr': [], 'ssim': [], 'lpips': [], 'rFID':[], 'rIS':[], 'rFD_convnext':[], 'rFD_dino':[], 'rFD_mae':[], 'rFD_siglip':[], 'rFD_clip':[]}
    generation_results_eval = {'epoch': [], 'gFID':[], 'gIS':[], 'gFD_convnext':[], 'gFD_dino':[], 'gFD_mae':[], 'gFD_siglip':[], 'gFD_clip':[]}
    train_loss = LossManager()

    if args.eval_epochs <= 0:
        raise ValueError("eval_epochs must be positive")

    if is_main_process():
        print("\nStart training...")

    if args.fd_weight > 0.0:
        # Initialize the feature queue before it is used by the training loss.
        filled = 0
        queue_size = loss_module.fd_loss.queue_size
        if train_sampler is not None:
            train_sampler.set_epoch(0)
        with torch.no_grad():
            for x, _ in train_dataloader:
                x = x.to(device, non_blocking=True)
                x_rec = model(x)
                filled = loss_module.fd_loss.updates(x_rec, filled=filled)
                # if is_main_process():
                #     print(f"Feature queue: {filled}/{queue_size}")
                if filled >= queue_size:
                    break
        loss_module.fd_loss.finalize()

    start_epoch = 1
    for epoch in range(start_epoch, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        if is_main_process():
            print(f"\n{'=' * 60}")
            print(f"Epoch {epoch}/{args.epochs}, LR: {optimizer.param_groups[0]['lr']:.6f}")
            print(f"{'=' * 60}")

        start_time = time.time()
        for step, (x, _) in enumerate(train_dataloader):
            x = x.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            x_rec = model(x)

            gen_loss, gen_loss_pack = loss_fn(
                x, x_rec,
                optimizer_idx=0,
                cur_epoch=epoch,
                last_layer=model_module.last_layer,
            )
            gen_loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model_para, 1.0)
            if torch.isfinite(grad_norm).item():
                optimizer.step()
            elif is_main_process():
                print(f"[step {step}] NaN/Inf generator grad norm; skipping optimizer step")

            disc_active = optimizer_disc is not None and epoch >= args.disc_start_epoch
            if disc_active:
                optimizer_disc.zero_grad(set_to_none=True)
                d_loss, d_loss_pack = loss_fn(
                    x, x_rec.detach(),
                    optimizer_idx=1,
                    cur_epoch=epoch,
                )
                d_loss.backward()
                disc_grad_norm = torch.nn.utils.clip_grad_norm_(disc_para, 1.0)
                if torch.isfinite(disc_grad_norm).item():
                    optimizer_disc.step()
                elif is_main_process():
                    print(f"[step {step}] NaN/Inf discriminator grad norm; skipping optimizer step")
                gen_loss_pack.add(d_loss_pack)

            train_loss.add_loss(gen_loss_pack)
            if is_main_process() and (step < 10 or (step + 1) % 10 == 0):
                print(train_loss.pprint(
                    window=50,
                    prefix=f'Epoch [{epoch}/{args.epochs}] Iter [{step+1}/{len(train_dataloader)}]',
                ))

        train_loss.clear()
        epoch_time = time.time() - start_time

        if is_main_process():
            print(f"Epoch {epoch} completed in {epoch_time:.1f}s")

        should_evaluate = epoch % args.eval_epochs == 0
        if should_evaluate and is_main_process():
            checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint-{args.saver_name_pre}-{epoch}.pth.tar')
            save_checkpoint({
                'epoch': epoch,
                'model': model_module.state_dict(),
                'optimizer': optimizer.state_dict(),
                'discriminator': loss_module.discriminator.state_dict() if loss_module.has_discriminator else None,
                'optimizer_disc': optimizer_disc.state_dict() if optimizer_disc is not None else None,
                'args': vars(args),
            }, is_best=False, filename=checkpoint_path)

        if getattr(args, "distributed", False):
            dist.barrier()

        if not should_evaluate:
            continue

        # Evaluation may construct models and reset RNG seeds. fork_rng keeps
        # those changes from affecting the following training epoch.
        with torch.random.fork_rng(devices=[device]):
            with torch.no_grad():
                reconstruction_pack = eval_reconstruction_performance(
                    model,
                    epoch,
                    val_dataloader,
                    len_val_set,
                    fid_stats_dir=args.fid_stats_dir,
                )

            if is_main_process():
                reconstruction_results_eval['epoch'].append(epoch)
                reconstruction_results_eval['rec_loss'].append(reconstruction_pack.rec_loss)
                reconstruction_results_eval['psnr'].append(reconstruction_pack.psnr)
                reconstruction_results_eval['ssim'].append(reconstruction_pack.ssim)
                reconstruction_results_eval['lpips'].append(reconstruction_pack.lpips)
                reconstruction_results_eval['rFID'].append(reconstruction_pack.rFID)
                reconstruction_results_eval['rIS'].append(reconstruction_pack.rIS)
                reconstruction_results_eval['rFD_convnext'].append(reconstruction_pack.rFD_convnext)
                reconstruction_results_eval['rFD_dino'].append(reconstruction_pack.rFD_dino)
                reconstruction_results_eval['rFD_mae'].append(reconstruction_pack.rFD_mae)
                reconstruction_results_eval['rFD_siglip'].append(reconstruction_pack.rFD_siglip)
                reconstruction_results_eval['rFD_clip'].append(reconstruction_pack.rFD_clip)

                print("\nReconstruction Evaluation Results:")
                print(f"  PSNR: {reconstruction_pack.psnr:.2f}")
                print(f"  SSIM: {reconstruction_pack.ssim:.4f}")
                print(f"  LPIPS: {reconstruction_pack.lpips:.4f}")
                print(f"  Rec Loss: {reconstruction_pack.rec_loss:.4f}")
                print(f"  rFID: {reconstruction_pack.rFID:.4f}")
                print(f"  rIS: {reconstruction_pack.rIS:.4f}")
                print(f"  rFD_convnext: {reconstruction_pack.rFD_convnext:.4f}")
                print(f"  rFD_dino: {reconstruction_pack.rFD_dino:.4f}")
                print(f"  rFD_mae: {reconstruction_pack.rFD_mae:.4f}")
                print(f"  rFD_siglip: {reconstruction_pack.rFD_siglip:.4f}")
                print(f"  rFD_clip: {reconstruction_pack.rFD_clip:.4f}")

                results_val_len = len(reconstruction_results_eval['epoch'])
                data_frame = pd.DataFrame(
                    data=reconstruction_results_eval,
                    index=range(1, results_val_len + 1),
                )
                data_frame.to_csv(
                    f'{args.results_dir}/eval_{args.saver_name_pre}_rec_results.csv',
                    index_label='index',
                )

            if args.training_mode == "decoder_only":
                generator = Generator(
                    generator_name=args.generator_name,
                    generator_ckpt_path=args.generator_ckpt_path,
                ).to(device)
                with torch.no_grad():
                    generation_pack = eval_generative_performance(
                        model,
                        generator,
                        fid_stats_dir=args.fid_stats_dir,
                        eval_num_samples=args.eval_num_samples,
                        batch_size=args.fid_batch_size,
                        seed=args.seed,
                        use_cfg=args.use_cfg,
                        generation_dtype=args.generation_dtype,
                    )

                if is_main_process():
                    generation_results_eval['epoch'].append(epoch)
                    generation_results_eval['gFID'].append(generation_pack.gFID)
                    generation_results_eval['gIS'].append(generation_pack.gIS)
                    generation_results_eval['gFD_convnext'].append(generation_pack.gFD_convnext)
                    generation_results_eval['gFD_dino'].append(generation_pack.gFD_dino)
                    generation_results_eval['gFD_mae'].append(generation_pack.gFD_mae)
                    generation_results_eval['gFD_siglip'].append(generation_pack.gFD_siglip)
                    generation_results_eval['gFD_clip'].append(generation_pack.gFD_clip)

                    print("\nGeneration Evaluation Results:")
                    print(f"  gFID: {generation_pack.gFID:.4f}")
                    print(f"  gIS: {generation_pack.gIS:.4f}")
                    print(f"  gFD_convnext: {generation_pack.gFD_convnext:.4f}")
                    print(f"  gFD_dino: {generation_pack.gFD_dino:.4f}")
                    print(f"  gFD_mae: {generation_pack.gFD_mae:.4f}")
                    print(f"  gFD_siglip: {generation_pack.gFD_siglip:.4f}")
                    print(f"  gFD_clip: {generation_pack.gFD_clip:.4f}")

                    data_frame = pd.DataFrame(
                        data=generation_results_eval,
                        index=range(1, len(generation_results_eval['epoch']) + 1),
                    )
                    data_frame.to_csv(
                        f'{args.results_dir}/eval_{args.saver_name_pre}_gen_results.csv',
                        index_label='index',
                    )

                del generator

        torch.cuda.empty_cache()

    if is_main_process():
        print("\n" + "=" * 70)
        print("Training complete! Saving final checkpoint...")
        print("=" * 70)

        checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint-{args.saver_name_pre}-final.pth.tar')
        save_checkpoint({
            'epoch': args.epochs,
            'model': model_module.state_dict(),
            'optimizer': optimizer.state_dict(),
            'discriminator': loss_module.discriminator.state_dict() if loss_module.has_discriminator else None,
            'optimizer_disc': optimizer_disc.state_dict() if optimizer_disc is not None else None,
            'args': vars(args),
        }, is_best=False, filename=checkpoint_path)

    if getattr(args, "distributed", False):
        dist.barrier()
        dist.destroy_process_group()

if __name__ == '__main__':
    os.environ['NCCL_TIMEOUT_IN_MS'] = '7200000'
    # parse arguments and set up configuration
    args = config.parse_arg()
    dict_args = vars(args)
    
    # Setup logging
    os.makedirs(args.saver_dir, exist_ok=True)
    sys.stdout = Logger(args.saver_dir, args.saver_name_pre)
    
    if is_main_process():
        print("Configuration:")
        for k, v in dict_args.items():
            print(f"  {k}: {v}")
        print()
    
    main_worker(args)
