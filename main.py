import os
import sys
import time
import warnings
import logging

import torch
import numpy as np
import pandas as pd
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch import nn
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

import config
from utils.util import Logger, LossManager, Pack, save_checkpoint
from utils.distributed import init_distributed_mode
from data.dataloader import build_dataloader
from models.losses import TrainingLoss
from models.tokenizer import Tokenizer
from models.generator import Generator 
from eval_epoch import eval_reconstruction_performance, eval_generative_performance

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
    assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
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
    model.module.train_mode()

    loss_fn = loss_fn.to(device)
    if getattr(args, "distributed", False) and any(param.requires_grad for param in loss_fn.parameters()):
        loss_fn = DDP(loss_fn, device_ids=[args.gpu])
    loss_fn.train()
    if loss_fn.module.perceptual_loss is not None:
        loss_fn.module.perceptual_loss.eval()
    if loss_fn.module.fd_loss is not None: 
        loss_fn.module.fd_loss.extractor.eval()

    reconstruction_results_eval = {'epoch': [], 'psnr': [], 'ssim': [], 'lpips': [], 'rec_loss': [], 'rFID':[], 'rIS':[], 'rFD_convnext':[], 'rFD_dino':[], 'rFD_mae':[], 'rFD_siglip':[], 'rFD_clip':[]}
    generation_results_eval = {'gFID':[], 'gIS':[], 'gFD_convnext':[], 'gFD_dino':[], 'gFD_mae':[], 'gFD_siglip':[], 'gFD_clip':[]}
    

    # TODO: validate eval_reconstruction and eval_generation
    epoch = 1
    with torch.no_grad():
        results_pack = eval_reconstruction_performance(model, epoch, val_dataloader, len_val_set, fid_stats_dir=args.fid_stats_dir)
    
    if is_main_process():
        reconstruction_results_eval['epoch'].append(epoch)
        reconstruction_results_eval['psnr'].append(results_pack.psnr)
        reconstruction_results_eval['ssim'].append(results_pack.ssim)
        reconstruction_results_eval['lpips'].append(results_pack.lpips)
        reconstruction_results_eval['rec_loss'].append(results_pack.rec_loss)
        reconstruction_results_eval['rFID'].append(results_pack.rFID)
        reconstruction_results_eval['rIS'].append(results_pack.rIS)
        reconstruction_results_eval['rFD_convnext'].append(results_pack.rFD_convnext)
        reconstruction_results_eval['rFD_dino'].append(results_pack.rFD_dino)
        reconstruction_results_eval['rFD_mae'].append(results_pack.rFD_mae)
        reconstruction_results_eval['rFD_siglip'].append(results_pack.rFD_siglip)
        reconstruction_results_eval['rFD_clip'].append(results_pack.rFD_clip)
                        
        print(f"\nReconstruction Evaluation Results:")
        print(f"  PSNR: {results_pack.psnr:.2f}")
        print(f"  SSIM: {results_pack.ssim:.4f}")
        print(f"  LPIPS: {results_pack.lpips:.4f}")
        print(f"  Rec Loss: {results_pack.rec_loss:.4f}")
        print(f"  rFID: {results_pack.rFID:.4f}")
        print(f"  rIS: {results_pack.rIS:.4f}")
        print(f"  rFD_convnext: {results_pack.rFD_convnext:.4f}")
        print(f"  rFD_dino: {results_pack.rFD_dino:.4f}")
        print(f"  rFD_mae: {results_pack.rFD_mae:.4f}")
        print(f"  rFD_siglip: {results_pack.rFD_siglip:.4f}")
        print(f"  rFD_clip: {results_pack.rFD_clip:.4f}")
    
        # Save results
        results_val_len = len(reconstruction_results_eval['epoch'])
        data_frame = pd.DataFrame(data=reconstruction_results_eval, index=range(1, results_val_len + 1))
        data_frame.to_csv(
            f'{args.results_dir}/eval_{args.saver_name_pre}_rec_results.csv', 
            index_label='index'
        )


    ### similar to reconstruction, final epoch, evaluate the generation performance
    if args.training_mode == "decoder_only":
        generator = Generator(generator_name=args.generator_name, ckpt_path=args.generator_ckpt_path)
        generator = generator.to(device)
        if getattr(args, "distributed", False):
            generator = DDP(generator.to(device), device_ids=[args.gpu], find_unused_parameters=True)

        results_pack = eval_generative_performance(model, generator, fid_stats_dir=args.fid_stats_dir)
        # save to csv file, follow reconstruction results, save to results_dir
        generation_results_eval['epoch'].append(epoch)
        generation_results_eval['gen_loss'].append(results_pack.gen_loss)
        generation_results_eval['gFID'].append(results_pack.gFID)
        generation_results_eval['gIS'].append(results_pack.gIS)
        generation_results_eval['gFD_convnext'].append(results_pack.gFD_convnext)
        generation_results_eval['gFD_dino'].append(results_pack.gFD_dino)
        generation_results_eval['gFD_mae'].append(results_pack.gFD_mae)
        generation_results_eval['gFD_siglip'].append(results_pack.gFD_siglip)
        generation_results_eval['gFD_clip'].append(results_pack.gFD_clip)

        print(f"\nGeneration Evaluation Results:")
        print(f"  gFID: {results_pack.gFID:.4f}")
        print(f"  gIS: {results_pack.gIS:.4f}")
        print(f"  gFD_convnext: {results_pack.gFD_convnext:.4f}")
        print(f"  gFD_dino: {results_pack.gFD_dino:.4f}")
        print(f"  gFD_mae: {results_pack.gFD_mae:.4f}")
        print(f"  gFD_siglip: {results_pack.gFD_siglip:.4f}")
        print(f"  gFD_clip: {results_pack.gFD_clip:.4f}")

        data_frame = pd.DataFrame(data=generation_results_eval, index=range(1, len(generation_results_eval['epoch']) + 1))
        data_frame.to_csv(
            f'{args.results_dir}/eval_{args.saver_name_pre}_gen_results.csv', index_label='index')

    '''
    train_loss = LossManager()
    if is_main_process():
        print("\nStart training...")

    if fd_weight > 0.0:
        ### initialize the FeatureQueue to avoid unstable training
        filled = 0
        if train_sampler is not None:
            train_sampler.set_epoch(0)
        for step, (x, _) in enumerate(train_dataloader):
            with torch.autocast(device_type='cuda', dtype=torch.float32):
                x = x.to(device, non_blocking=True)
                x_rec = model(x)
                if filled < 50000:
                    filled  = loss_fn.module.fd_loss.updates(x_rec,  filled=filled)
                    print("filled:", filled)
                else:
                    break
        loss_fn.module.fd_loss.finalize()
        
    start_epoch =  1
    '''
    ########### commented out for now before we validate the eval_reconstruction and eval_generation functions
    # for epoch in range(start_epoch, args.epochs + 1):
    #     if train_sampler is not None:
    #         train_sampler.set_epoch(epoch)
        
    #     if is_main_process():
    #         print(f"\n{'=' * 60}")
    #         print(f"Epoch {epoch}/{args.epochs}, LR: {optimizer.param_groups[0]['lr']:.6f}")
    #         print(f"{'=' * 60}")
        
    #     start_time = time.time()
    #     for step, (x, labels) in enumerate(train_dataloader):
    #         with torch.autocast(device_type='cuda', dtype=torch.float32):
    #             x = x.to(device, non_blocking=True)
    #             labels = labels.to(device, non_blocking=True)

    #             optimizer.zero_grad()
    #             x_rec = model(x)

    #             gen_loss, gen_loss_pack = loss_fn(
    #                 x, x_rec,
    #                 optimizer_idx=0, 
    #                 cur_epoch=epoch, 
    #                 last_layer=model.module.last_layer
    #             )
    #             gen_loss.backward()
    #             if torch.distributed.is_initialized():
    #                 for p in model_para:
    #                     if p.grad is not None:
    #                         torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.AVG)

    #            grad_norm = torch.nn.utils.clip_grad_norm_(model_para, 1.0)
    #            if torch.isfinite(grad_norm):
    #                optimizer.step()
    #            else:
    #                logger.warning(f"[step {step}] NaN/Inf grad_norm — skipping optimizer & EMA update")

    #             disc_active = optimizer_disc is not None and epoch >= args.disc_start_epoch
    #             if disc_active:
    #                 optimizer_disc.zero_grad()
    #                 d_loss, d_loss_pack = loss_fn(
    #                     x, x_rec.detach(),
    #                     optimizer_idx=1, 
    #                     cur_epoch=epoch
    #                 )
    #                 d_loss.backward()
    #                 torch.nn.utils.clip_grad_norm_(disc_para, 1.0)
    #                 optimizer_disc.step()
    #                 gen_loss_pack.add(d_loss_pack)
    #             torch.cuda.synchronize()

    #         train_loss.add_loss(gen_loss_pack)
    #         if is_main_process() and (step < 10 or (step + 1) % 10 == 0):
    #             print(train_loss.pprint(
    #                 window=50, 
    #                 prefix=f'Epoch [{epoch}/{args.epochs}] Iter [{step+1}/{len(train_dataloader)}]'
    #             ))

    #     train_loss.clear()
    #     epoch_time = time.time() - start_time
        
    #     if is_main_process():
    #         print(f"Epoch {epoch} completed in {epoch_time:.1f}s")

    #     # ============================================================
    #     # Save checkpoint
    #     # ============================================================
    #     if epoch % args.eval_epochs == 0 and is_main_process():
    #         model.train()
    #         checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint-{args.saver_name_pre}-{epoch}.pth.tar')
    #         save_checkpoint({
    #             'epoch': epoch,
    #             'model': model.module.state_dict(),
    #             'optimizer': optimizer.state_dict(),
    #             'discriminator': loss_fn.module.discriminator.state_dict() if loss_fn.module.has_discriminator else None,
    #             'optimizer_disc': optimizer_disc.state_dict() if optimizer_disc is not None else None,
    #             'args': vars(args),
    #         }, is_best=False, filename=checkpoint_path)
    #         model.module.train_mode()
        
    #     if getattr(args, "distributed", False):
    #         dist.barrier()

    #     # ============================================================
    #     # Evaluation
    #     # ============================================================
    #     if epoch % args.eval_epochs == 0:
    #         with torch.no_grad():
    #             results_pack = eval_reconstruction_performance(model, epoch, val_dataloader, len_val_set, fid_stats_dir=args.fid_stats_dir)
            
    #         if is_main_process():
    #             results_eval['epoch'].append(epoch)
    #             results_eval['psnr'].append(results_pack.psnr)
    #             results_eval['ssim'].append(results_pack.ssim)
    #             results_eval['lpips'].append(results_pack.lpips)
    #             results_eval['rec_loss'].append(results_pack.rec_loss)
    #             results_eval['rFID'].append(results_pack.rFID)
    #             results_eval['rIS'].append(results_pack.rIS)
    #             results_eval['rFD_convnext'].append(results_pack.rFD_convnext)
    #             results_eval['rFD_dino'].append(results_pack.rFD_dino)
    #             results_eval['rFD_mae'].append(results_pack.rFD_mae)
    #             results_eval['rFD_siglip'].append(results_pack.rFD_siglip)
    #             results_eval['rFD_clip'].append(results_pack.rFD_clip)
                                
    #             print(f"\nEvaluation Results:")
    #             print(f"  PSNR: {results_pack.psnr:.2f}")
    #             print(f"  SSIM: {results_pack.ssim:.4f}")
    #             print(f"  LPIPS: {results_pack.lpips:.4f}")
    #             print(f"  Rec Loss: {results_pack.rec_loss:.4f}")
    #             print(f"  rFID: {results_pack.rFID:.4f}")
    #             print(f"  rIS: {results_pack.rIS:.4f}")
    #             print(f"  rFD_convnext: {results_pack.rFD_convnext:.4f}")
    #             print(f"  rFD_dino: {results_pack.rFD_dino:.4f}")
    #             print(f"  rFD_mae: {results_pack.rFD_mae:.4f}")
    #             print(f"  rFD_siglip: {results_pack.rFD_siglip:.4f}")
    #             print(f"  rFD_clip: {results_pack.rFD_clip:.4f}")
            
    #             # Save results
    #             results_val_len = len(results_eval['epoch'])
    #             data_frame = pd.DataFrame(data=results_eval, index=range(1, results_val_len + 1))
    #             data_frame.to_csv(
    #                 f'{args.results_dir}/eval_{args.saver_name_pre}_rec_results.csv', 
    #                 index_label='index'
    #             )

    # # ============================================================
    # # Final checkpoint
    # # ============================================================
    # if is_main_process():
    #     model.train()
    #     print("\n" + "=" * 70)
    #     print("Training complete! Saving final checkpoint...")
    #     print("=" * 70)
        
    #     checkpoint_path = os.path.join(args.checkpoint_dir, f'checkpoint-{args.saver_name_pre}-final.pth.tar')
    #     save_checkpoint({
    #         'epoch': args.epochs,
    #         'model': model.module.state_dict(),
    #         'optimizer': optimizer.state_dict(),
    #         'discriminator': loss_fn.module.discriminator.state_dict() if loss_fn.module.has_discriminator else None,
    #         'optimizer_disc': optimizer_disc.state_dict() if optimizer_disc is not None else None,
    #         'args': vars(args),
    #     }, is_best=False, filename=checkpoint_path)


    # ### similar to reconstruction, final epoch, evaluate the generation performance
    # if args.training_mode == "decoder_only":
    #     generator = Generator(generator_name=args.generator_name)
    #     generator = generator.to(device)
    #     if getattr(args, "distributed", False):
    #         generator = DDP(generator.to(device), device_ids=[args.gpu], find_unused_parameters=True)

    #     results_pack = eval_reconstruction_performance(model, generator, fid_stats_dir=args.fid_stats_dir)
    #     # save to csv file, follow reconstruction results, save to results_dir

    #     data_frame.to_csv(f'{args.results_dir}/eval_{args.saver_name_pre}_gen_results.csv', index_label='index')

    
    # if getattr(args, "distributed", False):
    #     dist.destroy_process_group()

if __name__ == '__main__':
    os.environ['NCCL_TIMEOUT_IN_MS'] = '7200000'
    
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
