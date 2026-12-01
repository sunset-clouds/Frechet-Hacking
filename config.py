import json
import os
import random
import re
import subprocess
import sys
import time
import numpy as np
import torch
from collections import OrderedDict
from typing import Optional, Union
import argparse
import torch.distributed as dist
from utils.misc import str2bool
import ruamel.yaml as yaml
from models.registries import resolve_model_paths

def parse_arg():
    parser = argparse.ArgumentParser(description='Grounded Frechet Loss for Tokenizer Training.') 

    parser.add_argument("--eval_checkpoint", default="", help="Adapted tokenizer checkpoint; empty evaluates pretrained weights")
    parser.add_argument("--eval_name", default="vanilla")

    ### Dataset and Dataloader Configuration
    parser.add_argument('--dataset_dir', default="/datasets/", type=str, help='the directory of dataset') 
    parser.add_argument('--dataset_name', default='ImageNet', help='the name of dataset', choices=['ImageNet'])
    parser.add_argument('--global_batch_size', type=int, default=64, help="the size of batch samples")
    parser.add_argument('--workers', default=4, type=int, metavar='N', help='number of data loader workers')
    parser.add_argument('--resolution', type=int, choices=[256], default=256, help='resolution of train and test dataset')
    parser.add_argument('--channels', default=3, type=int, metavar='N', help='the channels of images')
    
    ### Model Configuration
    parser.add_argument('--tokenizer_name', default='iMF-sdvae', help='tokenizer model name', choices=['iMF-sdvae', 'llamagen-vq16', 'gigatok-vqss', 'titok-l32', 'titok-b64', 'var-vqvae', 'vavae', 'repae-sdvae', 'rae-dinov2b', 'maetok-b128'])
    parser.add_argument('--generator_name', default='iMF-B-2', help='generative model name', choices=['iMF-B-2', 'iMF-M-2', 'iMF-L-2', 'iMF-XL-2'])
    parser.add_argument('--extractor_name', default='Inception-v3', help="feature space(s) the FD loss scores in; comma-separated for several, e.g. 'SigLIP2,MAE,Inception-v3'. With several spaces, each gets its own EMA queue and is divided by its own detached value before summation; a single space also gets normalized. Choices: Inception-v3 ConvNeXt-v2 DINOv2 MAE SigLIP2 CLIP")
    parser.add_argument('--fd_loss_type', default='ema', help='FD-loss computation methods', choices=['ema', 'queue'])
    parser.add_argument("--use_cfg", action="store_true", default=True, help="whether to use classifier-free guidance during generation")
    # multi-space FD loss configs
    parser.add_argument('--fd_extractor_weights', type=float, nargs='+', default=None, help='one weight per space in --extractor_name order. Default is 1.0 each.')
    parser.add_argument('--fd_norm_eps', type=float, default=0.01, help="multi-space floor in normalized = raw / (raw.detach() + eps). Keeps the term finite as the FD approaches zero.")
    parser.add_argument('--fd_ema_beta', type=float, default=None, help='EMA decay for the generated-side moments; None uses the registry default. The forgetting window is 1/(1-beta) steps, so what transfers between setups is its ratio to the run length.')
    parser.add_argument('--fd_queue_size', type=int, default=None, help='Samples accumulated to initialise the moments before training; None uses the registry default. Under fd_loss_type=ema this is a warmup count, not an allocated buffer.')

    ### Loss Configuration
    parser.add_argument('--rec_weight', type=float, default=0.0, help='The weight for the reconstruction loss. Setting it to 0.0 disables this loss.')
    parser.add_argument('--perceptual_weight', type=float, default=0.0, help='weight for perceptual loss. Setting it to 0.0 disables this loss.')
    parser.add_argument('--disc_weight', type=float, default=0.0, help='weight for discriminator loss. Setting it to 0.0 disables this loss.')
    parser.add_argument('--fd_weight', type=float, default=0.0, help='The weight for the fd loss. Setting it to 0.0 disables this loss.')
    parser.add_argument('--lecam_loss_weight', type=float, default=0.001,help='weight for LeCAM regularization. This value is fixed.')
    parser.add_argument('--disc_cr_loss_weight', type=float, default=4.0, help='disc_cr_loss_weight. This value is fixed.')

    ### Training Configuration
    parser.add_argument('--epochs', type=int, default=5, help="training epochs for tokenizer adaptation.")
    parser.add_argument('--disc_start_epoch', type=int, default=0, help='epoch to start discriminator training, if disc_weight is not set to 0.0')
    parser.add_argument('--eval_epochs', type=int, default=1, help="epochs for each eval, 1 epochs for ImageNet.")
    parser.add_argument('--lr', default=1e-5, type=float, metavar='LR', help='initial learning rate.')
    parser.add_argument('--dropout', help='dropout for the model', type=float, default=0.0)
    parser.add_argument('--seed', help='random seed', type=int, default=3407)
    parser.add_argument('--weight_decay', help='weight decay for optimizer', type=float, default=0.0001)
    parser.add_argument('--training_mode', default='encoder_decoder', help='the training procedure of the tokenizer', choices=['encoder_only', 'decoder_only', 'encoder_decoder', 'from_scratch'])

    ## Directory Configuration
    # NOTE: Need to put them into task-specific paths, not general paths, so specify them in .sh files. The default paths are just for testing.
    parser.add_argument('--checkpoint_dir', default="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/checkpoint", type=str, help='the directory of checkpoint.')
    parser.add_argument('--results_dir', default="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/results", type=str, help='the directory of results.')
    parser.add_argument('--saver_dir', default="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver", type=str, help='the directory of saver.')
    parser.add_argument('--yaml_dir', default="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/yaml", type=str, help='the directory of yaml file.')
    parser.add_argument('--fid_stats_dir', default="/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reference_stats", type=str, help='the directory of fid_stats.')
    parser.add_argument('--generation_dtype', default='fp32', choices=['fp32', 'bf16'], help='autocast dtype for generation; released FD-Loss evaluation uses bf16.')
    parser.add_argument('--tokenizer_ckpt_path', default="", type=str, help='the directory of pretrained tokenizer model checkpoint path.')
    parser.add_argument('--generator_ckpt_path', default="", type=str, help='the directory of pretrained generator model checkpoint path.')
    parser.add_argument('--nnodes', default=-1, type=int, help='node rank for distributed training.')
    parser.add_argument('--node_rank', default=-1, type=int, help='node rank for distributed training.')
    parser.add_argument('--local-rank', default=-1, type=int, help='node rank for distributed training')
    parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str, help='url used to set up distributed training.')
    parser.add_argument('--dist-backend', default='nccl', type=str, help='distributed backend.')
    parser.add_argument('--fid_batch_size', default=64, type=int, help='OpenAI Inception evaluation batch size.')
    parser.add_argument('--eval_num_samples', default=50000, type=int, help='number of samples used for rFID/gFID.')
    parser.add_argument("--sampling_protocol",default="indexed",choices=["indexed", "fd_loss"],help="the sampling protocol for generation.")
    args = parser.parse_args()

    args = resolve_model_paths(args)

    args.world_size = int(os.environ.get("WORLD_SIZE", 1))
    args.batch_size = round(args.global_batch_size/args.world_size)
    args.workers = min(max(0, args.workers), args.batch_size)
    args.model_pre = '{}_{}_{}_{}_{}'.format(args.tokenizer_name, args.generator_name, args.extractor_name, args.fd_loss_type, args.training_mode)
    args.loss_pre = '{}_{}_{}_{}'.format(args.rec_weight, args.perceptual_weight, args.disc_weight, args.fd_weight)
    args.saver_name_pre =  args.model_pre + '_' + args.loss_pre 

    args.reconstruction_dir = os.path.join(args.saver_dir, 'reconstruction')
    args.generation_dir = os.path.join(args.saver_dir, 'generation')

    for path in [
        args.checkpoint_dir,
        args.results_dir,
        args.saver_dir,
        args.reconstruction_dir,
        args.generation_dir,
        args.yaml_dir,
    ]:
        if path:
            os.makedirs(path, exist_ok=True)

    dict_args = vars(args)
    config_name = args.saver_name_pre+'.yaml'
    if args.yaml_dir:
        with open(os.path.join(args.yaml_dir, config_name), 'w', encoding='utf-8') as f:
            file_yaml = yaml.YAML()
            file_yaml.dump(dict_args, f)
    
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return args
