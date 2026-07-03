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

def parse_arg():
    parser = argparse.ArgumentParser(description='Rollout-Aware Reconstruction for visual generative models.') 

    ### Dataset and Dataloader Configuration
    parser.add_argument('--dataset_dir', default="", type=str, help='the directory of dataset') 
    parser.add_argument('--dataset_name', default='ImageNet', help='the name of dataset', choices=['ImageNet'])
    parser.add_argument('--global_batch_size', type=int, default=128, help="the size of batch samples")
    parser.add_argument('--workers', default=6, type=int, metavar='N', help='number of data loader workers')
    parser.add_argument('--resolution', type=int, choices=[256, 384], default=256, help='resolution of train and test dataset')
    parser.add_argument('--channels', default=3, type=int, metavar='N', help='the channels of images')
    
    ### Model Configuration
    parser.add_argument('--tokenizer_name', default='llamagen-vq16', help='tokenizer model name.')
    parser.add_argument('--ar_name', default='llamagen-B', help='ar model name.')
    parser.add_argument('--rollout_rate', type=float, default=0.5, help='the rollout rate used in the Rollout-Aware Reconstruction pipeline.')
    parser.add_argument("--use_cfg", action="store_true", default=False)
    parser.add_argument('--cfg_omega', type=float, default=None, help='CFG scale')
    # Resolve the CFG scale.
    # If CFG is disabled, cfg_omega is always set to 1.0.
    # If CFG is enabled and args.cfg_omega is None, use the model's built-in cfg_omega.
    # Otherwise, override the built-in value with the user-specified cfg_omega.

    ### Loss Configuration
    parser.add_argument('--rec_weight', type=float, default=1.0, help='weight for reconstruction loss (MSE)')
    parser.add_argument('--perceptual_weight', type=float, default=1.0, help='weight for perceptual loss (LPIPS)')
    parser.add_argument('--disc_weight', type=float, default=0.7, help='weight for discriminator loss (for reconstruction)')
    parser.add_argument('--lecam_loss_weight', type=float, default=0.001,help='weight for LeCAM regularization')
    parser.add_argument('--disc_cr_loss_weight', type=float, default=4.0, help='disc_cr_loss_weight')
    parser.add_argument('--gram_loss_weight', type=float, default=10.0, help="gram_loss weight")

    ### Training Configuration
    parser.add_argument('--epochs', type=int, default=10, help="training epochs for decoder adaptation.")
    parser.add_argument('--disc_start_epoch', type=int, default=0, help='epoch to start discriminator training')
    parser.add_argument('--eval_epochs', type=int, default=1, help="epochs for each eval, 1 epochs for ImageNet.")
    parser.add_argument('--lr', default=1e-5, type=float, metavar='LR', help='initial learning rate.')
    parser.add_argument('--dropout', help='dropout for the model', type=float, default=0.0)
    parser.add_argument('--seed', help='random seed', type=int, default=3407)
    parser.add_argument('--weight_decay', help='weight decay for optimizer', type=float, default=0.0001)

    ## Directory Configuration
    parser.add_argument('--loaded_checkpoint', default="", type=str, help='the directory of load checkpoint, including checkpoint name and directory.')
    parser.add_argument('--checkpoint_dir', default="", type=str, help='the directory of checkpoint.')
    parser.add_argument('--results_dir', default="", type=str, help='the directory of results.')
    parser.add_argument('--saver_dir', default="", type=str, help='the directory of saver.')
    parser.add_argument('--reconstruction_dir', default="", type=str, help='the directory of saver.')
    parser.add_argument('--generation_dir', default="", type=str, help='the directory of saver.')
    parser.add_argument('--yaml_dir', default="", type=str, help='the directory of yaml file.')
    parser.add_argument('--ar_ckpt_path', default="", type=str, help='the directory of pretrained ar model checkpoint path.')
    parser.add_argument('--tokenizer_ckpt_path', default="", type=str, help='the directory of pretrained tokenizer model checkpoint path.')
    parser.add_argument('--nnodes', default=-1, type=int, help='node rank for distributed training.')
    parser.add_argument('--node_rank', default=-1, type=int, help='node rank for distributed training.')
    parser.add_argument('--local-rank', default=-1, type=int, help='node rank for distributed training')
    parser.add_argument('--dist-url', default='tcp://224.66.41.62:23456', type=str, help='url used to set up distributed training.')
    parser.add_argument('--dist-backend', default='nccl', type=str, help='distributed backend.')
    args = parser.parse_args()

    args.world_size = int(os.environ["WORLD_SIZE"])
    args.batch_size = round(args.global_batch_size/args.world_size)
    args.workers = min(max(0, args.workers), args.batch_size)

    ## resolve checkpoint paths by name from the model registry
    #from models.llamagen.registry import ckpt_path 
    #args.ar_ckpt_path = ckpt_path("ar", args.ar_name, args.resolution)
    #args.tokenizer_ckpt_path = ckpt_path("tokenizer", args.tokenizer_name)

    ## not specified to llamagen, could be others, e.g., BAR, possibly remove this

    args.data_pre = 'data_{}_{}'.format(args.dataset_name, args.resolution)
    args.model_pre = '{}_{}_{}_{}'.format(args.tokenizer_name, args.ar_name, args.rollout_rate, args.use_cfg)
    args.saver_name_pre =  args.model_pre + '_' + args.data_pre 

    dict_args = vars(args)
    config_name = args.saver_name_pre+'.yaml'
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