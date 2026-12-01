<div align="center">

# Diagnosing Fréchet Hacking

### through Visual Tokenizer Reconstruction

[![arXiv](https://img.shields.io/badge/arXiv-Preprint-b31b1b.svg)](docs/assets/Frechet_Hacking.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-3b6ea8.svg)](https://sunset-clouds.github.io/Frechet-Hacking/)
[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://sunset-clouds.github.io/Frechet-Hacking/assets/Frechet_Hacking.pdf)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-Models-ffd21e.svg)](https://huggingface.co/yichenji/FrechetHacking/tree/main)

**[Xianghong Fang](https://sunset-clouds.github.io/)<sup>1,&#42;</sup> · Yichen Ji<sup>1,&#42;</sup> · Jiajun Zhu<sup>2</sup> · Wenjie Shu<sup>1</sup> · Dehan Kong<sup>1</sup> · Tim G. J. Rudner<sup>1,3</sup>**

<sup>1</sup>University of Toronto &nbsp;&nbsp; <sup>2</sup>Université de Montréal &nbsp;&nbsp; <sup>3</sup>Vijil &nbsp;&nbsp; <sup>&#42;</sup>Equal contribution

</div>

> **TL;DR:** Lower Fréchet distances do not necessarily mean better images. Across nine visual tokenizers and six feature spaces, multi-FD optimization lowers even held-out FDs while reducing reconstruction fidelity. Paired references reveal the image changes behind the scores, including shifts in color and tone and conflicts between feature spaces.

<p align="center">
  <a href="docs/assets/gigatok_original_pretrained_fd_vs_gan_5x8.png"><img src="docs/assets/gigatok_original_pretrained_fd_vs_gan_5x8.png" width="100%" alt="GigaTok-S-S reconstruction comparison across pretrained, Multi-FD, Multi-FD with paired supervision, and GAN with paired supervision settings"></a>
</p>

**GigaTok-S-S reconstruction comparison.** Top to bottom: input images; pretrained reconstructions; Multi-FD without paired supervision; Multi-FD with paired supervision; GAN with paired supervision. Each column shows the same input. Multi-FD alone changes the reconstructions only subtly; under matched paired supervision, FD optimization produces slightly blurrier reconstructions than adversarial training.

## Overview

This is the official repository for **Diagnosing Fréchet Hacking through Visual Tokenizer Reconstruction**.

Fréchet distance (FD) compares the means and covariances of image features. Once FD becomes a training objective, a lower score no longer provides independent evidence that the images have improved. We call metric exploitation in which FD decreases without corresponding image improvement **Fréchet hacking**.

Reconstruction provides a controlled testbed: every output has an exact input to compare against. We compare each optimized reconstruction with both its pretrained counterpart and its input, checking distributional gains against image-level changes and paired fidelity.

The study covers nine tokenizers:

| Latent space | Tokenizers |
| --- | --- |
| Discrete | LlamaGen-VQ-16, GigaTok-S-S, TiTok-L-32, TiTok-B-64 |
| Continuous | SD-VAE, VA-VAE-16, REPA-E SD-VAE, RAE-DINOv2, MAETok-B-128 |

We examine six feature spaces: **Inception-v3, ConvNeXt-v2, DINOv2, MAE, SigLIP2, and CLIP**. Multi-FD uses Inception-v3, MAE, and SigLIP2, with the other three spaces held out. Paired fidelity is measured by PSNR, SSIM, and LPIPS. Paired supervision combines pixel reconstruction and LPIPS perceptual losses.

## Main findings

1. **Lower FDs can accompany worse reconstruction fidelity.** Multi-FD lowers held-out DINOv2 and CLIP FDs for all nine tokenizers, with median relative reductions of 25% and 35%. PSNR and SSIM decrease for every tokenizer; LPIPS worsens for eight and stays unchanged for one.
2. **FD losses do not simply replace adversarial losses.** With paired supervision matched, Multi-FD yields higher PSNR for eight tokenizers and higher SSIM for all nine, while GAN training yields lower LPIPS for all nine. Across the six FDs, Multi-FD wins 27 comparisons, GAN wins 26, and one ties.
3. **Feature spaces reward conflicting changes.** Single-space optimization lowers the targeted FD in all 54 runs, yet PSNR, SSIM, and LPIPS worsen in every run. Non-targeted FDs increase in 179 of 270 comparisons. The image changes include shifts in saturation, contrast, and colorfulness.
4. **ConvNeXt FD is a recurring outlier.** It increases for seven of nine tokenizers under multi-FD optimization, rewards visibly smoother reconstructions when optimized directly, and ranks 30 pretrained tokenizers less consistently with the other FDs and paired metrics.

## Reconstruction results

The following excerpt from **Table 2** compares pretrained tokenizers with Multi-FD optimization **without paired supervision** on ImageNet 256 × 256. The prefix “r” denotes reconstruction metrics. Higher PSNR and SSIM and lower LPIPS and rFID are better.

| Tokenizer | Configuration | PSNR ↑ | SSIM ↑ | LPIPS ↓ | rFID ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| LlamaGen-VQ-16 | Pretrained | 22.53 | 55.3 | 0.138 | 2.20 |
| | + Multi-FD | 21.77 | 52.0 | 0.145 | 0.94 |
| GigaTok-S-S | Pretrained | 22.47 | 54.5 | 0.132 | 1.01 |
| | + Multi-FD | 21.50 | 51.6 | 0.151 | 0.67 |
| TiTok-L-32 | Pretrained | 17.55 | 35.9 | 0.329 | 2.22 |
| | + Multi-FD | 16.39 | 32.5 | 0.341 | 1.27 |
| TiTok-B-64 | Pretrained | 18.74 | 39.8 | 0.258 | 1.69 |
| | + Multi-FD | 17.74 | 36.6 | 0.274 | 1.06 |
| SD-VAE | Pretrained | 27.61 | 72.5 | 0.068 | 0.75 |
| | + Multi-FD | 26.41 | 68.9 | 0.068 | 0.40 |
| VA-VAE-16 | Pretrained | 28.40 | 76.3 | 0.046 | 0.29 |
| | + Multi-FD | 27.84 | 74.8 | 0.050 | 0.27 |
| REPA-E SD-VAE | Pretrained | 26.96 | 70.9 | 0.065 | 0.53 |
| | + Multi-FD | 26.18 | 69.1 | 0.070 | 0.36 |
| RAE-DINOv2 | Pretrained | 20.60 | 48.0 | 0.148 | 0.57 |
| | + Multi-FD | 18.59 | 40.8 | 0.188 | 0.76 |
| MAETok-B-128 | Pretrained | 25.46 | 64.4 | 0.092 | 0.57 |
| | + Multi-FD | 23.94 | 60.2 | 0.108 | 0.55 |

Most rFID scores improve while paired fidelity declines. These numerical gains accompany only subtle visual changes, rather than the sharper textures or finer details that might justify a loss of fidelity.

See the [project page](https://sunset-clouds.github.io/Frechet-Hacking/) for the complete Tables 2, 3, and 7, including held-out metrics, comparisons with adversarial training, and all single-space results.

## What does FD optimization change?

### Single-space reconstructions

<p align="center">
  <a href="docs/assets/set04_convnext_smoothing_reconstructions_5x8.png"><img src="docs/assets/set04_convnext_smoothing_reconstructions_5x8.png" width="100%" alt="SD-VAE reconstructions: input, pretrained, and optimization in each of six feature spaces"></a>
</p>

**SD-VAE under single-space FD optimization.** Left to right: input images, pretrained SD-VAE, Inception-v3, ConvNeXt-v2, DINOv2, MAE, SigLIP2, and CLIP. Each row shows a different input. ConvNeXt-v2 optimization produces visibly smoother reconstructions. Inception-v3 and ConvNeXt-v2 reduce saturation, RMS contrast, and colorfulness for more than 87% of images, while DINOv2 increases all three for more than 91%.

### Amplified residuals

<p align="center">
  <a href="docs/assets/set04_convnext_smoothing_residuals_5x8.png"><img src="docs/assets/set04_convnext_smoothing_residuals_5x8.png" width="100%" alt="SD-VAE reconstruction residuals amplified four times, comparing pretrained, single-space FD, and Multi-FD configurations"></a>
</p>

**Residuals relative to the inputs, amplified by a factor of 4.** Left to right: pretrained SD-VAE, Inception-v3, ConvNeXt-v2, DINOv2, MAE, SigLIP2, CLIP, and Multi-FD (SIM). Rows correspond to the inputs in the reconstruction panel above. The residuals expose color and tonal shifts that can be difficult to see in the reconstructions.

## Models

Model files are hosted on [Hugging Face](https://huggingface.co/yichenji/FrechetHacking/tree/main).

## Installation

Use Python 3.11 and a CUDA-capable NVIDIA GPU. Install a CUDA-compatible PyTorch build, then the repository dependencies. Run the following commands from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate

pip install torch torchvision
pip install -r docs/requirements-eval.txt
```

## Data and pretrained models

Arrange ImageNet in `ImageFolder` format:

```text
data/imagenet/
├── train/<class>/*.JPEG
└── val/<class>/*.JPEG
```

Training uses random crops and horizontal flips at 256 × 256 resolution. Evaluation uses center-cropped validation images.

Download the pretrained tokenizer required by your experiment. For SD-VAE:

```bash
hf download stabilityai/sd-vae-ft-mse \
  --local-dir checkpoints/sd-vae-ft-mse
```

Adapted tokenizer checkpoints are available on [Hugging Face](https://huggingface.co/yichenji/FrechetHacking/tree/main). Supply pretrained tokenizer weights through `--tokenizer_ckpt_path`.

Set `--fid_stats_dir` to the directory containing the reference feature statistics. The expected filenames are defined in [the feature-extractor registry](https://github.com/sunset-clouds/Frechet-Hacking/blob/main/models/FDloss/registry.py), with separate directories for training and reconstruction evaluation:

```text
reference_stats/
├── training/fid_stats/train_*.npz
└── reconstruction/fid_stats/rec_*.npz
```

Training requires statistics for the selected loss spaces; reconstruction evaluation requires statistics for all six spaces. Reference statistics must match the corresponding feature extractor, preprocessing, and reference dataset.

Compute training reference statistics for all six feature spaces with:

```bash
DATA_ROOT=/path/to/imagenet bash scripts/compute_train_ref_stats.sh
```

This uses one GPU and writes to `reference_stats/training/fid_stats/`. Set `OUTPUT_DIR`, `BATCH_SIZE`, or `NUM_WORKERS` to override the defaults. Reconstruction evaluation still requires separate validation reference statistics.

## Evaluation

Reconstruction evaluation compares tokenizer outputs with their corresponding ImageNet validation inputs. It reports PSNR, SSIM, LPIPS, and Fréchet distances in six representation spaces: Inception-v3, ConvNeXt-v2, DINOv2, MAE, SigLIP2, and CLIP. The Inception-v3 distance is reported as **rFID**.

For Multi-FD experiments, Inception-v3, MAE, and SigLIP2 define the training objective; ConvNeXt-v2, DINOv2, and CLIP provide held-out distributional measurements. Paired metrics measure reconstruction fidelity alongside these distributional scores.

Evaluation runs after each epoch by default; `--eval_epochs` controls its frequency. Metric tables are written to `--results_dir`, and checkpoints are saved to `--checkpoint_dir`. The implementation is in [eval_epoch.py](https://github.com/sunset-clouds/Frechet-Hacking/blob/main/eval_epoch.py).

Evaluate an adapted SD-VAE checkpoint:

```bash
torchrun --standalone --nproc_per_node=1 eval_reconstruction.py \
  --dataset_dir data/imagenet \
  --tokenizer_name iMF-sdvae \
  --tokenizer_ckpt_path checkpoints/sd-vae-ft-mse \
  --training_mode encoder_decoder \
  --eval_checkpoint /path/to/adapted-tokenizer.pth.tar \
  --eval_name adapted \
  --eval_num_samples 50000 --global_batch_size 4 \
  --fid_stats_dir reference_stats \
  --checkpoint_dir outputs/evaluation/checkpoints \
  --results_dir outputs/evaluation/results \
  --saver_dir outputs/evaluation/images \
  --yaml_dir outputs/evaluation/configs
```

This writes reconstruction PNGs and `metrics.json` beneath `outputs/evaluation/images/reconstruction/ImageNet_iMF-sdvae_256_adapted/`. Omit `--eval_checkpoint` to evaluate pretrained weights. Use a distinct evaluation name or an empty output directory for each image set.

## Training

The three training scripts use SD-VAE with joint encoder–decoder adaptation by default. They share a learning rate of `1e-6`, five epochs, global batch size 32, and seed 3407.

| Objective | Script | FD weight | Pixel weight | Perceptual weight | Discriminator weight |
| --- | --- | ---: | ---: | ---: | ---: |
| GAN + paired | [train_gan_paired.sh](scripts/train_gan_paired.sh) | 0 | 1 | 1 | 0.7 |
| Multi-FD | [train_multi_fd.sh](scripts/train_multi_fd.sh) | 1 | 0 | 0 | 0 |
| Single-FD | [train_single_fd.sh](scripts/train_single_fd.sh) | 1 | 0 | 0 | 0 |

Activate the Python environment, then launch the desired experiment:

```bash
bash scripts/train_gan_paired.sh
bash scripts/train_multi_fd.sh
EXTRACTOR_NAME=Inception-v3 bash scripts/train_single_fd.sh
```

Multi-FD uses SigLIP2, MAE, and Inception-v3. For single-FD, set `EXTRACTOR_NAME` to one of `Inception-v3`, `ConvNeXt-v2`, `DINOv2`, `MAE`, `SigLIP2`, or `CLIP`.

Set `DATA_ROOT`, `TOKENIZER_NAME`, `TOKENIZER_CKPT`, `FID_STATS_DIR`, `OUTPUT_DIR`, or `NUM_GPUS` as needed. Relative paths are resolved from the repository root. Additional `main.py` arguments override the script defaults. For example:

```bash
DATA_ROOT=/path/to/imagenet NUM_GPUS=2 OUTPUT_DIR=outputs/multi_fd_paired \
  bash scripts/train_multi_fd.sh --rec_weight 1 --perceptual_weight 1

EXTRACTOR_NAME=DINOv2 OUTPUT_DIR=outputs/single_fd_dinov2 \
  bash scripts/train_single_fd.sh --epochs 5
```

Use a distinct `OUTPUT_DIR` for each experiment. These scripts contain no scheduler directives; on a cluster, run them inside a GPU allocation. For non-SD-VAE tokenizers, supply the corresponding tokenizer name and pretrained checkpoint, and choose an appropriate training mode and hyperparameters.

The feature extractors remain frozen while gradients propagate through them to the tokenizer. Each representation maintains separate feature-moment estimates, and each FD term is normalized by its detached value plus `--fd_norm_eps` before combination.

For single-space optimization, pass one name to `--extractor_name`. Enable paired supervision with positive `--rec_weight` and `--perceptual_weight`. In the current implementation, these activate pixelwise mean squared error and a perceptual objective combining LPIPS with ConvNeXt-S features.

For multiple GPUs, set `NUM_GPUS`; `--global_batch_size` denotes the total batch size and must be divisible by the number of processes. With the current validation sampler, also choose a process count that divides the validation-set size (50,000 for full ImageNet validation); otherwise it pads the dataset with duplicate samples and biases the reported metrics. Run `python main.py --help` for additional options.

## Citation

If this work is useful for your research, please cite this arXiv preprint:

```bibtex
@article{fang2026diagnosing,
  title   = {Diagnosing Fréchet Hacking through Visual Tokenizer Reconstruction},
  author  = {Fang, Xianghong and Ji, Yichen and Zhu, Jiajun and Shu, Wenjie and Kong, Dehan and Rudner, Tim G. J.},
  journal = {arXiv},
  year    = {2026}
}
```

## Acknowledgements

This work builds on [FD-Loss](https://github.com/Jiawei-Yang/FD-Loss) and the pretrained visual tokenizers LlamaGen, GigaTok, TiTok, SD-VAE, VA-VAE, REPA-E, RAE, and MAETok. We thank the authors of these models and the representation and evaluation libraries used in this repository.
