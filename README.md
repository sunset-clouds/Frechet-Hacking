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
