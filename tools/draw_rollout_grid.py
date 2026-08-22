"""Draw aligned ImageNet reconstruction comparisons from saved PNG folders."""

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# cd /home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss
# .venv/bin/python tools/draw_rollout_grid.py

RANDOM_SEED = 2
RESIDUAL_SCALE = 4.0

RECONSTRUCTION_ROOT = Path(
    "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction"
)

CONFIG = "decoder_only"

DEFAULT_FD_DIR = (
    RECONSTRUCTION_ROOT
    / "A2-Training-mode-Ablation"
    / f"ImageNet_iMF-sdvae_256_{CONFIG}_final"
)
EXTRACTOR_ROOT = RECONSTRUCTION_ROOT / "A3-Extractor-Ablation"
EXTRACTOR_COLUMNS = [
    ("Inception-v3", DEFAULT_FD_DIR),
    ("CLIP", EXTRACTOR_ROOT / "ImageNet_iMF-sdvae_256_CLIP_final"),
    ("ConvNeXt-v2", EXTRACTOR_ROOT / "ImageNet_iMF-sdvae_256_ConvNeXt-v2_final"),
    ("DINOv2", EXTRACTOR_ROOT / "ImageNet_iMF-sdvae_256_DINOv2_final"),
    ("MAE", EXTRACTOR_ROOT / "ImageNet_iMF-sdvae_256_MAE_final"),
    ("SigLIP2", EXTRACTOR_ROOT / "ImageNet_iMF-sdvae_256_SigLIP2_final"),
]

IMAGENET_VAL_DIR = Path("/datasets/imagenet/val")
DEFAULT_ORIGINAL_DIR = RECONSTRUCTION_ROOT / "ImageNet_val_center_crop_256"
DEFAULT_VANILLA_DIR = (
    RECONSTRUCTION_ROOT / "ImageNet_iMF-sdvae_256_sdvae_vanilla"
)

DEFAULT_OUTPUT = RECONSTRUCTION_ROOT / "comparison_feature_extractors.png"
DEFAULT_RESIDUAL_OUTPUT = (
    RECONSTRUCTION_ROOT / f"residual_original_vanilla_fd_{CONFIG}.png"
)
IMAGE_EXTENSIONS = {".jpg",".jpeg",".png",".ppm",".bmp",".pgm",".tif",".tiff",".webp",}

CLASSES = [
    ("n01531178", "goldfinch"),  # class_index=11
    ("n02134084", "ice bear"),  # class_index=296
    ("n02109961", "Eskimo dog"),  # class_index=248
    ("n02093991", "Irish terrier"),  # class_index=184
    ("n01740131", "night snake"),  # class_index=60
    ("n03032252", "cinema"),  # class_index=498
    ("n02708093", "analog clock"),  # class_index=409
    ("n02206856", "bee"),  # class_index=309
    ("n04023962", "punching bag"),  # class_index=747
    ("n07697313", "cheeseburger"),  # class_index=933
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare original, vanilla, and extractor-specific FD-loss reconstructions."
        )
    )
    parser.add_argument("--original-dir", type=Path, default=DEFAULT_ORIGINAL_DIR)
    parser.add_argument("--vanilla-dir", type=Path, default=DEFAULT_VANILLA_DIR)
    parser.add_argument("--fd-dir", type=Path, default=DEFAULT_FD_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--residual-output", type=Path, default=DEFAULT_RESIDUAL_OUTPUT
    )
    parser.add_argument("--imagenet-val-dir", type=Path, default=IMAGENET_VAL_DIR)
    parser.add_argument(
        "--indices",
        type=int,
        nargs="+",
        help="Override CLASSES with exact global indices, e.g. --indices 0 50 100.",
    )
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def select_rows(imagenet_val_dir, indices):
    if indices is not None:
        if any(index < 0 for index in indices):
            raise ValueError("--indices must be non-negative")
        return [(f"{index:06d}.png", str(index)) for index in indices]

    if not imagenet_val_dir.is_dir():
        raise FileNotFoundError(
            f"ImageNet validation directory not found: {imagenet_val_dir}"
        )

    requested_synsets = {synset for synset, _ in CLASSES}
    selected_indices = {}
    global_index = 0
    class_dirs = sorted(path for path in imagenet_val_dir.iterdir() if path.is_dir())
    for class_dir in class_dirs:
        image_paths = sorted(
            path
            for path in class_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if class_dir.name in requested_synsets:
            if not image_paths:
                raise ValueError(f"No images found for ImageNet class {class_dir.name}")
            class_rng = random.Random(f"{RANDOM_SEED}:{class_dir.name}")
            within_class_index = class_rng.randrange(len(image_paths))
            selected_indices[class_dir.name] = global_index + within_class_index
        global_index += len(image_paths)

    missing_synsets = requested_synsets - selected_indices.keys()
    if missing_synsets:
        raise ValueError(f"ImageNet classes not found: {sorted(missing_synsets)}")

    return [
        (f"{selected_indices[synset]:06d}.png", readable_name)
        for synset, readable_name in CLASSES
    ]


def validate_rows(rows, directories):
    missing = [
        str(directory / filename)
        for directory in directories
        for filename, _ in rows
        if not (directory / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing aligned images:\n" + "\n".join(missing))


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def draw_grid(rows, columns, output, dpi):
    column_titles = [title for title, _ in columns]
    directories = [directory for _, directory in columns]
    fig, axes = plt.subplots(
        len(rows),
        len(directories),
        figsize=(3.2 * len(directories), 3.0 * len(rows)),
        squeeze=False,
    )

    for row, (filename, readable_name) in enumerate(rows):
        images = [load_rgb(directory / filename) for directory in directories]
        sizes = {image.size for image in images}
        if len(sizes) != 1:
            raise ValueError(
                f"Image sizes do not match for {filename}: {sorted(sizes)}"
            )

        for column, image in enumerate(images):
            axis = axes[row, column]
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(column_titles[column], fontsize=12)
            if column == 0:
                axis.set_ylabel(
                    readable_name,
                    rotation=0,
                    ha="right",
                    va="center",
                )
            image.close()

    # fig.suptitle("ImageNet validation reconstruction comparison", fontsize=14)
    fig.subplots_adjust(
        left=0.14,
        right=0.995,
        bottom=0.01,
        top=0.97,
        wspace=0.02,
        hspace=0.06,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_residual_grid(
    rows,
    original_dir,
    vanilla_dir,
    fd_dir,
    output,
    dpi,
    residual_scale=RESIDUAL_SCALE,
):
    column_titles = [
        "Original validation",
        "Vanilla SD-VAE",
        "SD-VAE + FD loss",
        f"{residual_scale:g}x |Vanilla - Original|",
        f"{residual_scale:g}x |FD - Original|",
    ]
    fig, axes = plt.subplots(
        len(rows),
        len(column_titles),
        figsize=(3.2 * len(column_titles), 3.0 * len(rows)),
        squeeze=False,
    )

    for row, (filename, readable_name) in enumerate(rows):
        original = load_rgb(original_dir / filename)
        vanilla = load_rgb(vanilla_dir / filename)
        fd = load_rgb(fd_dir / filename)
        images = [original, vanilla, fd]
        sizes = {image.size for image in images}
        if len(sizes) != 1:
            raise ValueError(
                f"Image sizes do not match for {filename}: {sorted(sizes)}"
            )

        original_array = np.asarray(original, dtype=np.float32)
        vanilla_residual = np.clip(
            residual_scale
            * np.abs(np.asarray(vanilla, dtype=np.float32) - original_array),
            0,
            255,
        ).astype(np.uint8)
        fd_residual = np.clip(
            residual_scale * np.abs(np.asarray(fd, dtype=np.float32) - original_array),
            0,
            255,
        ).astype(np.uint8)
        panels = [original, vanilla, fd, vanilla_residual, fd_residual]

        for column, panel in enumerate(panels):
            axis = axes[row, column]
            axis.imshow(panel)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(column_titles[column], fontsize=12)
            if column == 0:
                axis.set_ylabel(
                    readable_name,
                    rotation=0,
                    ha="right",
                    va="center",
                )

        for image in images:
            image.close()

    fig.subplots_adjust(
        left=0.14,
        right=0.995,
        bottom=0.01,
        top=0.97,
        wspace=0.02,
        hspace=0.06,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    columns = [
        ("Original validation", args.original_dir),
        ("Vanilla SD-VAE", args.vanilla_dir),
        ("Inception-v3", args.fd_dir),
        *EXTRACTOR_COLUMNS[1:],
    ]
    directories = [directory for _, directory in columns]
    rows = select_rows(args.imagenet_val_dir, args.indices)
    validate_rows(rows, directories)
    draw_grid(rows, columns, args.output, args.dpi)
    # draw_residual_grid(
    #     rows,
    #     args.original_dir,
    #     args.vanilla_dir,
    #     args.fd_dir,
    #     args.residual_output,
    #     args.dpi,
    # )
    print("Compared images:")
    for filename, readable_name in rows:
        print(f"  {readable_name}: {Path(filename).stem}")
    print(f"Saved grid: {args.output}")


if __name__ == "__main__":
    main()
