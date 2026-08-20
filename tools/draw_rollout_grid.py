"""Draw aligned ImageNet reconstruction comparisons from saved PNG folders."""

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


RECONSTRUCTION_ROOT = Path(
    "/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction"
)
DEFAULT_ORIGINAL_DIR = RECONSTRUCTION_ROOT / "ImageNet_val_center_crop_256"
DEFAULT_VANILLA_DIR = (
    RECONSTRUCTION_ROOT / "ImageNet_iMF-sdvae_256_sdvae_ft_mse_vanilla"
)
DEFAULT_FD_DIR = (
    RECONSTRUCTION_ROOT
    / "A2-Training-mode-Ablation"
    / "ImageNet_iMF-sdvae_256_decoder_only_final"
)
DEFAULT_OUTPUT = RECONSTRUCTION_ROOT / "comparison_original_vanilla_fd.png"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare aligned original, vanilla SD-VAE, and FD-loss SD-VAE PNGs."
        )
    )
    parser.add_argument("--original-dir", type=Path, default=DEFAULT_ORIGINAL_DIR)
    parser.add_argument("--vanilla-dir", type=Path, default=DEFAULT_VANILLA_DIR)
    parser.add_argument("--fd-dir", type=Path, default=DEFAULT_FD_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--indices",
        type=int,
        nargs="+",
        help="Exact global ImageNet indices to plot, e.g. --indices 0 50 100.",
    )
    selection.add_argument(
        "--num-images",
        type=int,
        default=8,
        help="Number of aligned images to sample when --indices is omitted.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def png_names(directory):
    if not directory.is_dir():
        raise FileNotFoundError(f"Image directory not found: {directory}")
    return {path.name for path in directory.glob("*.png")}


def select_names(directories, indices, num_images, seed):
    if indices is not None:
        if any(index < 0 for index in indices):
            raise ValueError("--indices must be non-negative")
        names = [f"{index:06d}.png" for index in indices]
        missing = [
            str(directory / name)
            for directory in directories
            for name in names
            if not (directory / name).is_file()
        ]
        if missing:
            raise FileNotFoundError("Missing aligned images:\n" + "\n".join(missing))
        return names

    if num_images <= 0:
        raise ValueError("--num-images must be positive")
    common = set.intersection(*(png_names(directory) for directory in directories))
    if len(common) < num_images:
        raise ValueError(
            f"Requested {num_images} images, but only {len(common)} aligned PNGs exist"
        )
    return sorted(random.Random(seed).sample(sorted(common), num_images))


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def draw_grid(names, directories, output, dpi):
    column_titles = [
        "Original validation",
        "Vanilla SD-VAE",
        "SD-VAE + FD loss",
    ]
    fig, axes = plt.subplots(
        len(names),
        len(directories),
        figsize=(3.2 * len(directories), 3.0 * len(names)),
        squeeze=False,
    )

    for row, name in enumerate(names):
        images = [load_rgb(directory / name) for directory in directories]
        sizes = {image.size for image in images}
        if len(sizes) != 1:
            raise ValueError(f"Image sizes do not match for {name}: {sorted(sizes)}")

        for column, image in enumerate(images):
            axis = axes[row, column]
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(column_titles[column], fontsize=12)
            if column == 0:
                axis.set_ylabel(Path(name).stem, rotation=0, ha="right", va="center")
            image.close()

    fig.suptitle("ImageNet validation reconstruction comparison", fontsize=14)
    fig.subplots_adjust(
        left=0.08,
        right=0.995,
        bottom=0.01,
        top=0.96,
        wspace=0.02,
        hspace=0.06,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    args = parse_args()
    directories = [args.original_dir, args.vanilla_dir, args.fd_dir]
    names = select_names(
        directories,
        indices=args.indices,
        num_images=args.num_images,
        seed=args.seed,
    )
    draw_grid(names, directories, args.output, args.dpi)
    print(f"Compared indices: {', '.join(Path(name).stem for name in names)}")
    print(f"Saved grid: {args.output}")


if __name__ == "__main__":
    main()
