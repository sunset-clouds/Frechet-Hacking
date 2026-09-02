#!/usr/bin/env python3
"""Compute deterministic image perceptual metrics.

All computations use gamma-encoded sRGB values scaled to [0, 1]. For an RGB
pixel x = (R, G, B), let M = max(x), m = min(x), and

    saturation(x) = 0                  if M = 0,
                    (M - m) / M        otherwise.

For image luma Y = 0.2126 R + 0.7152 G + 0.0722 B, RMS contrast is

    sqrt(mean((Y - mean(Y)) ** 2)).

CIELAB mean chroma is mean(sqrt(a* ** 2 + b* ** 2)) after the standard sRGB to CIELAB conversion with the D65 reference white.

Hasler--Suesstrunk colorfulness is computed on gamma-encoded 8-bit sRGB:

    rg = R - G
    yb = 0.5 * (R + G) - B
    M = hypot(std(rg), std(yb)) + 0.3 * hypot(mean(rg), mean(yb)).

No resizing is performed. Dataset statistics are macro averages of the per-image
values.

To run this file:
cd /home/jiyichen/projects/aip-radu23/jiyichen/Grounded-Frechet-Loss
source .venv/bin/activate
python tools/compute_perceptual_metrics.py \
--image-dir original=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/ImageNet_val_center_crop_256 \
--image-dir vanilla=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/ImageNet_iMF-sdvae_256_sdvae_vanilla \
--image-dir fd=/home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/reconstruction/A3-Extractor-Ablation/ImageNet_iMF-sdvae_256_SigLIP2_final \
--output-dir /home/jiyichen/projects/aip-radu23/jiyichen/my_scratch/saver/A3-Extractor-Ablation/reconstruction/perceptual_metrics/SigLIP2 \
--workers 32
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, __version__ as pillow_version
from tqdm.auto import tqdm


METRIC_NAMES = (
    "saturation",
    "rms_contrast",
    "hasler_susstrunk_colorfulness",
    # "cielab_mean_chroma",
)

SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=np.float64,
)
D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
LAB_DELTA = 6.0 / 29.0


def cielab_mean_chroma(rgb: np.ndarray) -> float:
    """Return mean CIE 1976 a,b chroma for gamma-encoded sRGB in [0, 1]."""
    linear_rgb = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )
    xyz_relative = (linear_rgb @ SRGB_TO_XYZ_D65.T) / D65_WHITE
    f_xyz = np.where(
        xyz_relative > LAB_DELTA**3,
        np.cbrt(xyz_relative),
        xyz_relative / (3.0 * LAB_DELTA**2) + 4.0 / 29.0,
    )
    a_star = 500.0 * (f_xyz[:, :, 0] - f_xyz[:, :, 1])
    b_star = 200.0 * (f_xyz[:, :, 1] - f_xyz[:, :, 2])
    return float(np.hypot(a_star, b_star).mean(dtype=np.float64))


def hasler_susstrunk_colorfulness(rgb_u8: np.ndarray) -> float:
    """Return Hasler--Suesstrunk M^(3) in 8-bit sRGB channel units."""
    rgb = rgb_u8.astype(np.float64)
    red, green, blue = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    rg = red - green
    yb = 0.5 * (red + green) - blue
    sigma_rgyb = np.hypot(
        rg.std(ddof=0, dtype=np.float64),
        yb.std(ddof=0, dtype=np.float64),
    )
    mu_rgyb = np.hypot(
        rg.mean(dtype=np.float64),
        yb.mean(dtype=np.float64),
    )
    return float(sigma_rgyb + 0.3 * mu_rgyb)



def parse_labeled_dir(value: str) -> tuple[str, Path]:
    try:
        label, directory = value.split("=", maxsplit=1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected LABEL=PATH") from exc
    if not label or not directory:
        raise argparse.ArgumentTypeError("expected non-empty LABEL=PATH")
    return label, Path(directory).expanduser().resolve()


def image_metrics(path: Path, expected_size: int) -> tuple[float, ...]:
    with Image.open(path) as image:
        rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)

    height, width, channels = rgb_u8.shape
    if channels != 3:
        raise ValueError(f"{path}: expected 3 RGB channels, got {channels}")
    if expected_size and (height, width) != (expected_size, expected_size):
        raise ValueError(
            f"{path}: expected {expected_size}x{expected_size}, got {width}x{height}"
        )
    rgb = rgb_u8.astype(np.float64) / 255.0
    maximum = rgb.max(axis=2)
    minimum = rgb.min(axis=2)
    saturation = np.divide(
        maximum - minimum,
        maximum,
        out=np.zeros_like(maximum),
        where=maximum > 0.0,
    ).mean(dtype=np.float64)

    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    rms_contrast = luma.std(ddof=0, dtype=np.float64)
    # mean_chroma = cielab_mean_chroma(rgb)
    colorfulness = hasler_susstrunk_colorfulness(rgb_u8)

    values = {
        "saturation": float(saturation),
        "rms_contrast": float(rms_contrast),
        # "cielab_mean_chroma": mean_chroma,
        "hasler_susstrunk_colorfulness": colorfulness,
    }
    return tuple(values[metric] for metric in METRIC_NAMES)


def evaluate_one(
    task: tuple[str, tuple[tuple[str, str], ...], int]
) -> tuple[str, dict[str, tuple[float, ...]]]:
    filename, labeled_paths, expected_size = task
    values = {
        label: image_metrics(Path(directory) / filename, expected_size)
        for label, directory in labeled_paths
    }
    return filename, values


def matched_png_names(labeled_dirs: list[tuple[str, Path]]) -> list[str]:
    reference_label, reference_dir = labeled_dirs[0]
    if not reference_dir.is_dir():
        raise FileNotFoundError(f"{reference_label}: directory not found: {reference_dir}")
    reference = {path.name for path in reference_dir.glob("*.png")}
    if not reference:
        raise ValueError(f"{reference_label}: no PNG images found in {reference_dir}")

    for label, directory in labeled_dirs[1:]:
        if not directory.is_dir():
            raise FileNotFoundError(f"{label}: directory not found: {directory}")
        names = {path.name for path in directory.glob("*.png")}
        missing = sorted(reference - names)
        extra = sorted(names - reference)
        if missing or extra:
            raise ValueError(
                f"{label}: filenames do not match {reference_label}; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
    return sorted(reference)


def summarize(values: np.ndarray) -> dict[str, dict[str, float]]:
    count = values.shape[0]
    summary: dict[str, dict[str, float]] = {}
    for column, metric in enumerate(METRIC_NAMES):
        metric_values = values[:, column]
        sample_std = float(metric_values.std(ddof=1)) if count > 1 else math.nan
        summary[metric] = {
            "mean": float(metric_values.mean(dtype=np.float64)),
            "sample_std": sample_std,
            "standard_error": sample_std / math.sqrt(count),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-dir",
        action="append",
        required=True,
        type=parse_labeled_dir,
        metavar="LABEL=PATH",
        help="Labeled PNG directory; repeat once per image set.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Use only the first N matched images (intended for quick tests).",
    )
    args = parser.parse_args()

    labels = [label for label, _ in args.image_dir]
    if len(labels) != len(set(labels)):
        parser.error("--image-dir labels must be unique")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.expected_size < 0:
        parser.error("--expected-size must be non-negative")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    filenames = matched_png_names(args.image_dir)
    if args.limit is not None:
        filenames = filenames[: args.limit]

    labeled_paths = tuple((label, str(path)) for label, path in args.image_dir)
    tasks = ((name, labeled_paths, args.expected_size) for name in filenames)
    if args.workers == 0:
        result_iterator = map(evaluate_one, tasks)
        results = list(
            tqdm(result_iterator, total=len(filenames), desc="Computing metrics", unit="image")
        )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            result_iterator = executor.map(evaluate_one, tasks, chunksize=32)
            results = list(
                tqdm(result_iterator, total=len(filenames), desc="Computing metrics", unit="image")
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_image_path = args.output_dir / "perceptual_metrics_per_image.csv"
    summary_csv_path = args.output_dir / "perceptual_metrics_summary.csv"
    summary_json_path = args.output_dir / "perceptual_metrics_summary.json"

    arrays = {label: np.empty((len(results), len(METRIC_NAMES))) for label in labels}
    with per_image_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["filename"] + [
            f"{label}_{metric}" for label in labels for metric in METRIC_NAMES
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row_index, (filename, row_values) in enumerate(results):
            row: dict[str, str | float] = {"filename": filename}
            for label in labels:
                arrays[label][row_index] = row_values[label]
                for metric, value in zip(METRIC_NAMES, row_values[label]):
                    row[f"{label}_{metric}"] = format(value, ".17g")
            writer.writerow(row)

    summaries = {label: summarize(arrays[label]) for label in labels}
    with summary_csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["label", "metric", "count", "mean", "sample_std", "standard_error"],
        )
        writer.writeheader()
        for label in labels:
            for metric in METRIC_NAMES:
                writer.writerow(
                    {
                        "label": label,
                        "metric": metric,
                        "count": len(results),
                        **{
                            key: format(value, ".17g")
                            for key, value in summaries[label][metric].items()
                        },
                    }
                )

    metadata = {
        "definition": {
            "pixel_space": "gamma-encoded sRGB scaled to [0, 1]",
            "saturation": "mean((max(R,G,B)-min(R,G,B))/max(R,G,B)); black pixels contribute 0",
            "luma": "Y = 0.2126 R + 0.7152 G + 0.0722 B",
            "rms_contrast": "sqrt(mean((Y-mean(Y))^2))",
            # "cielab": (
            #     "IEC sRGB inverse transfer; sRGB-to-XYZ D65 matrix; "
            #     "CIE 1976 L*a*b* with D65 white (0.95047, 1.0, 1.08883)"
            # ),
            # "cielab_mean_chroma": "mean(sqrt(a*^2+b*^2)); units: CIELAB chroma",
            "hasler_susstrunk_colorfulness": (
                "hypot(std(R-G),std(0.5*(R+G)-B)) + "
                "0.3*hypot(mean(R-G),mean(0.5*(R+G)-B)); "
                "population moments; gamma-encoded 8-bit sRGB units"
            ),
            "dataset_aggregation": "unweighted mean of per-image metrics",
            "spatial_preprocessing": "none; metrics use the original pixels",
        },
        "image_dirs": {label: str(path) for label, path in args.image_dir},
        "expected_size": args.expected_size,
        "count": len(results),
        "first_filename": filenames[0],
        "last_filename": filenames[-1],
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": pillow_version,
        },
        "summary": summaries,
    }
    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, sort_keys=True)
        handle.write("\n")

    print(f"Computed {len(results)} matched images per set.")
    print(f"{'set':<16} " + " ".join(f"{metric:>32}" for metric in METRIC_NAMES))
    for label in labels:
        means = [summaries[label][metric]["mean"] for metric in METRIC_NAMES]
        print(f"{label:<16} " + " ".join(f"{mean:32.8f}" for mean in means))
    print(f"Wrote {per_image_path}")
    print(f"Wrote {summary_csv_path}")
    print(f"Wrote {summary_json_path}")


if __name__ == "__main__":
    main()
