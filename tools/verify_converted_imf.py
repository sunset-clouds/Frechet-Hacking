"""Validate a converted iMF checkpoint before running large-scale evaluation."""

import argparse
import os
import sys

import torch


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="converted iMF .pt checkpoint")
    parser.add_argument(
        "--model_type",
        default="iMF-B-2",
        choices=["iMF-B-2", "iMF-M-2", "iMF-L-2", "iMF-XL-2"],
    )
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    from models.iMF.converted_generator import ConvertedImfWrapper

    model = ConvertedImfWrapper(args.model_type, args.checkpoint).to(args.device).eval()
    labels = torch.tensor([0, 1], device=args.device)
    seeds = torch.tensor([17, 29], device=args.device)
    first = model.generate(
        batch_size=2,
        labels=labels,
        num_steps=1,
        use_cfg=False,
        device=args.device,
        seeds=seeds,
    )
    second = model.generate(
        batch_size=2,
        labels=labels,
        num_steps=1,
        use_cfg=False,
        device=args.device,
        seeds=seeds,
    )

    expected = (2, 4, 32, 32)
    if tuple(first.shape) != expected:
        raise RuntimeError(f"Unexpected output shape: {tuple(first.shape)} != {expected}")
    if not torch.isfinite(first).all():
        raise RuntimeError("Converted model produced non-finite values")
    if not torch.equal(first, second):
        raise RuntimeError("Per-sample seeds did not produce deterministic output")

    print(
        "Converted iMF checkpoint passed strict loading, shape, finite-value, "
        "and deterministic-seed checks."
    )


if __name__ == "__main__":
    main()
