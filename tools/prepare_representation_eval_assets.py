import argparse
import pickle
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download


BUNDLE = "data/fid_stats/paper_ref_stats.pkl"


def parse_args():
    parser = argparse.ArgumentParser(description="Download multi-representation evaluation assets")
    parser.add_argument("--root", default=".", help="Grounded-Frechet-Loss repository root")
    parser.add_argument("--hf_repo", default="jjiaweiyang/FD-Loss")
    return parser.parse_args()


def extract_reference_stats(root):
    bundle_path = root / BUNDLE
    output_dir = bundle_path.parent
    with bundle_path.open("rb") as handle:
        bundle = pickle.load(handle)
    if not isinstance(bundle, dict):
        raise TypeError(f"Unexpected reference-statistics bundle: {type(bundle).__name__}")
    for name, arrays in bundle.items():
        destination = output_dir / name
        if not destination.exists():
            np.savez(destination, **arrays)
            print(f"Extracted {destination}")


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.hf_repo,
        local_dir=root,
        allow_patterns=[BUNDLE],
    )
    extract_reference_stats(root)

    required = [
        root / "data" / "fid_stats" / name
        for name in (
            "guided_diffusion_stats.npz",
            "convnext_in256_t224_stats.npz",
            "vit_large_patch14_dinov2_lvd142m_in256_t256_stats.npz",
            "vit_large_patch16_224_mae_in256_t224_stats.npz",
            "vit_so400m_patch16_siglip_256_v2_webli_in256_t224_stats.npz",
            "vit_large_patch14_clip_224_openai_in256_t256_stats.npz",
        )
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required evaluation assets:\n" + "\n".join(missing))
    print("Multi-representation evaluation assets are ready.")


if __name__ == "__main__":
    main()
