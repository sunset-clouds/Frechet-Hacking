import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


CHECKPOINTS = (
    "checkpoints/post-trained/iMF-XL_FD-Inception.pth",
    "checkpoints/post-trained/iMF-XL_FD-SIM.pth",
)


def parse_args():
    parser = argparse.ArgumentParser(description="Download released iMF-XL evaluation checkpoints")
    parser.add_argument("--root", default=".")
    parser.add_argument("--hf_repo", default="jjiaweiyang/FD-Loss")
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    snapshot_download(
        repo_id=args.hf_repo,
        local_dir=root,
        allow_patterns=list(CHECKPOINTS),
    )
    missing = [str(root / path) for path in CHECKPOINTS if not (root / path).is_file()]
    if missing:
        raise FileNotFoundError("Missing released iMF-XL checkpoints:\n" + "\n".join(missing))
    print("Released iMF-XL evaluation checkpoints are ready.")


if __name__ == "__main__":
    main()
