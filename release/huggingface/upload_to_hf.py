"""Gated Hugging Face Hub upload script for LabelDose.

Refuses to perform any external network upload unless BOTH:
  1. `--confirm-upload` is explicitly passed on the CLI, AND
  2. `HF_TOKEN` and `--repo-id` (or `HF_REPO_ID`) are set.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

HF_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE_DIR = HF_DIR / "staged"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Upload staged LabelDose bundle to Hugging Face Hub.")
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--repo-id", type=str, default=os.environ.get("HF_REPO_ID", "").strip())
    parser.add_argument(
        "--dataset-repo-id",
        type=str,
        default="",
        help="Optional separate HF dataset repo ID for CC0 openFDA splits.",
    )
    parser.add_argument(
        "--confirm-upload",
        action="store_true",
        help="Explicit confirmation required to publish to Hugging Face Hub.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create private repository (default: public so HackCulture judges can access signed-out).",
    )
    args = parser.parse_args()

    if not args.confirm_upload:
        print(
            "REFUSED: External upload blocked by R4 safety gate. Pass --confirm-upload to proceed.",
            file=sys.stderr,
        )
        return 2

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        print("REFUSED: HF_TOKEN environment variable is missing or empty.", file=sys.stderr)
        return 2

    if not args.repo_id:
        print("REFUSED: Provide --repo-id or set HF_REPO_ID.", file=sys.stderr)
        return 2

    if not args.stage_dir.is_dir() or not (args.stage_dir / "README.md").is_file():
        print(
            f"REFUSED: Staged bundle missing at {args.stage_dir}. Run stage_hf_bundle.py first.",
            file=sys.stderr,
        )
        return 2

    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )
    commit = api.upload_folder(
        folder_path=str(args.stage_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Release LabelDose Qwen/Qwen3.5-2B LoRA & CC0 openFDA splits",
    )
    print(f"Uploaded model bundle to https://huggingface.co/{args.repo_id} ({commit})")

    if args.dataset_repo_id and (args.stage_dir / "data").is_dir():
        api.create_repo(
            repo_id=args.dataset_repo_id,
            repo_type="dataset",
            private=args.private,
            exist_ok=True,
        )
        ds_commit = api.upload_folder(
            folder_path=str(args.stage_dir / "data"),
            repo_id=args.dataset_repo_id,
            repo_type="dataset",
            commit_message="Release LabelDose CC0-1.0 openFDA dosing splits & manifests",
        )
        print(f"Uploaded CC0 dataset to https://huggingface.co/datasets/{args.dataset_repo_id} ({ds_commit})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
