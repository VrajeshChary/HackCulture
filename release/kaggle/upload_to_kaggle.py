"""Gated Kaggle Models upload script for LabelDose.

Refuses to perform any external network upload unless BOTH:
  1. `--confirm-upload` is explicitly passed on the CLI, AND
  2. `KAGGLE_USERNAME` and `KAGGLE_KEY` environment variables are set.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

KAGGLE_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE_DIR = KAGGLE_DIR / "staged"


def _sync_owner_slug(stage_dir: Path, owner_slug: str, model_slug: str | None) -> tuple[str, str, str]:
    model_meta_path = stage_dir / "model-metadata.json"
    inst_meta_path = stage_dir / "model-instance-metadata.json"
    with open(model_meta_path, "r", encoding="utf-8") as f:
        model_meta = json.load(f)
    with open(inst_meta_path, "r", encoding="utf-8") as f:
        inst_meta = json.load(f)

    model_meta["ownerSlug"] = owner_slug
    inst_meta["ownerSlug"] = owner_slug
    if model_slug:
        slug_part = model_slug.split("/")[-1]
        model_meta["slug"] = slug_part
        inst_meta["modelSlug"] = slug_part

    with open(model_meta_path, "w", encoding="utf-8") as f:
        json.dump(model_meta, f, indent=2, ensure_ascii=False)
    with open(inst_meta_path, "w", encoding="utf-8") as f:
        json.dump(inst_meta, f, indent=2, ensure_ascii=False)

    return owner_slug, model_meta["slug"], inst_meta["instanceSlug"]


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Upload staged LabelDose bundle to Kaggle Models.")
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument(
        "--model-slug",
        type=str,
        default=os.environ.get("KAGGLE_MODEL_SLUG", "").strip(),
        help="Optional target model slug (e.g. username/labeldose-qwen3-5-2b-lora).",
    )
    parser.add_argument(
        "--confirm-upload",
        action="store_true",
        help="Explicit confirmation required to publish to Kaggle Models.",
    )
    args = parser.parse_args()

    if not args.confirm_upload:
        print(
            "REFUSED: External upload blocked by R4 safety gate. Pass --confirm-upload to proceed.",
            file=sys.stderr,
        )
        return 2

    username = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if not username or not key:
        print(
            "REFUSED: Both KAGGLE_USERNAME and KAGGLE_KEY environment variables are required.",
            file=sys.stderr,
        )
        return 2

    if (
        not args.stage_dir.is_dir()
        or not (args.stage_dir / "model-metadata.json").is_file()
        or not (args.stage_dir / "model-instance-metadata.json").is_file()
    ):
        print(
            f"REFUSED: Staged bundle missing at {args.stage_dir}. Run stage_kaggle_bundle.py first.",
            file=sys.stderr,
        )
        return 2

    owner_slug, m_slug, inst_slug = _sync_owner_slug(
        args.stage_dir,
        username,
        args.model_slug or None,
    )

    import six  # noqa: F401 - explicit dependency guard required for Kaggle client
    import kaggle

    api = kaggle.api
    api.authenticate()

    handle = f"{owner_slug}/{m_slug}"
    try:
        api.model_get(handle)
        print(f"Kaggle model {handle} already exists; creating/updating instance {inst_slug}...")
    except Exception:
        print(f"Creating Kaggle model {handle}...")
        api.model_create_new(str(args.stage_dir))

    instance_handle = f"{owner_slug}/{m_slug}/Transformers/{inst_slug}"
    try:
        api.model_instance_get(instance_handle)
        print(f"Creating new version on existing Kaggle model instance {instance_handle}...")
        api.model_instance_version_create(
            instance_handle,
            str(args.stage_dir),
            version_notes="Release LabelDose Qwen/Qwen3.5-2B LoRA & CC0 openFDA splits",
            dir_mode="zip",
        )
    except Exception:
        print(f"Creating Kaggle model instance {instance_handle}...")
        api.model_instance_create(str(args.stage_dir), dir_mode="zip")

    print(f"Uploaded Kaggle model to https://www.kaggle.com/models/{handle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
