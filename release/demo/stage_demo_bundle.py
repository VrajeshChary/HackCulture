"""Stage the judge-accessible Docker / Hugging Face Space demo bundle locally."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE_DIR = DEMO_DIR / "staged"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_file(src: Path, dst: Path, records: list[dict[str, Any]], stage_root: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    records.append(
        {
            "path": dst.relative_to(stage_root).as_posix(),
            "bytes": dst.stat().st_size,
            "sha256": _sha256_file(dst),
        }
    )


def _copy_tree(src_dir: Path, dst_dir: Path, records: list[dict[str, Any]], stage_root: Path) -> None:
    if not src_dir.is_dir():
        return
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            rel = p.relative_to(src_dir)
            _copy_file(p, dst_dir / rel, records, stage_root)


def stage_demo_bundle(*, stage_dir: Path = DEFAULT_STAGE_DIR) -> dict[str, Any]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    staged_files: list[dict[str, Any]] = []

    for fname in ("Dockerfile", "README.md", "WALKTHROUGH_90S.md"):
        src = DEMO_DIR / fname
        if src.is_file():
            _copy_file(src, stage_dir / fname, staged_files, stage_dir)

    for rel_path in (
        "pyproject.toml",
        "scripts/run_app.py",
        "data/splits/showcase.jsonl",
        "data/manifests/split_manifest.json",
        "results/benchmark_results.json",
        "results/edge_case_report.json",
        "results/predictions/showcase_replay.json",
    ):
        src = REPO_ROOT / rel_path
        if src.is_file():
            _copy_file(src, stage_dir / rel_path, staged_files, stage_dir)

    _copy_tree(REPO_ROOT / "src" / "labeldose", stage_dir / "src" / "labeldose", staged_files, stage_dir)
    _copy_tree(REPO_ROOT / "app", stage_dir / "app", staged_files, stage_dir)

    # Ensure checkpoints directory exists for Dockerfile COPY even before M3 export
    ckpt_src = REPO_ROOT / "checkpoints" / "labeldose_lora"
    ckpt_dst = stage_dir / "checkpoints" / "labeldose_lora"
    ckpt_dst.mkdir(parents=True, exist_ok=True)
    if ckpt_src.is_dir():
        _copy_tree(ckpt_src, ckpt_dst, staged_files, stage_dir)
        adapter_status = "staged_from_local_checkpoint"
    else:
        placeholder = stage_dir / "checkpoints" / ".gitkeep"
        placeholder.write_text("", encoding="utf-8")
        adapter_status = "replay_and_base_only_pending_adaption_export"

    manifest = {
        "staged_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target": "demo_space_docker",
        "adapter_checkpoint_status": adapter_status,
        "file_count": len(staged_files),
        "files": staged_files,
    }
    with open(stage_dir / "staging_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage LabelDose demo/Space bundle locally.")
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    args = parser.parse_args()

    manifest = stage_demo_bundle(stage_dir=args.stage_dir)
    print(
        f"Staged {manifest['file_count']} files to {args.stage_dir} "
        f"(adapter_status={manifest['adapter_checkpoint_status']})."
    )


if __name__ == "__main__":
    main()
