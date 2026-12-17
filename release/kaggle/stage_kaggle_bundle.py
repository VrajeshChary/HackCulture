"""Stage the complete Kaggle Models & Datasets bundle locally without credentials."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE_DIR = KAGGLE_DIR / "staged"
DEFAULT_ADAPTER_DIR = REPO_ROOT / "checkpoints" / "labeldose_lora"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_file(src: Path, dst: Path, staged_records: list[dict[str, Any]], stage_root: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    rel = dst.relative_to(stage_root).as_posix()
    staged_records.append(
        {
            "path": rel,
            "bytes": dst.stat().st_size,
            "sha256": _sha256_file(dst),
        }
    )


def _copy_tree(src_dir: Path, dst_dir: Path, staged_records: list[dict[str, Any]], stage_root: Path) -> None:
    if not src_dir.is_dir():
        return
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in {".pyc", ".pyo"}:
            rel = p.relative_to(src_dir)
            _copy_file(p, dst_dir / rel, staged_records, stage_root)


def stage_kaggle_bundle(
    *,
    stage_dir: Path = DEFAULT_STAGE_DIR,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
) -> dict[str, Any]:
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    staged_files: list[dict[str, Any]] = []

    # 1. Kaggle metadata, card, tested notebook & installable labeldose package
    for fname in (
        "model-metadata.json",
        "model-instance-metadata.json",
        "README.md",
        "inference_notebook.ipynb",
    ):
        src = KAGGLE_DIR / fname
        if src.is_file():
            _copy_file(src, stage_dir / fname, staged_files, stage_dir)

    pyproject_path = REPO_ROOT / "pyproject.toml"
    if pyproject_path.is_file():
        _copy_file(pyproject_path, stage_dir / "pyproject.toml", staged_files, stage_dir)
    _copy_tree(REPO_ROOT / "src" / "labeldose", stage_dir / "src" / "labeldose", staged_files, stage_dir)

    # 2. Adapter checkpoint (if exported by M3)
    adapter_present = adapter_dir.is_dir() and (
        (adapter_dir / "adapter_config.json").is_file()
        and (
            (adapter_dir / "adapter_model.safetensors").is_file()
            or (adapter_dir / "adapter_model.bin").is_file()
        )
    )
    if adapter_present:
        for item in sorted(adapter_dir.iterdir()):
            if item.is_file():
                _copy_file(item, stage_dir / item.name, staged_files, stage_dir)
        adapter_status = "staged_from_local_checkpoint"
    else:
        adapter_status = "pending_adaption_export"

    # 3. CC0 openFDA splits & manifests
    splits_dir = REPO_ROOT / "data" / "splits"
    for split_file in sorted(splits_dir.glob("*.jsonl")):
        _copy_file(split_file, stage_dir / "data" / "splits" / split_file.name, staged_files, stage_dir)

    for manifest_name in ("split_manifest.json", "audit_report.json"):
        m_path = REPO_ROOT / "data" / "manifests" / manifest_name
        if m_path.is_file():
            _copy_file(m_path, stage_dir / "data" / "manifests" / manifest_name, staged_files, stage_dir)

    # 4. Benchmark & edge-case reports (when available)
    bench_json = REPO_ROOT / "results" / "benchmark_results.json"
    if bench_json.is_file():
        _copy_file(bench_json, stage_dir / "results" / "benchmark_results.json", staged_files, stage_dir)
    edge_json = REPO_ROOT / "results" / "edge_case_report.json"
    if edge_json.is_file():
        _copy_file(edge_json, stage_dir / "results" / "edge_case_report.json", staged_files, stage_dir)

    manifest = {
        "staged_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target": "kaggle",
        "base_model_id": "Qwen/Qwen3.5-2B",
        "base_model_revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "license": "Apache 2.0",
        "dataset_license": "CC0-1.0",
        "adapter_checkpoint_status": adapter_status,
        "adapter_source_dir": str(adapter_dir) if adapter_present else None,
        "file_count": len(staged_files),
        "files": staged_files,
    }
    with open(stage_dir / "staging_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage LabelDose Kaggle bundle locally.")
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR)
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    args = parser.parse_args()

    manifest = stage_kaggle_bundle(stage_dir=args.stage_dir, adapter_dir=args.adapter_dir)
    print(
        f"Staged {manifest['file_count']} files to {args.stage_dir} "
        f"(adapter_status={manifest['adapter_checkpoint_status']})."
    )


if __name__ == "__main__":
    main()
