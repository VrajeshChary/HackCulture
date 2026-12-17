"""Verify LabelDose release bundles locally (--dry-run) or live post-upload.

Dry-run mode (no credentials required):
  - Verifies staged Hugging Face, Kaggle, and Demo bundles under release/*/staged/
  - Verifies Kaggle model-metadata.json & model-instance-metadata.json schema
  - Verifies `import six, kaggle, huggingface_hub` & `LabelDoseModelRunner` imports
  - Verifies inference_notebook.ipynb nbformat & Python syntax + inference_example.py
  - Verifies R4 upload refusal gates when `--confirm-upload` is absent
  - Verifies single-source-of-truth report reconciliation

Live post-upload mode:
  - Downloads published HF & Kaggle artifacts into a clean temporary directory
  - Verifies signed-out HTTP 200 OK accessibility and expected card/content
  - Executes the documented inference example against downloaded artifacts
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _check_staged_manifest(stage_dir: Path, required_files: list[str]) -> dict[str, Any]:
    manifest_path = stage_dir / "staging_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing staging_manifest.json in {stage_dir}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    for rel in required_files:
        p = stage_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing staged file {rel} in {stage_dir}")
    return manifest


def _check_kaggle_metadata(stage_dir: Path) -> None:
    with open(stage_dir / "model-metadata.json", "r", encoding="utf-8") as f:
        mm = json.load(f)
    for key in ("ownerSlug", "title", "slug", "isPrivate", "description"):
        if key not in mm:
            raise ValueError(f"model-metadata.json missing key: {key}")
        if isinstance(mm[key], str) and mm[key].startswith("INSERT_"):
            raise ValueError(f"model-metadata.json contains placeholder for {key}")

    with open(stage_dir / "model-instance-metadata.json", "r", encoding="utf-8") as f:
        im = json.load(f)
    for key in ("ownerSlug", "modelSlug", "instanceSlug", "framework", "licenseName", "overview", "usage"):
        if key not in im:
            raise ValueError(f"model-instance-metadata.json missing key: {key}")
        if isinstance(im[key], str) and im[key].startswith("INSERT_"):
            raise ValueError(f"model-instance-metadata.json contains placeholder for {key}")
    if im["licenseName"] != "Apache 2.0":
        raise ValueError(f"Unexpected Kaggle licenseName: {im['licenseName']}")


def _check_notebook(nb_path: Path) -> int:
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    if nb.get("nbformat") != 4:
        raise ValueError(f"Expected nbformat 4 in {nb_path}, got {nb.get('nbformat')}")
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    if not code_cells:
        raise ValueError(f"No code cells found in {nb_path}")
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        ast.parse(src, filename=f"{nb_path.name}:cell_{idx}")
    return len(code_cells)


def _check_upload_gates() -> None:
    for script in (
        REPO_ROOT / "release" / "huggingface" / "upload_to_hf.py",
        REPO_ROOT / "release" / "kaggle" / "upload_to_kaggle.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        if proc.returncode == 0:
            raise RuntimeError(f"Upload gate failed: {script} exited 0 without --confirm-upload!")


def run_dry_run() -> None:
    # 1. Dependency checks (including `six` for Kaggle client)
    import six
    import kaggle
    import huggingface_hub
    from huggingface_hub import HfApi
    from labeldose.prompts import BASE_MODEL_ID, BASE_MODEL_REVISION

    assert BASE_MODEL_ID == "Qwen/Qwen3.5-2B"
    assert BASE_MODEL_REVISION == "15852e8c16360a2fea060d615a32b45270f8a8fc"
    assert hasattr(HfApi, "upload_folder")
    assert hasattr(kaggle.api, "model_instance_create")
    print(f"[OK] Clients verified: six={six.__version__}, kaggle={kaggle.__version__}, hf_hub={huggingface_hub.__version__}")

    # 2. Staged bundles
    hf_stage = REPO_ROOT / "release" / "huggingface" / "staged"
    hf_manifest = _check_staged_manifest(
        hf_stage,
        [
            "README.md",
            "inference_example.py",
            "data/splits/train.jsonl",
            "data/splits/val.jsonl",
            "data/splits/showcase.jsonl",
            "data/splits/sealed_test.jsonl",
            "data/manifests/split_manifest.json",
            "data/manifests/audit_report.json",
            "results/benchmark_results.json",
        ],
    )
    print(f"[OK] HF staged bundle: {hf_manifest['file_count']} files (adapter_status={hf_manifest['adapter_checkpoint_status']})")

    kg_stage = REPO_ROOT / "release" / "kaggle" / "staged"
    kg_manifest = _check_staged_manifest(
        kg_stage,
        [
            "model-metadata.json",
            "model-instance-metadata.json",
            "README.md",
            "inference_notebook.ipynb",
            "data/splits/train.jsonl",
            "data/splits/val.jsonl",
            "data/splits/showcase.jsonl",
            "data/splits/sealed_test.jsonl",
            "data/manifests/split_manifest.json",
            "results/benchmark_results.json",
        ],
    )
    _check_kaggle_metadata(kg_stage)
    cell_count = _check_notebook(kg_stage / "inference_notebook.ipynb")
    print(f"[OK] Kaggle staged bundle: {kg_manifest['file_count']} files, metadata valid, {cell_count} notebook code cells parsed")

    demo_stage = REPO_ROOT / "release" / "demo" / "staged"
    demo_manifest = _check_staged_manifest(
        demo_stage,
        [
            "Dockerfile",
            "README.md",
            "WALKTHROUGH_90S.md",
            "scripts/run_app.py",
            "app/index.html",
            "results/predictions/showcase_replay.json",
        ],
    )
    print(f"[OK] Demo staged bundle: {demo_manifest['file_count']} files")

    # 3. Inference example smoke check
    inf_proc = subprocess.run(
        [sys.executable, str(hf_stage / "inference_example.py"), "--dry-run-prompt"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        check=True,
    )
    inf_payload = json.loads(inf_proc.stdout)
    assert inf_payload["base_model_revision"] == BASE_MODEL_REVISION
    print("[OK] release/huggingface/staged/inference_example.py --dry-run-prompt succeeded")

    # 4. Upload safety gates
    _check_upload_gates()
    print("[OK] R4 upload refusal gates verified for upload_to_hf.py and upload_to_kaggle.py")

    # 5. Reconciliation verification
    rec_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "generate_release_report.py"), "--verify-reconciliation"],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    if rec_proc.returncode != 0:
        raise RuntimeError(f"Reconciliation check failed:\n{rec_proc.stdout}\n{rec_proc.stderr}")
    print("[OK] Reconciliation check passed")


def run_live_verification(
    *,
    hf_repo_id: str,
    kaggle_model_slug: str,
    demo_url: str | None = None,
    run_live_example: bool = False,
) -> None:
    import httpx
    import six  # noqa: F401
    import kaggle
    from huggingface_hub import snapshot_download

    if not hf_repo_id or not kaggle_model_slug:
        raise ValueError("Live verification requires both --hf-repo-id and --kaggle-model-slug.")

    # 1. Signed-out HTTP 200 checks
    checks = [
        ("HF Model Page", f"https://huggingface.co/{hf_repo_id}", "LabelDose"),
        ("HF Raw Model Card", f"https://huggingface.co/{hf_repo_id}/raw/main/README.md", "Qwen/Qwen3.5-2B"),
        ("Kaggle Model Page", f"https://www.kaggle.com/models/{kaggle_model_slug}", "LabelDose"),
    ]
    if demo_url:
        checks.append(("Demo Health", f"{demo_url.rstrip('/')}/health", "checkpoint_version"))

    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        for label, url, needle in checks:
            resp = client.get(url)
            if resp.status_code != 200:
                raise RuntimeError(f"Signed-out check failed for {label} ({url}): HTTP {resp.status_code}")
            if needle not in resp.text:
                raise RuntimeError(f"Expected content '{needle}' missing in {label} ({url})")
            print(f"[OK] Signed-out HTTP 200 verified: {label} -> {url}")

    # 2. Clean-env download from HF & Kaggle
    with tempfile.TemporaryDirectory(prefix="labeldose_verify_") as tmpdir:
        tmp_path = Path(tmpdir)
        hf_dl = tmp_path / "hf_download"
        snapshot_download(repo_id=hf_repo_id, local_dir=str(hf_dl))
        assert (hf_dl / "README.md").is_file()
        assert (hf_dl / "inference_example.py").is_file()
        print(f"[OK] Clean-env HF download verified in {hf_dl}")

        kg_dl = tmp_path / "kaggle_download"
        kg_dl.mkdir(parents=True, exist_ok=True)
        api = kaggle.api
        api.authenticate()
        instance_handle = (
            kaggle_model_slug
            if kaggle_model_slug.count("/") >= 3
            else f"{kaggle_model_slug}/Transformers/qwen3-5-2b-lora-v1/1"
        )
        api.model_instance_version_download(instance_handle, path=str(kg_dl), untar=True)
        assert any(kg_dl.rglob("README.md")), "Downloaded Kaggle archive missing README.md"
        print(f"[OK] Clean-env Kaggle download verified in {kg_dl}")

        # 3. Documented inference example execution from downloaded HF dir
        cmd = [sys.executable, str(hf_dl / "inference_example.py")]
        if not run_live_example:
            cmd.append("--dry-run-prompt")
        elif (hf_dl / "adapter_config.json").is_file():
            cmd.extend(["--adapter-dir", str(hf_dl)])
        subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))
        print("[OK] Documented HF inference_example.py executed cleanly")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LabelDose staged or published releases.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run local staged bundle, metadata, dependency, and reconciliation verification without credentials.",
    )
    parser.add_argument("--hf-repo-id", type=str, default=os.environ.get("HF_REPO_ID", "").strip())
    parser.add_argument("--kaggle-model-slug", type=str, default=os.environ.get("KAGGLE_MODEL_SLUG", "").strip())
    parser.add_argument("--demo-url", type=str, default=None)
    parser.add_argument("--run-live-example", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
        return 0

    run_live_verification(
        hf_repo_id=args.hf_repo_id,
        kaggle_model_slug=args.kaggle_model_slug,
        demo_url=args.demo_url,
        run_live_example=args.run_live_example,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
