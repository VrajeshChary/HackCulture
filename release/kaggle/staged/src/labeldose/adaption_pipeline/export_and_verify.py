"""Export AutoScientist .tgz checkpoint, verify adapter artifacts, and run clean-env CUDA reload."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TGZ_PATH = REPO_ROOT / "checkpoints" / "adaption_export.tgz"
DEFAULT_ADAPTER_DIR = REPO_ROOT / "checkpoints" / "labeldose_lora"
DEFAULT_VAL_PATH = REPO_ROOT / "data" / "splits" / "val.jsonl"
DEFAULT_RELOAD_JSON = REPO_ROOT / "artifacts" / "reload_verification.json"

REQUIRED_ADAPTER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "tokenizer.json",
)
OPTIONAL_ARTIFACT_FILES = ("trainer_state.json", "tokenizer_config.json", "README.md")


def download_autoscientist_archive(
    client: Any,
    run_id: str,
    *,
    tgz_path: str | Path = DEFAULT_TGZ_PATH,
) -> Path:
    """Stream .tgz archive from client.autoscientist.with_streaming_response.download(run.id)."""
    out = Path(tgz_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with client.autoscientist.with_streaming_response.download(run_id) as response:
        response.stream_to_file(out)
    if not out.is_file() or out.stat().st_size == 0:
        raise RuntimeError(f"Downloaded archive is missing or empty: {out}")
    return out


def extract_autoscientist_archive(
    tgz_path: str | Path = DEFAULT_TGZ_PATH,
    *,
    extract_dir: str | Path = DEFAULT_ADAPTER_DIR,
) -> dict[str, Any]:
    """Safely extract .tgz archive and verify adapter_config.json, adapter_model.safetensors, tokenizer.json."""
    archive_path = Path(tgz_path)
    target_dir = Path(extract_dir)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    staging_dir = target_dir.parent / f"._extract_{target_dir.name}"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    staging_resolved = staging_dir.resolve()
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            member_path = (staging_dir / member.name).resolve()
            if not str(member_path).startswith(str(staging_resolved)):
                raise RuntimeError(f"Unsafe tar member path rejected: {member.name}")
        tf.extractall(staging_dir)

    # Locate folder containing adapter_config.json (either staging root or nested subdir)
    found_configs = list(staging_dir.rglob("adapter_config.json"))
    if not found_configs:
        raise FileNotFoundError(
            f"Extracted archive {archive_path} does not contain adapter_config.json"
        )
    source_root = found_configs[0].parent

    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.move(str(source_root), str(target_dir))
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    return verify_adapter_files(target_dir)


def verify_adapter_files(adapter_dir: str | Path) -> dict[str, Any]:
    """Verify required and optional exported checkpoint files on disk."""
    path = Path(adapter_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {path}")

    missing_required = [f for f in REQUIRED_ADAPTER_FILES if not (path / f).is_file()]
    if missing_required:
        raise FileNotFoundError(
            f"Missing required adapter files in {path}: {missing_required}"
        )

    file_sizes = {
        name: (path / name).stat().st_size
        for name in (*REQUIRED_ADAPTER_FILES, *OPTIONAL_ARTIFACT_FILES)
        if (path / name).is_file()
    }
    return {
        "adapter_dir": str(path),
        "required_files_present": True,
        "optional_files_present": [
            name for name in OPTIONAL_ARTIFACT_FILES if (path / name).is_file()
        ],
        "file_sizes_bytes": file_sizes,
    }


def _subprocess_reload_worker(
    adapter_dir: str,
    val_path: str,
    num_smoke_rows: int = 3,
    expected_layout: str | None = None,
) -> dict[str, Any]:
    """Executed inside a fresh .venv Python subprocess for isolated clean-env verification."""
    import torch
    from labeldose.inference import LabelDoseModelRunner
    from labeldose.prompts import BASE_MODEL_ID, BASE_MODEL_REVISION
    from labeldose.scorer import extract_json_object

    rows: list[dict[str, Any]] = []
    with open(val_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
            if len(rows) >= num_smoke_rows:
                break

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    runner = LabelDoseModelRunner(
        base_model_id=BASE_MODEL_ID,
        base_model_revision=BASE_MODEL_REVISION,
        adapter_dir=adapter_dir,
    )
    assert runner.adapter_verification is not None
    v = runner.adapter_verification
    if v["missing_keys"] != 0 or v["unexpected_keys"] != 0:
        raise RuntimeError(f"Non-zero missing/unexpected LoRA keys: {v}")
    if v["total_lora_abs_sum"] <= 0.0 or v["nonzero_lora_tensors"] == 0:
        raise RuntimeError(f"Zero LoRA weight sum: {v}")
    if expected_layout and runner.layout != expected_layout:
        raise RuntimeError(
            f"Expected layout {expected_layout!r}, but loader detected {runner.layout!r}"
        )

    gens = runner.generate_batch(
        rows,
        few_shot=False,
        batch_size=min(3, len(rows)),
        max_new_tokens=512,
    )

    smoke_outputs: list[dict[str, Any]] = []
    for row, gen in zip(rows, gens):
        strict_ok, parsed, parse_note = extract_json_object(gen.raw_text)
        smoke_outputs.append(
            {
                "id": row["id"],
                "drug_name": row["drug_name"],
                "gold_decision": row["expected"]["decision"],
                "strict_json_valid": strict_ok,
                "parse_note": parse_note,
                "pred_decision": parsed.get("decision") if isinstance(parsed, dict) else None,
                "latency_ms": gen.latency_ms,
                "prompt_tokens": gen.prompt_tokens,
                "completion_tokens": gen.completion_tokens,
                "raw_text_preview": gen.raw_text[:280],
            }
        )

    device_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "cpu"
    )
    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    return {
        "verified": True,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_executable": sys.executable,
        "cuda_available": torch.cuda.is_available(),
        "device": runner.device,
        "gpu_name": device_name,
        "dtype": str(runner.dtype),
        "hf_hub_disable_xet": os.environ.get("HF_HUB_DISABLE_XET", ""),
        "use_kernels": False,
        "enable_thinking": False,
        "base_model_id": BASE_MODEL_ID,
        "base_model_revision": BASE_MODEL_REVISION,
        "detected_layout": runner.layout,
        "checkpoint_version": runner.checkpoint_version,
        "adapter_verification": v,
        "peak_vram_mib": peak_vram_mib,
        "smoke_inference_count": len(smoke_outputs),
        "smoke_outputs": smoke_outputs,
    }


def verify_adapter_reload_subprocess(
    adapter_dir: str | Path,
    *,
    val_path: str | Path = DEFAULT_VAL_PATH,
    num_smoke_rows: int = 3,
    expected_layout: str | None = None,
    python_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Run clean-env .venv subprocess reload + LoRA key/sum assertion + 3-row smoke inference."""
    file_check = verify_adapter_files(adapter_dir)

    if python_executable is None:
        venv_py = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
        py_exec = str(venv_py if venv_py.is_file() else Path(sys.executable))
    else:
        py_exec = str(python_executable)

    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env.setdefault("PYTHONIOENCODING", "utf-8")

    code = (
        "import json, sys\n"
        "from labeldose.adaption_pipeline.export_and_verify import _subprocess_reload_worker\n"
        "res = _subprocess_reload_worker(\n"
        "    adapter_dir=sys.argv[1],\n"
        "    val_path=sys.argv[2],\n"
        "    num_smoke_rows=int(sys.argv[3]),\n"
        "    expected_layout=(None if sys.argv[4] == 'NONE' else sys.argv[4]),\n"
        ")\n"
        "print('__RELOAD_JSON_START__')\n"
        "print(json.dumps(res, ensure_ascii=False))\n"
        "print('__RELOAD_JSON_END__')\n"
    )

    proc = subprocess.run(
        [
            py_exec,
            "-c",
            code,
            str(adapter_dir),
            str(val_path),
            str(num_smoke_rows),
            expected_layout or "NONE",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Clean-env reload subprocess failed (exit {proc.returncode}) for {adapter_dir}:\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    marker_start = "__RELOAD_JSON_START__"
    marker_end = "__RELOAD_JSON_END__"
    if marker_start not in proc.stdout or marker_end not in proc.stdout:
        raise RuntimeError(f"Missing JSON markers in subprocess output:\n{proc.stdout}")
    payload_str = proc.stdout.split(marker_start, 1)[1].split(marker_end, 1)[0].strip()
    result = json.loads(payload_str)
    result["file_check"] = file_check
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and verify LabelDose LoRA checkpoint reload.")
    parser.add_argument("--run-id", type=str, default=None, help="AutoScientist run.id to download.")
    parser.add_argument("--tgz-path", type=str, default=str(DEFAULT_TGZ_PATH))
    parser.add_argument("--adapter-dir", type=str, default=str(DEFAULT_ADAPTER_DIR))
    parser.add_argument("--val-path", type=str, default=str(DEFAULT_VAL_PATH))
    parser.add_argument("--output", type=str, default=str(DEFAULT_RELOAD_JSON))
    parser.add_argument("--expected-layout", type=str, default=None)
    args = parser.parse_args()

    if args.run_id:
        from dotenv import load_dotenv
        from adaption import Adaption

        load_dotenv()
        api_key = os.environ.get("ADAPTION_API_KEY", "").strip()
        if not api_key:
            raise SystemExit("ADAPTION_API_KEY is required when --run-id is specified.")
        client = Adaption(api_key=api_key)
        tgz = download_autoscientist_archive(client, args.run_id, tgz_path=args.tgz_path)
        extract_autoscientist_archive(tgz, extract_dir=args.adapter_dir)
    elif Path(args.tgz_path).is_file() and not Path(args.adapter_dir).is_dir():
        extract_autoscientist_archive(args.tgz_path, extract_dir=args.adapter_dir)

    report = verify_adapter_reload_subprocess(
        args.adapter_dir,
        val_path=args.val_path,
        expected_layout=args.expected_layout,
    )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"Reload verification written to {out_path} (layout={report['detected_layout']})")


if __name__ == "__main__":
    main()
