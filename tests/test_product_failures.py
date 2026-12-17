"""Product, API, Concurrency, UI, Link & Release Failure Suite (M5)."""

from __future__ import annotations

import ast
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from labeldose.guardrails import apply_guardrails
from labeldose.inference import inspect_adapter
from labeldose.prompts import BASE_MODEL_ID, BASE_MODEL_REVISION
from labeldose.schemas import (
    DISCLAIMER_TEXT,
    MAX_DRUG_NAME_CHARS,
    MAX_HTTP_BODY_BYTES,
    MAX_PATIENT_SNAPSHOT_CHARS,
    MAX_SPL_EXCERPT_CHARS,
    LabelDoseInput,
)
from conftest import REPO_ROOT

VALID_SPL = (
    "2.1 Dosage: Adults 500 mg twice daily. "
    "2.2 Renal Impairment: CrCl 30 to 50 mL/min: 250 mg twice daily. "
    "CrCl < 30 mL/min: contraindicated in severe renal impairment."
)
VALID_PT = "65-year-old adult; CrCl 40 mL/min; normal hepatic function; no CYP inhibitors."


def _get_fastapi_app_or_skip() -> Any:
    try:
        from labeldose.api import server as api_server
    except ImportError as exc:
        pytest.skip(f"Awaiting M4 landing (src/labeldose/api/server.py): {exc}")
    app = getattr(api_server, "app", None)
    if app is None:
        pytest.skip("Awaiting M4 landing: labeldose.api.server.app not defined")
    return app, api_server


# ---------------------------------------------------------------------------
# 1. Input Contract & Boundary Length Failures (Always Executable)
# ---------------------------------------------------------------------------

def test_schema_blank_whitespace_and_max_length_boundaries() -> None:
    # Blank / whitespace-only rejected
    for blank in ("", "   ", "\n\t  "):
        with pytest.raises(ValidationError):
            LabelDoseInput(drug_name=blank, spl_excerpt=VALID_SPL, patient_snapshot=VALID_PT)
        with pytest.raises(ValidationError):
            LabelDoseInput(drug_name="testdrug", spl_excerpt=blank * 10, patient_snapshot=VALID_PT)
        with pytest.raises(ValidationError):
            LabelDoseInput(drug_name="testdrug", spl_excerpt=VALID_SPL, patient_snapshot=blank * 3)

    # Exact max accepted length (8000 chars for spl_excerpt, 2000 for patient_snapshot, 200 for drug_name)
    exact_spl = "A" * MAX_SPL_EXCERPT_CHARS
    exact_pt = "B" * MAX_PATIENT_SNAPSHOT_CHARS
    exact_drug = "D" * MAX_DRUG_NAME_CHARS
    ok_inp = LabelDoseInput(drug_name=exact_drug, spl_excerpt=exact_spl, patient_snapshot=exact_pt)
    assert len(ok_inp.spl_excerpt) == MAX_SPL_EXCERPT_CHARS
    assert len(ok_inp.patient_snapshot) == MAX_PATIENT_SNAPSHOT_CHARS
    assert len(ok_inp.drug_name) == MAX_DRUG_NAME_CHARS

    # One unit over rejected (8001, 2001, 201)
    with pytest.raises(ValidationError):
        LabelDoseInput(drug_name="testdrug", spl_excerpt="A" * (MAX_SPL_EXCERPT_CHARS + 1), patient_snapshot=VALID_PT)
    with pytest.raises(ValidationError):
        LabelDoseInput(drug_name="testdrug", spl_excerpt=VALID_SPL, patient_snapshot="B" * (MAX_PATIENT_SNAPSHOT_CHARS + 1))
    with pytest.raises(ValidationError):
        LabelDoseInput(drug_name="D" * (MAX_DRUG_NAME_CHARS + 1), spl_excerpt=VALID_SPL, patient_snapshot=VALID_PT)


def test_partial_truncated_output_and_concurrent_request_id_isolation() -> None:
    # Partial / truncated JSON model output must safely route to invalid_json_fallback
    truncated_outputs = [
        "",
        '{"decision": "DOSE_REDUCE", "adjusted_dose": "250 mg',
        '{"decision": "CONTRAINDICATED", "adjusted_dose": null, "follow_up_question": null, "verbatim_evidence_span": "CrCl < 30',
    ]
    inp = LabelDoseInput(drug_name="testdrug", spl_excerpt=VALID_SPL, patient_snapshot=VALID_PT, request_id="req-trunc")
    for raw in truncated_outputs:
        resp = apply_guardrails(raw, inp, inference_mode="live_adapted", checkpoint_version="v1")
        assert resp.decision == "NEED_INFO"
        assert resp.adjusted_dose is None
        assert resp.evidence_grounded is False
        assert "invalid_json_fallback" in resp.guardrail_flags
        assert resp.request_id == "req-trunc"

    # Concurrent calls with distinct request_ids & payloads remain isolated
    def worker(idx: int) -> tuple[str, str, str]:
        rid = f"user-sess-{idx}"
        item_inp = LabelDoseInput(
            drug_name=f"drug-{idx}",
            spl_excerpt=VALID_SPL,
            patient_snapshot=f"Patient {idx}; CrCl 40 mL/min.",
            request_id=rid,
        )
        raw = json.dumps({
            "decision": "DOSE_REDUCE" if idx % 2 == 0 else "CONTRAINDICATED",
            "adjusted_dose": "250 mg twice daily" if idx % 2 == 0 else None,
            "follow_up_question": None,
            "verbatim_evidence_span": "CrCl 30 to 50 mL/min: 250 mg twice daily.",
        })
        resp = apply_guardrails(raw, item_inp, inference_mode="live_adapted", checkpoint_version="v1")
        return rid, resp.request_id or "", resp.decision

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(24)))

    for idx, (expected_rid, actual_rid, decision) in enumerate(results):
        assert actual_rid == expected_rid
        assert decision == ("DOSE_REDUCE" if idx % 2 == 0 else "CONTRAINDICATED")


def test_cache_key_isolation_and_adapter_revision_errors(tmp_path: Path) -> None:
    # 1. Cache key must depend on (input_hash, checkpoint_version)
    def compute_cache_key(inp: LabelDoseInput, checkpoint_version: str) -> str:
        payload = f"{inp.drug_name}||{inp.spl_excerpt}||{inp.patient_snapshot}"
        input_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"{input_hash}:{checkpoint_version}"

    inp1 = LabelDoseInput(drug_name="testdrug", spl_excerpt=VALID_SPL, patient_snapshot=VALID_PT)
    inp2 = LabelDoseInput(drug_name="testdrug", spl_excerpt=VALID_SPL, patient_snapshot=VALID_PT.replace("40", "41"))

    k_base_1 = compute_cache_key(inp1, f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION[:8]}")
    k_lora_1 = compute_cache_key(inp1, "labeldose_lora@2fc06364")
    k_base_2 = compute_cache_key(inp2, f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION[:8]}")
    assert len({k_base_1, k_lora_1, k_base_2}) == 3

    # 2. Incompatible / missing adapter weights error cleanly
    missing_dir = tmp_path / "nonexistent_adapter"
    with pytest.raises(FileNotFoundError):
        inspect_adapter(missing_dir)

    bad_adapter_dir = tmp_path / "empty_adapter"
    bad_adapter_dir.mkdir(parents=True, exist_ok=True)
    (bad_adapter_dir / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        inspect_adapter(bad_adapter_dir)


def test_missing_env_variable_recovery_and_replay_provenance() -> None:
    # Verify Adaption payload builder & missing ADAPTION_API_KEY / HF_TOKEN do not crash import/local check
    env = dict(os.environ)
    env.pop("ADAPTION_API_KEY", None)
    env.pop("HF_TOKEN", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os; assert not os.environ.get('ADAPTION_API_KEY'); "
                "from labeldose.adaption_pipeline.prepare_upload import build_adaption_payloads; "
                "p = build_adaption_payloads(train_sft_path='dummy.jsonl'); "
                "assert p['upload_raw']['processing_mode'] == 'raw'; "
                "print('ok', len(p))"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, proc.stderr
    assert "ok" in proc.stdout

    # Verify showcase_replay.json exists and cleanly labels saved_replay provenance
    replay_path = REPO_ROOT / "results" / "predictions" / "showcase_replay.json"
    assert replay_path.is_file(), "results/predictions/showcase_replay.json missing"
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    assert replay["row_count"] >= 12
    assert len(replay["items"]) == replay["row_count"]
    for item in replay["items"]:
        assert item["well_prompted_base"]["disclaimer"] == DISCLAIMER_TEXT
        assert "checkpoint_version" in item["well_prompted_base"]


def test_kaggle_package_import_and_six_dependency() -> None:
    """Verify `import kaggle` (and `six`) works cleanly without ModuleNotFoundError."""
    proc = subprocess.run(
        [sys.executable, "-c", "import six, kaggle; print('six:', six.__version__, 'kaggle:', kaggle.__version__)"],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode == 0, f"kaggle import failed: {proc.stdout}\n{proc.stderr}"
    assert "six:" in proc.stdout and "kaggle:" in proc.stdout


def test_internal_markdown_links_and_artifacts() -> None:
    """Verify existing docs & release markdown files have no broken local relative links."""
    md_files = list((REPO_ROOT / "docs").glob("*.md"))
    if (REPO_ROOT / "README.md").is_file():
        md_files.append(REPO_ROOT / "README.md")
    if (REPO_ROOT / "release").is_dir():
        md_files.extend((REPO_ROOT / "release").rglob("*.md"))

    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    broken: list[str] = []
    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="ignore")
        for match in link_re.finditer(text):
            target = match.group(1).strip().split("#")[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            # Ignore placeholder patterns like <path>
            if "<" in target or ">" in target:
                continue
            resolved_rel = (md.parent / target).resolve()
            resolved_root = (REPO_ROOT / target).resolve()
            if not resolved_rel.exists() and not resolved_root.exists():
                broken.append(f"{md.relative_to(REPO_ROOT)} -> {target}")

    assert not broken, f"Broken internal links found: {broken}"


# ---------------------------------------------------------------------------
# 2. FastAPI Endpoint & Concurrency Failure Suite (M4 Integration)
# ---------------------------------------------------------------------------

def test_api_input_errors_and_max_boundaries() -> None:
    _, api_server = _get_fastapi_app_or_skip()
    from fastapi.testclient import TestClient

    app = api_server.create_app(enable_live=False)
    client = TestClient(app)

    # Blank / whitespace input -> 400 EMPTY_INPUT
    r_blank = client.post(
        "/api/analyze",
        json={"drug_name": "   ", "spl_excerpt": VALID_SPL, "patient_snapshot": VALID_PT, "mode": "auto"},
    )
    assert r_blank.status_code == 400
    assert r_blank.json()["error_code"] == "EMPTY_INPUT"

    # Invalid UTF-8 bytes -> 400 INVALID_ENCODING
    r_utf8 = client.post(
        "/api/analyze",
        content=b'{"drug_name": "\xff\xfe", "spl_excerpt": "invalid"}',
        headers={"Content-Type": "application/json"},
    )
    assert r_utf8.status_code == 400
    assert r_utf8.json()["error_code"] == "INVALID_ENCODING"

    # Malformed JSON -> 400 MALFORMED_REQUEST
    r_mal = client.post(
        "/api/analyze",
        content=b"{bad json",
        headers={"Content-Type": "application/json"},
    )
    assert r_mal.status_code == 400
    assert r_mal.json()["error_code"] == "MALFORMED_REQUEST"

    # Exact 8000 accepted vs 8001 rejected (413 INPUT_TOO_LARGE)
    r_8000 = client.post(
        "/api/analyze",
        json={
            "drug_name": "testdrug",
            "spl_excerpt": "2.1 Dosage: " + ("A" * (MAX_SPL_EXCERPT_CHARS - 12)),
            "patient_snapshot": VALID_PT,
            "mode": "auto",
            "request_id": "len-8000",
        },
    )
    assert r_8000.status_code == 200
    assert r_8000.json()["request_id"] == "len-8000"

    r_8001 = client.post(
        "/api/analyze",
        json={
            "drug_name": "testdrug",
            "spl_excerpt": "A" * (MAX_SPL_EXCERPT_CHARS + 1),
            "patient_snapshot": VALID_PT,
            "mode": "auto",
        },
    )
    assert r_8001.status_code == 413
    assert r_8001.json()["error_code"] == "INPUT_TOO_LARGE"

    # Body > 64 KiB -> 413 INPUT_TOO_LARGE
    oversized_body = json.dumps({
        "drug_name": "testdrug",
        "spl_excerpt": VALID_SPL,
        "patient_snapshot": VALID_PT,
        "extra_pad": "X" * (MAX_HTTP_BODY_BYTES + 500),
    }).encode("utf-8")
    r_big = client.post(
        "/api/analyze",
        content=oversized_body,
        headers={"Content-Type": "application/json"},
    )
    assert r_big.status_code == 413
    assert r_big.json()["error_code"] == "INPUT_TOO_LARGE"


def test_api_offline_timeout_and_concurrent_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    _, api_server = _get_fastapi_app_or_skip()
    from fastapi.testclient import TestClient

    app = api_server.create_app(enable_live=False)
    runtime = app.state.runtime
    client = TestClient(app)

    # 1. Offline live model -> 503 on mode="live", saved_replay/rule_baseline fallback on mode="auto"
    r_live = client.post(
        "/api/analyze",
        json={"drug_name": "levetiracetam", "spl_excerpt": VALID_SPL, "patient_snapshot": VALID_PT, "mode": "live"},
    )
    assert r_live.status_code == 503
    assert r_live.json()["error_code"] == "MODEL_UNAVAILABLE"

    r_auto = client.post(
        "/api/analyze",
        json={"drug_name": "levetiracetam", "spl_excerpt": VALID_SPL, "patient_snapshot": VALID_PT, "mode": "auto", "request_id": "auto-fb"},
    )
    assert r_auto.status_code == 200
    body = r_auto.json()
    assert body["request_id"] == "auto-fb"
    assert body["adapted"]["inference_mode"] in ("saved_replay", "rule_baseline")

    # Unknown custom input in strict mode="replay" returns 503 MODEL_UNAVAILABLE; real showcase item returns 200 saved_replay
    r_miss_replay = client.post(
        "/api/analyze",
        json={"drug_name": "levetiracetam", "spl_excerpt": VALID_SPL, "patient_snapshot": VALID_PT, "mode": "replay"},
    )
    assert r_miss_replay.status_code == 503

    showcase_data = client.get("/api/showcase").json()
    first_item = showcase_data["items"][0]
    r_hit_replay = client.post(
        "/api/analyze",
        json={
            "drug_name": first_item["drug_name"],
            "spl_excerpt": first_item["spl_excerpt"],
            "patient_snapshot": first_item["patient_snapshot"],
            "mode": "replay",
            "request_id": "sc-replay-hit",
        },
    )
    assert r_hit_replay.status_code == 200
    assert r_hit_replay.json()["request_id"] == "sc-replay-hit"
    assert r_hit_replay.json()["adapted"]["inference_mode"] == "saved_replay"

    # 2. Simulated timeout -> 504 INFERENCE_TIMEOUT
    class _DummyRunner:
        checkpoint_version = "dummy-ckpt@12345678"

    async def _raise_timeout(*args: Any, **kwargs: Any) -> Any:
        raise TimeoutError("Simulated 15s inference timeout")

    monkeypatch.setattr(runtime, "ensure_adapted_runner", lambda: _DummyRunner())
    monkeypatch.setattr(runtime, "_run_runner_with_timeout", _raise_timeout)
    r_to = client.post(
        "/api/analyze",
        json={"drug_name": "levetiracetam", "spl_excerpt": VALID_SPL, "patient_snapshot": VALID_PT, "mode": "live"},
    )
    assert r_to.status_code == 504
    assert r_to.json()["error_code"] == "INFERENCE_TIMEOUT"

    # 3. Concurrent two-user isolation via TestClient (restore offline runtime)
    monkeypatch.undo()

    def post_req(uid: int) -> tuple[str, str, str]:
        rid = f"concurrent-{uid}"
        pt = f"User {uid} patient; CrCl {'20' if uid % 2 == 0 else '75'} mL/min; no CYP inhibitors."
        r = client.post(
            "/api/analyze",
            json={
                "drug_name": "ranolazine" if uid % 2 == 0 else "abacavir",
                "spl_excerpt": VALID_SPL,
                "patient_snapshot": pt,
                "mode": "auto",
                "request_id": rid,
            },
        )
        assert r.status_code == 200
        j = r.json()
        return rid, j["request_id"], j["adapted"]["decision"]

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        res = list(pool.map(post_req, range(12)))
    for idx, (expected_rid, got_rid, decision) in enumerate(res):
        assert got_rid == expected_rid
        assert decision == ("CONTRAINDICATED" if idx % 2 == 0 else "STANDARD")


# ---------------------------------------------------------------------------
# 3. UI Static Checks (M4) & Kaggle Release Checks (M6)
# ---------------------------------------------------------------------------

def test_ui_responsive_375px_accessibility_and_cancellation() -> None:
    app_dir = REPO_ROOT / "app"
    if not (app_dir / "index.html").is_file():
        pytest.skip("Awaiting M4 landing (app/index.html, app/styles.css, app/app.js)")

    html = (app_dir / "index.html").read_text(encoding="utf-8")
    css = (app_dir / "styles.css").read_text(encoding="utf-8")
    js = (app_dir / "app.js").read_text(encoding="utf-8")

    # Mobile viewport 375px responsiveness & no forced fixed width > 375px
    assert "viewport" in html and "width=device-width" in html
    assert "@media" in css
    assert not re.search(r"min-width\s*:\s*(?:[4-9]\d{2}|1\d{3})px", css), "CSS min-width > 375px risks mobile overflow"

    # Accessibility: keyboard focus & contrast / aria / copy or reset controls
    assert "focus-visible" in css or ":focus" in css
    assert "AbortController" in js
    assert "request_id" in js
    assert "reset" in html.lower() or "Reset" in html


def test_kaggle_release_metadata_and_notebook_syntax() -> None:
    kaggle_dir = REPO_ROOT / "release" / "kaggle"
    if not kaggle_dir.is_dir():
        pytest.skip("Awaiting M6 landing (release/kaggle/)")

    meta_path = kaggle_dir / "model-metadata.json"
    inst_path = kaggle_dir / "model-instance-metadata.json"
    nb_path = kaggle_dir / "inference_notebook.ipynb"
    assert meta_path.is_file(), "release/kaggle/model-metadata.json missing"
    assert inst_path.is_file(), "release/kaggle/model-instance-metadata.json missing"
    assert nb_path.is_file(), "release/kaggle/inference_notebook.ipynb missing"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    inst = json.loads(inst_path.read_text(encoding="utf-8"))
    assert meta.get("ownerSlug") and meta.get("slug") or meta.get("modelSlug")
    assert inst.get("framework") and inst.get("licenseName")

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert code_cells, "Kaggle notebook has no code cells"
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        # Strip IPython magics before ast.parse
        clean_lines = [ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%"))]
        ast.parse("\n".join(clean_lines), filename=f"cell_{idx}.py")
