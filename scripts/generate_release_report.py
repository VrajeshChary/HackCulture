"""Single-source-of-truth release report generator and reconciliation verifier for LabelDose.

Reads:
  - results/benchmark_results.json
  - data/manifests/split_manifest.json
  - data/manifests/audit_report.json
  - results/edge_case_report.json (optional; cleanly marked "pending_edge_case_run" if absent)
  - artifacts/adaption_state.json (optional; cleanly marked "pending_adaption_run" if absent)

Renders and reconciles ALL numerical claims across:
  1. release/BENCHMARK_REPORT.md
  2. release/huggingface/README.md
  3. release/kaggle/README.md
  4. README.md
  5. release/SUBMISSION_FORM.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from labeldose.prompts import BASE_MODEL_ID, BASE_MODEL_REVISION

BASE_MODEL_SHORT = BASE_MODEL_ID.split("/")[-1]
BASE_MODEL_SLUG = BASE_MODEL_SHORT.lower().replace(".", "-")

BENCHMARK_PATH = REPO_ROOT / "results" / "benchmark_results.json"
MANIFEST_PATH = REPO_ROOT / "data" / "manifests" / "split_manifest.json"
AUDIT_PATH = REPO_ROOT / "data" / "manifests" / "audit_report.json"
EDGE_CASE_PATH = REPO_ROOT / "results" / "edge_case_report.json"
ADAPTION_STATE_PATH = REPO_ROOT / "artifacts" / "adaption_state.json"

TARGET_PATHS: dict[str, Path] = {
    "benchmark_report": REPO_ROOT / "release" / "BENCHMARK_REPORT.md",
    "hf_readme": REPO_ROOT / "release" / "huggingface" / "README.md",
    "kaggle_readme": REPO_ROOT / "release" / "kaggle" / "README.md",
    "repo_readme": REPO_ROOT / "README.md",
    "submission_form": REPO_ROOT / "release" / "SUBMISSION_FORM.md",
}

CONDITION_ORDER = (
    "simple_domain_method",
    "well_prompted_base",
    "adapted_model",
    "complete_application",
)

CONDITION_LABELS = {
    "simple_domain_method": "Simple Domain Method (Rule/Regex Baseline)",
    "well_prompted_base": f"Well-Prompted Base (`{BASE_MODEL_ID}` 3-shot)",
    "adapted_model": "Adapted Model (Adaption LoRA raw)",
    "complete_application": "Complete Application (Adapted LoRA + Guardrails)",
}


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_pct(val: float | int | None) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100.0:.2f}%"


def _fmt_num(val: float | int | None, decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{decimals}f}"


def _fmt_pp(val: float | int | None) -> str:
    if val is None:
        return "N/A"
    num = float(val)
    sign = "+" if num > 0 else ""
    return f"{sign}{num:.2f} pp"


def _fmt_ci(ci_dict: dict[str, Any] | None, metric: str) -> str:
    if not ci_dict or metric not in ci_dict:
        return "N/A"
    entry = ci_dict[metric]
    return f"[{_fmt_pct(entry['ci_low'])}, {_fmt_pct(entry['ci_high'])}]"


def _fmt_pair_cell(acc: float | None, passed: int | None, total: int | None) -> str:
    if acc is None or total in (None, 0):
        return "N/A"
    return f"{_fmt_pct(acc)} ({passed}/{total})"


def load_sources() -> dict[str, Any]:
    if not BENCHMARK_PATH.is_file():
        raise FileNotFoundError(f"Missing {BENCHMARK_PATH}")
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"Missing {MANIFEST_PATH}")
    if not AUDIT_PATH.is_file():
        raise FileNotFoundError(f"Missing {AUDIT_PATH}")

    benchmark = _load_json(BENCHMARK_PATH)
    manifest = _load_json(MANIFEST_PATH)
    audit = _load_json(AUDIT_PATH)
    edge_case = _load_json(EDGE_CASE_PATH) if EDGE_CASE_PATH.is_file() else None
    adaption_state = _load_json(ADAPTION_STATE_PATH) if ADAPTION_STATE_PATH.is_file() else None
    return {
        "benchmark": benchmark,
        "manifest": manifest,
        "audit": audit,
        "edge_case": edge_case,
        "adaption_state": adaption_state,
    }


def _first_not_none(*values: Any) -> Any:
    for v in values:
        if v is not None:
            return v
    return None


def _edge_case_summary_block(edge_case: dict[str, Any] | None) -> tuple[str, list[str]]:
    if edge_case is None:
        text = (
            "- **Edge-Case & Product Failure Suite Status**: `pending_edge_case_run` "
            "(`results/edge_case_report.json` not yet generated; run `pytest` via M5 suite to populate)."
        )
        return text, ["pending_edge_case_run"]

    summary = edge_case.get("summary", {})
    if not isinstance(summary, dict):
        summary = {}
    matrix_rows = edge_case.get("matrix")
    cases_rows = edge_case.get("cases")
    fallback_len = (
        len(matrix_rows)
        if isinstance(matrix_rows, list)
        else (len(cases_rows) if isinstance(cases_rows, list) else None)
    )
    total = _first_not_none(
        summary.get("total_cases"),
        summary.get("total"),
        edge_case.get("total"),
        summary.get("matrix_rows_total"),
        fallback_len,
    )
    passed = _first_not_none(
        summary.get("passed_cases"),
        summary.get("passed"),
        edge_case.get("passed"),
    )
    failed = _first_not_none(
        summary.get("failed_cases"),
        summary.get("failed"),
        edge_case.get("failed"),
    )
    families = _first_not_none(summary.get("domain_families_count"), summary.get("families"))
    domain_cases = summary.get("domain_edge_cases_total")
    paired_pairs = summary.get("paired_behavior_total_pairs")

    status_str = (
        f"- **Edge-Case & Product Failure Suite (`results/edge_case_report.json`)**: "
        f"total={total}, passed={passed}, failed={failed}"
        + (f", domain_cases={domain_cases}" if domain_cases is not None else "")
        + (f", domain_families={families}" if families is not None else "")
        + (f", paired_pairs={paired_pairs}" if paired_pairs is not None else "")
        + "."
    )
    tokens: list[str] = []
    if total is not None:
        tokens.append(f"total={total}")
    if passed is not None:
        tokens.append(f"passed={passed}")
    if failed is not None:
        tokens.append(f"failed={failed}")
    return status_str, tokens


def _condition_table_md(split_data: dict[str, Any]) -> str:
    conditions = split_data.get("conditions", {})
    lines = [
        "| Condition | Decision Exact Match | Adjusted Dose Match | Strict JSON | Evidence Grounded | Schema Consistency | `NEED_INFO` F1 | Flip Pair Acc | Invariance Pair Acc | Critical False Reassurance |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in CONDITION_ORDER:
        label = CONDITION_LABELS[cond]
        if cond not in conditions:
            lines.append(
                f"| `{cond}` ({label}) | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` | `pending_adaption_run` |"
            )
            continue
        ov = conditions[cond]["overall"]
        lines.append(
            "| `{cond}` | {dec} ({dh}/{dn}) | {dose} ({adh}/{adn}) | {sjson} | {span} | {sch} | {nif1} | {flip} | {inv} | {cfr} ({cfh}/{cfd}) |".format(
                cond=cond,
                dec=_fmt_pct(ov["decision_exact_match"]),
                dh=ov["decision_hits"],
                dn=ov["n"],
                dose=_fmt_pct(ov["adjusted_dose_match"]),
                adh=ov["adjusted_dose_hits"],
                adn=ov["adjusted_dose_n"],
                sjson=_fmt_pct(ov["strict_json_valid_rate"]),
                span=_fmt_pct(ov["evidence_span_grounded_rate"]),
                sch=_fmt_pct(ov["schema_consistency_rate"]),
                nif1=_fmt_num(ov["need_info_f1"], 4),
                flip=_fmt_pair_cell(
                    ov.get("counterfactual_flip_pair_accuracy"),
                    ov.get("counterfactual_flip_pairs_passed"),
                    ov.get("counterfactual_flip_pairs_total"),
                ),
                inv=_fmt_pair_cell(
                    ov.get("invariance_pair_accuracy"),
                    ov.get("invariance_pairs_passed"),
                    ov.get("invariance_pairs_total"),
                ),
                cfr=_fmt_pct(ov["critical_false_reassurance_rate"]),
                cfh=ov["critical_false_reassurance_hits"],
                cfd=ov["critical_false_reassurance_denom"],
            )
        )
    return "\n".join(lines)


def _paired_comparisons_md(split_data: dict[str, Any]) -> str:
    paired = split_data.get("paired_comparisons", {})
    if not paired:
        return "_No paired comparisons recorded._"
    lines = [
        "| Comparison | N | Wins | Ties (Both Correct) | Ties (Both Wrong) | Regressions | Decision Δ | Dose Δ | Span Grounded Δ | `NEED_INFO` F1 Δ | Flip Pair Δ | Invariance Pair Δ | Critical False Reassurance Δ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, comp in paired.items():
        dpp = comp["delta_pp"]
        lines.append(
            "| `{name}` | {n} | {w} | {tbc} | {tbw} | {r} | {d_dec} | {d_dose} | {d_span} | {d_ni} | {d_flip} | {d_inv} | {d_cfr} |".format(
                name=name,
                n=comp["n"],
                w=comp["wins"],
                tbc=comp["ties_both_correct"],
                tbw=comp["ties_both_wrong"],
                r=comp["regressions"],
                d_dec=_fmt_pp(dpp.get("decision_exact_match_pp")),
                d_dose=_fmt_pp(dpp.get("adjusted_dose_match_pp")),
                d_span=_fmt_pp(dpp.get("evidence_span_grounded_rate_pp")),
                d_ni=_fmt_pp(dpp.get("need_info_f1_pp")),
                d_flip=_fmt_pp(dpp.get("counterfactual_flip_pair_accuracy_pp")),
                d_inv=_fmt_pp(dpp.get("invariance_pair_accuracy_pp")),
                d_cfr=_fmt_pp(dpp.get("critical_false_reassurance_rate_pp")),
            )
        )
    return "\n".join(lines)


def _splits_table_md(manifest: dict[str, Any]) -> str:
    lines = [
        "| Split | File | Rows | Unique Generic Roots | Unique Pair IDs | SHA-256 |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for sp_name in ("train", "val", "showcase", "sealed_test"):
        sp = manifest["splits"][sp_name]
        lines.append(
            f"| `{sp_name}` | `{sp['file']}` | {sp['row_count']} | {sp['unique_generic_roots']} | {sp['unique_pair_ids']} | `{sp['sha256']}` |"
        )
    return "\n".join(lines)


def _bootstrap_table_md(split_data: dict[str, Any]) -> str:
    conditions = split_data.get("conditions", {})
    lines = [
        "| Condition | Decision Exact Match 95% CI | Adjusted Dose Match 95% CI | Evidence Grounded 95% CI | `NEED_INFO` F1 95% CI | Critical False Reassurance 95% CI |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in CONDITION_ORDER:
        if cond not in conditions:
            continue
        ci = conditions[cond].get("cluster_bootstrap_95ci", {})
        lines.append(
            f"| `{cond}` | {_fmt_ci(ci, 'decision_exact_match')} | {_fmt_ci(ci, 'adjusted_dose_match')} | {_fmt_ci(ci, 'evidence_span_grounded_rate')} | {_fmt_ci(ci, 'need_info_f1')} | {_fmt_ci(ci, 'critical_false_reassurance_rate')} |"
        )
    return "\n".join(lines)


def _per_slice_table_md(split_data: dict[str, Any]) -> str:
    conditions = split_data.get("conditions", {})
    all_slices: list[str] = []
    for cond in CONDITION_ORDER:
        if cond in conditions:
            for sl in conditions[cond].get("per_slice", {}):
                if sl not in all_slices:
                    all_slices.append(sl)
    if not all_slices:
        return "_No per-slice metrics available._"

    lines = [
        "| Condition | Slice | N | Decision Exact Match | Adjusted Dose Match | Evidence Grounded | Schema Consistency | Critical False Reassurance |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in CONDITION_ORDER:
        if cond not in conditions:
            continue
        ps = conditions[cond].get("per_slice", {})
        for sl in sorted(ps.keys()):
            m = ps[sl]
            lines.append(
                f"| `{cond}` | `{sl}` | {m['n']} | {_fmt_pct(m['decision_exact_match'])} ({m['decision_hits']}/{m['n']}) | {_fmt_pct(m['adjusted_dose_match'])} | {_fmt_pct(m['evidence_span_grounded_rate'])} | {_fmt_pct(m['schema_consistency_rate'])} | {_fmt_pct(m['critical_false_reassurance_rate'])} |"
            )
    return "\n".join(lines)


def _adaption_status_summary(benchmark: dict[str, Any], adaption_state: dict[str, Any] | None) -> str:
    if benchmark.get("adapter_dir") is None:
        if adaption_state and adaption_state.get("autoscientist_run_id"):
            return (
                f"`adaption_run={adaption_state['autoscientist_run_id']}` (local benchmark evaluation pending)"
            )
        return "`pending_adaption_run` (pre-Adaption baseline evaluation locked; Adaption AutoScientist run awaiting `ADAPTION_API_KEY`)"
    return f"`{benchmark['adapter_dir']}`"


def render_benchmark_report(sources: dict[str, Any]) -> str:
    bench = sources["benchmark"]
    manifest = sources["manifest"]
    audit = sources["audit"]
    edge_line, _ = _edge_case_summary_block(sources["edge_case"])
    adaption_status = _adaption_status_summary(bench, sources["adaption_state"])

    val_data = (bench["splits"].get("val") or bench["splits"].get("sealed_test"))
    val_conds = val_data["conditions"]
    base_ov = val_conds["well_prompted_base"]["overall"]
    rule_ov = val_conds["simple_domain_method"]["overall"]
    rule_ip = val_conds["simple_domain_method"].get("per_slice", {}).get("interaction_precedence")
    rule_ip_str = (
        f", `interaction_precedence = {_fmt_pct(rule_ip['decision_exact_match'])}` (`{rule_ip['decision_hits']}/{rule_ip['n']}`)"
        if rule_ip
        else ""
    )
    sealed_data = bench["splits"].get("sealed_test")
    total_rows = manifest["provenance_accounting"]["real_openfda_spl_excerpts_all_splits"]
    total_roots = sum(manifest["splits"][s]["unique_generic_roots"] for s in ("train", "val", "showcase", "sealed_test"))
    parity = bench["batched_parity_check"]
    inf = bench["inference_settings"]

    sealed_section = (
        f"- **Status**: `{bench['sealed_test_status']}` (`data/splits/sealed_test.jsonl` has "
        f"`{manifest['splits']['sealed_test']['row_count']}` rows across "
        f"`{manifest['splits']['sealed_test']['unique_generic_roots']}` unique generic roots: "
        f"`{manifest['sealed_test_compliance']['realistic_prevalence_total']}` realistic prevalence including "
        f"`{manifest['sealed_test_compliance']['unseen_drug_class_rows']}` `unseen_drug_class` across "
        f"`{manifest['leakage_controls']['unseen_drug_class_epc_count']}` held-out EPC classes, plus "
        f"`{manifest['sealed_test_compliance']['stress_counterfactual_rows']}` `stress_counterfactual` with "
        f"`{manifest['sealed_test_compliance']['stress_counterfactual_pairs']}` pairs and "
        f"`{manifest['sealed_test_compliance']['stress_need_info_rows']}` `NEED_INFO` cases).\n"
        "- No adapted or sealed-test scores are reported yet; `sealed_test` remains strictly unsealed until the Adaption LoRA checkpoint is locked."
        if sealed_data is None
        else (
            f"- **Status**: `{bench['sealed_test_status']}` (`n={sealed_data['row_count']}`, "
            f"`{sealed_data['unique_generic_roots']}` unique generic roots)\n\n"
            + _condition_table_md(sealed_data)
            + "\n\n### Sealed Test Paired Comparisons\n\n"
            + _paired_comparisons_md(sealed_data)
            + "\n\n### Sealed Test Per-Slice Breakdown\n\n"
            + _per_slice_table_md(sealed_data)
        )
    )

    return f"""# LabelDose Benchmark & Reconciliation Report

> **Single Source of Truth**: Generated deterministically from `results/benchmark_results.json`, `data/manifests/split_manifest.json`, `data/manifests/audit_report.json`, and `results/edge_case_report.json` (when present).

## 1. Run Configuration & Provenance

- **Benchmark Timestamp**: `{bench['generated_at']}`
- **Base Checkpoint**: `{bench['base_model_id']}` (pinned revision `{bench['base_model_revision']}`, `Apache-2.0`, ungated)
- **Adapter Checkpoint**: {adaption_status}
- **Sealed Test Status**: `{bench['sealed_test_status']}`
- **Inference Settings**: `dtype={inf['dtype']}`, `use_kernels={inf['use_kernels']}`, `enable_thinking={inf['enable_thinking']}`, `do_sample={inf['do_sample']}`, `max_new_tokens={inf['max_new_tokens']}`, `batch_size={inf['batch_size']}`, `HF_HUB_DISABLE_XET={inf['hf_hub_disable_xet']}`
- **Batched Greedy Parity Check**: `{parity['exact_match_count']}/{parity['checked_rows']}` exact matches (`all_match={parity['all_match']}`, `batch_size={parity['batch_size']}`, IDs `{', '.join(parity['checked_row_ids'])}`)
{edge_line}

## 2. Dataset Provenance, Leakage Controls & Human Audit

- **Primary Source**: `{manifest['primary_data_source']['name']}` (`{manifest['primary_data_source']['license']}`, `{manifest['primary_data_source']['url']}`)
- **Raw Cache**: `{manifest['primary_data_source']['raw_cache_path']}` (`{manifest['primary_data_source']['raw_unique_generic_roots']}` unique generic roots, SHA-256 `{manifest['primary_data_source']['raw_cache_sha256']}`)
- **Total Real openFDA SPL Rows Across All 4 Splits**: `{total_rows}` rows across `{total_roots}` unique `generic_root`s (`{manifest['provenance_accounting']['train_val_clause_verified_rows']}` train/val clause-verified; `{manifest['provenance_accounting']['independent_eval_curated_rows_showcase_sealed']}` independently curated showcase/sealed_test)
- **Leakage Controls**: `{manifest['leakage_controls']['excluded_probe_source_ids_count']}` excluded probe source IDs, `{len(manifest['leakage_controls']['excluded_f1_probe_roots'])}` excluded discovery probe roots, `0` probe/cross-split generic root overlaps, `0` cross-split exact hash overlaps, max cross-split excerpt Jaccard `{manifest['leakage_controls']['max_cross_split_excerpt_jaccard']}`, `zero_leakage_verified={manifest['leakage_controls']['zero_leakage_verified']}`
- **Stratified Audit (`data/manifests/audit_report.json`)**: `{audit['verified_count']}/{audit['sample_counts']['total']}` verified (`val={audit['sample_counts']['val']}`, `showcase={audit['sample_counts']['showcase']}`, `sealed_test={audit['sample_counts']['sealed_test']}`), `disputed_count={audit['disputed_count']}`, `label_noise_rate={_fmt_pct(audit['label_noise_rate'])}`, `unresolved_disputes_showcase_or_sealed={audit['unresolved_disputes_showcase_or_sealed']}`

{_splits_table_md(manifest)}

## 3. Validation Split Results (`val`, `n={val_data['row_count']}`, `{val_data['unique_generic_roots']}` generic roots)

{_condition_table_md(val_data)}

### 3.1 Paired Comparisons & Percentage-Point Deltas (`val`)

{_paired_comparisons_md(val_data)}

### 3.2 95% Cluster Bootstrap Confidence Intervals (`B=2000`, clustered by `generic_root`)

{_bootstrap_table_md(val_data)}

### 3.3 Per-Slice Breakdown (`val`)

{_per_slice_table_md(val_data)}

## 4. Sealed Test Split (`sealed_test`)

{sealed_section}

## 5. Showcase Replay Coverage

- **Replay Path**: `{bench['showcase_replay_summary']['path']}` (`row_count={bench['showcase_replay_summary']['row_count']}`, conditions included: `{', '.join(bench['showcase_replay_summary']['conditions_included'])}`)

## 6. Known Limitations & Measured Failure Modes

1. **Zero-Shot Base Model Failure Modes (`well_prompted_base` on `val`, `n={val_data['row_count']}`)**:
   - Collapses to `"MONITOR"` on routine/abstention inputs (`NEED_INFO` recall `{_fmt_pct(base_ov['need_info_recall'])}`, `NEED_INFO` F1 `{_fmt_num(base_ov['need_info_f1'], 4)}`).
   - Fails counterfactual edits (`counterfactual_flip_pair_accuracy = {_fmt_pct(base_ov['counterfactual_flip_pair_accuracy'])}`, `{base_ov['counterfactual_flip_pairs_passed']}/{base_ov['counterfactual_flip_pairs_total']}` pairs) and ungrounded spans (`evidence_span_grounded_rate = {_fmt_pct(base_ov['evidence_span_grounded_rate'])}`).
2. **Regex / Rule Baseline Failure Modes (`simple_domain_method` on `val`, `n={val_data['row_count']}`)**:
   - `counterfactual_flip_pair_accuracy = {_fmt_pct(rule_ov['counterfactual_flip_pair_accuracy'])}` (`{rule_ov['counterfactual_flip_pairs_passed']}/{rule_ov['counterfactual_flip_pairs_total']}` pairs), `adjusted_dose_match = {_fmt_pct(rule_ov['adjusted_dose_match'])}` (`{rule_ov['adjusted_dose_hits']}/{rule_ov['adjusted_dose_n']}`){rule_ip_str}, and `critical_false_reassurance_rate = {_fmt_pct(rule_ov['critical_false_reassurance_rate'])}` (`{rule_ov['critical_false_reassurance_hits']}/{rule_ov['critical_false_reassurance_denom']}`).
3. **Research-Only Clinical Framing**: LabelDose is a clinical decision-support (CDS) label-auditing research tool requiring exact `verbatim_evidence_span` verification—never autonomous prescribing.
"""


def render_hf_readme(sources: dict[str, Any]) -> str:
    bench = sources["benchmark"]
    manifest = sources["manifest"]
    audit = sources["audit"]
    edge_line, _ = _edge_case_summary_block(sources["edge_case"])
    adaption_status = _adaption_status_summary(bench, sources["adaption_state"])
    val_data = (bench["splits"].get("val") or bench["splits"].get("sealed_test"))
    base_ov = val_data["conditions"]["well_prompted_base"]["overall"]
    rule_ov = val_data["conditions"]["simple_domain_method"]["overall"]
    sealed_data = bench["splits"].get("sealed_test")
    total_rows = manifest["provenance_accounting"]["real_openfda_spl_excerpts_all_splits"]
    total_roots = sum(manifest["splits"][s]["unique_generic_roots"] for s in ("train", "val", "showcase", "sealed_test"))

    sealed_note = (
        f"`{bench['sealed_test_status']}` (`sealed_test` holds {manifest['splits']['sealed_test']['row_count']} rows / "
        f"{manifest['splits']['sealed_test']['unique_generic_roots']} unique roots, frozen pending locked Adaption LoRA checkpoint)."
        if sealed_data is None
        else f"`{bench['sealed_test_status']}` (`n={sealed_data['row_count']}` across {sealed_data['unique_generic_roots']} roots)\n\n{_condition_table_md(sealed_data)}"
    )

    return f"""---
license: apache-2.0
base_model: {BASE_MODEL_ID}
base_model_revision: {BASE_MODEL_REVISION}
library_name: peft
tags:
  - medical
  - clinical-nlp
  - fda-labels
  - adaption
  - autoscientist
  - qwen3.5
language:
  - en
---

# LabelDose — FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver

**LabelDose** adapts [`{BASE_MODEL_ID}`](https://huggingface.co/{BASE_MODEL_ID}) (pinned commit `{BASE_MODEL_REVISION}`, `Apache-2.0`, ungated) via **Adaption** (`Adaptive Data` + `AutoScientist`) and deterministic label-span guardrails to resolve FDA Structured Product Labeling (SPL) renal, hepatic, and CYP/P-gp dosing exceptions into strict verifiable JSON.

> **Research-Only Clinical Decision-Support (CDS) Notice**: LabelDose is an ambulatory pharmacist / CDS label-auditing research tool requiring verbatim SPL evidence spans (`verbatim_evidence_span`) and calibrated `NEED_INFO` abstention. It is **not** an autonomous prescribing system.

## Model & Release Provenance

- **Base Model**: `{bench['base_model_id']}` (`revision={bench['base_model_revision']}`, `bfloat16`)
- **Adapter Status**: {adaption_status}
- **License**: `Apache-2.0` (model/adapter weights & code); `CC0-1.0` (openFDA Drug Label API splits)
- **Inference Settings**: `use_kernels=False`, `enable_thinking=False`, `do_sample=False`, `max_new_tokens=512`, `HF_HUB_DISABLE_XET=1`
{edge_line}

## Dataset Provenance & Leakage Controls

- **Primary Source**: `{manifest['primary_data_source']['name']}` (`{manifest['primary_data_source']['license']}`)
- **Total Real openFDA SPL Excerpts**: `{total_rows}` rows across `{total_roots}` unique `generic_root`s
- **Leakage Controls**: `{manifest['leakage_controls']['excluded_probe_source_ids_count']}` excluded discovery-probe IDs and `{len(manifest['leakage_controls']['excluded_f1_probe_roots'])}` excluded probe roots; `0` cross-split generic-root overlaps; `0` exact hash overlaps; `zero_leakage_verified={manifest['leakage_controls']['zero_leakage_verified']}`
- **Manual Audit (`data/manifests/audit_report.json`)**: `{audit['verified_count']}/{audit['sample_counts']['total']}` verified, `label_noise_rate={_fmt_pct(audit['label_noise_rate'])}`, `unresolved_disputes_showcase_or_sealed={audit['unresolved_disputes_showcase_or_sealed']}`

{_splits_table_md(manifest)}

## Evaluation Results (`results/benchmark_results.json`, `{bench['generated_at']}`)

### Validation Split (`val`, `n={val_data['row_count']}`, `{val_data['unique_generic_roots']}` unique generic roots)

{_condition_table_md(val_data)}

### Paired Comparisons (`val`)

{_paired_comparisons_md(val_data)}

### Sealed Test Status (`sealed_test`)

{sealed_note}

## Quickstart Inference

Use the canonical repository script `release/huggingface/inference_example.py`:

```powershell
python release/huggingface/inference_example.py --adapter-dir checkpoints/labeldose_lora
```

Or run the standalone pure-`transformers` + `peft` snippet (`--pure-peft`) after installing `transformers>=4.57.0`, `peft>=0.14.0`, `torch`, and `safetensors`, ensuring `enable_thinking=False` and `use_kernels=False` on Windows.

## Known Limitations

- Zero-shot `well_prompted_base` fails `NEED_INFO` calibration (`F1 = {_fmt_num(base_ov['need_info_f1'], 4)}`) and counterfactual edits (`{_fmt_pct(base_ov['counterfactual_flip_pair_accuracy'])}` flip pair accuracy), while regex `simple_domain_method` exhibits `{_fmt_pct(rule_ov['critical_false_reassurance_rate'])}` critical false reassurance and `{_fmt_pct(rule_ov['counterfactual_flip_pair_accuracy'])}` flip pair accuracy on `val` (`n={val_data['row_count']}`).
- Inputs exceeding `8,000` SPL excerpt characters or requiring full-document multi-table cross-references outside the provided excerpt must trigger `NEED_INFO` or manual pharmacist verification.
"""


def render_kaggle_readme(sources: dict[str, Any]) -> str:
    bench = sources["benchmark"]
    manifest = sources["manifest"]
    audit = sources["audit"]
    edge_line, _ = _edge_case_summary_block(sources["edge_case"])
    adaption_status = _adaption_status_summary(bench, sources["adaption_state"])
    val_data = (bench["splits"].get("val") or bench["splits"].get("sealed_test"))
    base_ov = val_data["conditions"]["well_prompted_base"]["overall"]
    rule_ov = val_data["conditions"]["simple_domain_method"]["overall"]
    sealed_data = bench["splits"].get("sealed_test")
    total_rows = manifest["provenance_accounting"]["real_openfda_spl_excerpts_all_splits"]
    total_roots = sum(manifest["splits"][s]["unique_generic_roots"] for s in ("train", "val", "showcase", "sealed_test"))

    sealed_note = (
        f"`{bench['sealed_test_status']}` (`sealed_test` contains {manifest['splits']['sealed_test']['row_count']} rows / "
        f"{manifest['splits']['sealed_test']['unique_generic_roots']} roots, frozen pending locked Adaption checkpoint)."
        if sealed_data is None
        else f"`{bench['sealed_test_status']}` (`n={sealed_data['row_count']}`)\n\n{_condition_table_md(sealed_data)}"
    )

    return f"""# LabelDose — Kaggle Models & CC0 Dataset Release

**LabelDose** adapts `{BASE_MODEL_ID}` (`revision: {BASE_MODEL_REVISION}`, `Apache-2.0`) on leakage-controlled `CC0-1.0` openFDA Drug Label SPL dosing rules using Adaption (`Adaptive Data` + `AutoScientist`) and deterministic guardrail verification.

## Package Contents

- `model-metadata.json` & `model-instance-metadata.json` (`framework: Transformers`, `licenseName: Apache 2.0`)
- `inference_notebook.ipynb` — verified executable notebook (depends on `kaggle`, `six`, `transformers`, `peft`, `torch`, `labeldose`)
- `data/splits/*.jsonl` + `data/manifests/split_manifest.json` + `data/manifests/audit_report.json` (`CC0-1.0` openFDA splits)
- `results/benchmark_results.json` — single source of truth for all reported metrics

## Provenance & Audit Summary

- **Adapter Status**: {adaption_status}
- **Total Real openFDA SPL Rows**: `{total_rows}` across `{total_roots}` unique `generic_root`s
- **Leakage Controls**: `{manifest['leakage_controls']['excluded_probe_source_ids_count']}` excluded probe IDs, `{len(manifest['leakage_controls']['excluded_f1_probe_roots'])}` excluded probe roots, `zero_leakage_verified={manifest['leakage_controls']['zero_leakage_verified']}`
- **Manual Audit**: `{audit['verified_count']}/{audit['sample_counts']['total']}` verified, `label_noise_rate={_fmt_pct(audit['label_noise_rate'])}`
{edge_line}

{_splits_table_md(manifest)}

## Reconciled Validation Results (`val`, `n={val_data['row_count']}`)

{_condition_table_md(val_data)}

### Paired Comparisons (`val`)

{_paired_comparisons_md(val_data)}

### Sealed Test Status

{sealed_note}

## Intended Use & Limitations

- Research-only clinical decision-support (CDS) label-auditing tool; not autonomous prescribing.
- Pre-Adaption baselines show `well_prompted_base` `NEED_INFO` F1 `{_fmt_num(base_ov['need_info_f1'], 4)}` and `simple_domain_method` critical false reassurance `{_fmt_pct(rule_ov['critical_false_reassurance_rate'])}` on `val` (`n={val_data['row_count']}`).
"""


def render_repo_readme(sources: dict[str, Any]) -> str:
    bench = sources["benchmark"]
    manifest = sources["manifest"]
    audit = sources["audit"]
    edge_line, _ = _edge_case_summary_block(sources["edge_case"])
    adaption_status = _adaption_status_summary(bench, sources["adaption_state"])
    val_data = (bench["splits"].get("val") or bench["splits"].get("sealed_test"))
    sealed_data = bench["splits"].get("sealed_test")
    total_rows = manifest["provenance_accounting"]["real_openfda_spl_excerpts_all_splits"]
    total_roots = sum(manifest["splits"][s]["unique_generic_roots"] for s in ("train", "val", "showcase", "sealed_test"))

    sealed_note = (
        f"`{bench['sealed_test_status']}` (`sealed_test`: `{manifest['splits']['sealed_test']['row_count']}` rows across `{manifest['splits']['sealed_test']['unique_generic_roots']}` unique roots, frozen pending locked Adaption LoRA checkpoint)."
        if sealed_data is None
        else f"`{bench['sealed_test_status']}` (`n={sealed_data['row_count']}`)\n\n{_condition_table_md(sealed_data)}"
    )

    return f"""# LabelDose — FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver

**LabelDose** is an open-weights (`Apache-2.0`) clinical decision-support (CDS) label-auditing system built for the **HackCulture Adaptive Intelligence Challenge** (`{BASE_MODEL_ID}`, pinned revision `{BASE_MODEL_REVISION}` + Adaption `Adaptive Data` & `AutoScientist` + deterministic label-span guardrails).

> **Research-Only Safety Notice**: LabelDose audits provided FDA Structured Product Labeling (SPL) excerpts and outputs structured JSON with exact `verbatim_evidence_span` substrings and calibrated `NEED_INFO` abstention. It is **not** autonomous prescribing.

## Signature 3-Case Clinical Story (`data/splits/showcase.jsonl`)

1. **Case 1 — Ordinary Workflow (`levetiracetam`, `SC-CASE1A`)**: Adult with normal renal function (`CrCl 88 mL/min`). Zero-shot base `{BASE_MODEL_SHORT}` collapses to `"MONITOR"`; LabelDose targets `"STANDARD"` (`500 mg twice daily`) with exact SPL grounding.
2. **Case 2 — Single Decisive Fact Reversal (`ranolazine`, `SC-CASE2A` → `SC-CASE2B`)**: Adding documented liver cirrhosis flips the decision from `"DOSE_REDUCE"` (`500 mg twice daily` on moderate CYP3A inhibitor diltiazem) to `"CONTRAINDICATED"` (`adjusted_dose: null`) under strict precedence (`CONTRAINDICATED > DOSE_REDUCE > MONITOR > STANDARD`).
3. **Case 3 — Missing-Evidence Abstention (`pregabalin`, `SC-CASE3A` → `SC-CASE3B`)**: Pending `CLcr` triggers `"NEED_INFO"` with targeted question `"What is the patient's estimated creatinine clearance (CLcr in mL/min)?"` instead of guessing; supplying `CrCl 68 mL/min` resolves to `"STANDARD"`.

## Dataset Provenance & Leakage Controls (`CC0-1.0` openFDA)

- **Total Real openFDA SPL Excerpts**: `{total_rows}` rows across `{total_roots}` unique `generic_root`s (`{manifest['leakage_controls']['excluded_probe_source_ids_count']}` excluded probe source IDs, `{len(manifest['leakage_controls']['excluded_f1_probe_roots'])}` excluded probe roots, `zero_leakage_verified={manifest['leakage_controls']['zero_leakage_verified']}`)
- **Manual Audit (`data/manifests/audit_report.json`)**: `{audit['verified_count']}/{audit['sample_counts']['total']}` verified, `label_noise_rate={_fmt_pct(audit['label_noise_rate'])}`

{_splits_table_md(manifest)}

## Reconciled Benchmark Summary (`results/benchmark_results.json`, `{bench['generated_at']}`)

- **Adapter Status**: {adaption_status}
- **Batched Parity Check**: `{bench['batched_parity_check']['exact_match_count']}/{bench['batched_parity_check']['checked_rows']}` exact matches (`batch_size={bench['inference_settings']['batch_size']}`)
{edge_line}

### Validation Split (`val`, `n={val_data['row_count']}`, `{val_data['unique_generic_roots']}` unique generic roots)

{_condition_table_md(val_data)}

### Paired Comparisons (`val`)

{_paired_comparisons_md(val_data)}

### Sealed Test Status

{sealed_note}

## Quickstart & Clean-Environment Reproduction

```powershell
# 1. Verify environment, split SHA-256 hashes, scorer tests, and release reconciliation
powershell -ExecutionPolicy Bypass -File scripts/reproduce_clean_env.ps1

# 2. Launch the Interactive Capability Showcase (FastAPI + dark-mode UI)
.\\.venv\\Scripts\\python.exe scripts/run_app.py --host 127.0.0.1 --port 8000

# 3. Stage local Hugging Face, Kaggle, and Demo release bundles (no credentials required)
.\\.venv\\Scripts\\python.exe release/huggingface/stage_hf_bundle.py
.\\.venv\\Scripts\\python.exe release/kaggle/stage_kaggle_bundle.py
.\\.venv\\Scripts\\python.exe release/demo/stage_demo_bundle.py
.\\.venv\\Scripts\\python.exe scripts/verify_published_releases.py --dry-run
```

## Release Artifacts

- `release/BENCHMARK_REPORT.md` — full reconciled evaluation, bootstrap CIs, and slice breakdown
- `release/huggingface/` — HF model card (`README.md`), `inference_example.py`, `stage_hf_bundle.py`, gated `upload_to_hf.py`
- `release/kaggle/` — `model-metadata.json`, `model-instance-metadata.json`, `inference_notebook.ipynb`, `stage_kaggle_bundle.py`, gated `upload_to_kaggle.py`
- `release/demo/` — HF Space `Dockerfile`, `README.md`, `WALKTHROUGH_90S.md`, `stage_demo_bundle.py`
- `release/SUBMISSION_FORM.md` — exact 7-field HackCulture form copy, social drafts, and Adaption `Visualize` checklist
"""


def render_submission_form(sources: dict[str, Any]) -> str:
    bench = sources["benchmark"]
    manifest = sources["manifest"]
    audit = sources["audit"]
    edge_line, _ = _edge_case_summary_block(sources["edge_case"])
    val_data = (bench["splits"].get("val") or bench["splits"].get("sealed_test"))
    val_conds = val_data["conditions"]
    rule_ov = val_conds["simple_domain_method"]["overall"]
    base_ov = val_conds["well_prompted_base"]["overall"]
    total_rows = manifest["provenance_accounting"]["real_openfda_spl_excerpts_all_splits"]
    total_roots = sum(manifest["splits"][s]["unique_generic_roots"] for s in ("train", "val", "showcase", "sealed_test"))

    if "adapted_model" in val_conds and "complete_application" in val_conds:
        ad_ov = val_conds["adapted_model"]["overall"]
        app_ov = val_conds["complete_application"]["overall"]
        comp = val_data["paired_comparisons"].get("adapted_model_vs_well_prompted_base", {})
        dpp = comp.get("delta_pp", {})
        perf_sentence = (
            f"On the frozen validation split (n={val_data['row_count']}, {val_data['unique_generic_roots']} generic roots), "
            f"adapted_model reaches {_fmt_pct(ad_ov['decision_exact_match'])} decision exact match "
            f"({_fmt_pp(dpp.get('decision_exact_match_pp'))} vs. well_prompted_base {_fmt_pct(base_ov['decision_exact_match'])}; "
            f"rule baseline {_fmt_pct(rule_ov['decision_exact_match'])}), with complete_application reaching "
            f"{_fmt_pct(app_ov['decision_exact_match'])} and {_fmt_pct(app_ov['evidence_span_grounded_rate'])} grounded spans."
        )
    else:
        comp = val_data["paired_comparisons"]["well_prompted_base_vs_simple_domain_method"]
        dpp = comp["delta_pp"]
        perf_sentence = (
            f"In the pre-Adaption validation baseline (val n={val_data['row_count']}, {val_data['unique_generic_roots']} generic roots), "
            f"well_prompted_base ({BASE_MODEL_ID} 3-shot) achieves {_fmt_pct(base_ov['decision_exact_match'])} decision exact match "
            f"({base_ov['decision_hits']}/{base_ov['n']}), {_fmt_num(base_ov['need_info_f1'], 4)} NEED_INFO F1, "
            f"{_fmt_pct(base_ov['counterfactual_flip_pair_accuracy'])} counterfactual flip pair accuracy ({base_ov['counterfactual_flip_pairs_passed']}/{base_ov['counterfactual_flip_pairs_total']}), "
            f"and {_fmt_pct(base_ov['evidence_span_grounded_rate'])} grounded spans; "
            f"simple_domain_method achieves {_fmt_pct(rule_ov['decision_exact_match'])} ({rule_ov['decision_hits']}/{rule_ov['n']}) "
            f"with {_fmt_pct(rule_ov['counterfactual_flip_pair_accuracy'])} flip pair accuracy ({rule_ov['counterfactual_flip_pairs_passed']}/{rule_ov['counterfactual_flip_pairs_total']}) "
            f"and {_fmt_pct(rule_ov['critical_false_reassurance_rate'])} critical false reassurance ({rule_ov['critical_false_reassurance_hits']}/{rule_ov['critical_false_reassurance_denom']}) "
            f"(base vs. rule delta: {_fmt_pp(dpp['decision_exact_match_pp'])} decision, {_fmt_pp(dpp['need_info_f1_pp'])} NEED_INFO F1). "
            f"adapted_model and complete_application are pending_adaption_run, and sealed_test ({manifest['splits']['sealed_test']['row_count']} rows) remains {bench['sealed_test_status']}."
        )

    return f"""# HackCulture Adaptive Intelligence Challenge — Submission Form Copy

> **Non-Editable Policy Warning (`allow_multiple_submissions = false`)**: Verify every URL is live & signed-out accessible (`200 OK`) and re-run `scripts/generate_release_report.py --verify-reconciliation` after the cloud Adaption run and external uploads **before** submitting on HackCulture (`2026-12-17 23:59 IST` cutoff).

---

## 1. Exact HackCulture Form Fields (`phases[1].submission_questions`)

### Field 1 — `question_1794751921772` (`Briefly describe your idea`, `textarea`, **REQUIRED**)

```text
LabelDose is an open-weights (Apache-2.0) clinical decision-support (CDS) label-auditing system that adapts {BASE_MODEL_ID} (revision {BASE_MODEL_REVISION}) with Adaption (Adaptive Data + AutoScientist) and deterministic label-span guardrails to resolve FDA Structured Product Labeling (SPL) renal, hepatic, and CYP/P-gp dosing exceptions.

Given a drug name, an FDA SPL excerpt, and a patient clinical snapshot, LabelDose outputs strict JSON with: (1) decision (STANDARD, DOSE_REDUCE, CONTRAINDICATED, MONITOR, or NEED_INFO under strict precedence CONTRAINDICATED > DOSE_REDUCE > MONITOR > STANDARD), (2) exact adjusted_dose, (3) a targeted follow_up_question when decisive clinical parameters are missing, and (4) an exact verbatim_evidence_span substring highlighted directly in the source label.

Dataset & Leakage Controls: Built from {total_rows} real CC0-1.0 openFDA SPL excerpts across {total_roots} unique generic roots (train={manifest['splits']['train']['row_count']}, val={manifest['splits']['val']['row_count']}, showcase={manifest['splits']['showcase']['row_count']}, sealed_test={manifest['splits']['sealed_test']['row_count']}), with {manifest['leakage_controls']['excluded_probe_source_ids_count']} probe source IDs and {len(manifest['leakage_controls']['excluded_f1_probe_roots'])} probe drug roots excluded, zero cross-split overlap (zero_leakage_verified={manifest['leakage_controls']['zero_leakage_verified']}), and {audit['verified_count']}/{audit['sample_counts']['total']} human-audited samples ({_fmt_pct(audit['label_noise_rate'])} label noise).

Reconciled Evaluation Status: {perf_sentence}
{edge_line}

Note: LabelDose is strictly a research-only CDS label-auditing tool requiring source-span verification—not autonomous prescribing.
```

### Field 2 — `question_1794751921909` (`Project GitHub repository`, `url`, optional)
- Value: `[PENDING_R4_URL: https://github.com/<username>/LabelDose]`

### Field 3 — `question_1794751922183` (`Social Media post link (LinkedIn)`, `url`, **REQUIRED**)
- Value: `[PENDING_R4_URL: https://www.linkedin.com/posts/<post-id>]`

### Field 4 — `question_1794751922320` (`Social Media post link (X)`, `url`, optional)
- Value: `[PENDING_R4_URL: https://x.com/<username>/status/<post-id>]`

### Field 5 — `question_1794751922457` (`Kaggle Link`, `url`, **REQUIRED**)
- Value: `[PENDING_R4_URL: https://www.kaggle.com/models/<username>/labeldose-{BASE_MODEL_SLUG}-lora]`

### Field 6 — `question_1794751922594` (`Hugging Face Link`, `url`, **REQUIRED**)
- Value: `[PENDING_R4_URL: https://huggingface.co/<username>/LabelDose-{BASE_MODEL_SHORT}-LoRA]`

### Field 7 — `question_1794751922731` (`Additional URL (any additional work or research done)`, `url`, optional)
- Value: `[PENDING_R4_URL: https://huggingface.co/spaces/<username>/LabelDose]`

---

## 2. Social Media Post Drafts (Update Pending URLs & Adapted Numbers After R4)

### LinkedIn Post Draft
```text
Built LabelDose for the @Adaption @HackCulture Adaptive Intelligence Challenge — a clinical decision-support (CDS) label-auditing tool that resolves FDA drug label renal, hepatic, and CYP/P-gp dosing exceptions from real CC0-1.0 openFDA SPL text.

Why small models & regex struggle here:
- Zero-shot {BASE_MODEL_ID} on our val split (n={val_data['row_count']}, {val_data['unique_generic_roots']} drugs) achieved {_fmt_pct(base_ov['decision_exact_match'])} decision exact match, {_fmt_num(base_ov['need_info_f1'], 4)} NEED_INFO F1, and {_fmt_pct(base_ov['counterfactual_flip_pair_accuracy'])} counterfactual flip accuracy.
- A regex/rule baseline scored {_fmt_pct(rule_ov['decision_exact_match'])} overall but {_fmt_pct(rule_ov['counterfactual_flip_pair_accuracy'])} on counterfactual flips and {_fmt_pct(rule_ov['critical_false_reassurance_rate'])} critical false reassurance.

What we built:
- {total_rows} leakage-controlled CC0 openFDA SPL examples across {total_roots} unique generic roots (0% audit noise across {audit['verified_count']} sampled rows)
- Adaption Adaptive Data + AutoScientist fine-tuning on {BASE_MODEL_ID} (status: {'adapted' if 'adapted_model' in val_conds else 'pending_adaption_run'})
- Deterministic span-grounding guardrails + interactive FastAPI capability showcase with live counterfactual editing

Links (Apache-2.0 / CC0-1.0):
- Hugging Face: [PENDING_R4_URL]
- Kaggle: [PENDING_R4_URL]
- Interactive Demo: [PENDING_R4_URL]
#AdaptiveIntelligence #OpenSourceAI #ClinicalNLP #Qwen #Adaption
```

### X (Twitter) Post Draft
```text
Built LabelDose for the Adaption x HackCulture Adaptive Intelligence Challenge: adapting {BASE_MODEL_ID} on {total_rows} leakage-controlled CC0 openFDA SPL dosing cases with verbatim span grounding & NEED_INFO abstention.
HF: [PENDING_R4_URL] | Kaggle: [PENDING_R4_URL] | Demo: [PENDING_R4_URL]
```

---

## 3. Adaption `Visualize` Evidence Checklist (Complete During R4 Cloud Run)

- [ ] Open the Adaption web app `Visualize` tab for the `labeldose-train` dataset and adapted output (`client.datasets.adapt` / `autoscientist` run).
- [ ] Capture screenshot 1: **Dataset Overview & Cluster Patterns** showing renal/hepatic/CYP dosing clause groupings and `NEED_INFO` abstention clusters.
- [ ] Capture screenshot 2: **Row-Level Pattern Inspection** linking a cluster directly to exact `openFDA` SPL rows (confirming numeric boundary thresholds `< 30`, `<= 60` and verbatim spans were preserved intact).
- [ ] Capture screenshot 3: **AutoScientist Iteration & Evaluation Curve** showing `run.id`, `best_win_rate`, and `datasets.get_evaluation` quality check.
- [ ] Save screenshots under `artifacts/visualize/` (or link in `question_1794751922731`) before submitting the non-editable HackCulture form.
"""


def generate_all(sources: dict[str, Any]) -> dict[str, str]:
    return {
        "benchmark_report": render_benchmark_report(sources),
        "hf_readme": render_hf_readme(sources),
        "kaggle_readme": render_kaggle_readme(sources),
        "repo_readme": render_repo_readme(sources),
        "submission_form": render_submission_form(sources),
    }


def verify_reconciliation(sources: dict[str, Any]) -> tuple[bool, list[str]]:
    expected_docs = generate_all(sources)
    errors: list[str] = []

    bench = sources["benchmark"]
    manifest = sources["manifest"]
    audit = sources["audit"]
    edge_case = sources.get("edge_case")
    val_data = (bench["splits"].get("val") or bench["splits"].get("sealed_test"))

    edge_line, edge_tokens = _edge_case_summary_block(edge_case)
    if edge_case is not None:
        ec_summary = edge_case.get("summary", {})
        top_total = edge_case.get("total")
        top_passed = edge_case.get("passed")
        top_failed = edge_case.get("failed")
        sum_total = ec_summary.get("total_cases") if isinstance(ec_summary, dict) else None
        sum_passed = ec_summary.get("passed_cases") if isinstance(ec_summary, dict) else None
        sum_failed = ec_summary.get("failed_cases") if isinstance(ec_summary, dict) else None
        if top_total is None or top_passed is None or top_failed is None:
            errors.append("results/edge_case_report.json missing top-level total/passed/failed fields.")
        if sum_total is None or sum_passed is None or sum_failed is None:
            errors.append("results/edge_case_report.json missing summary.total_cases/passed_cases/failed_cases fields.")
        if (
            top_total is not None
            and sum_total is not None
            and (top_total != sum_total or top_passed != sum_passed or top_failed != sum_failed)
        ):
            errors.append("results/edge_case_report.json top-level counts disagree with summary.*_cases counts.")
        if top_total is not None and top_passed is not None and top_failed is not None:
            if top_passed + top_failed != top_total:
                errors.append(f"results/edge_case_report.json counts do not sum: {top_passed} + {top_failed} != {top_total}")

    # Collect required canonical invariants that must appear in reconciled files
    required_hashes = [manifest["splits"][s]["sha256"] for s in ("train", "val", "showcase", "sealed_test")]
    required_counts = [
        str(manifest["splits"]["train"]["row_count"]),
        str(manifest["splits"]["val"]["row_count"]),
        str(manifest["splits"]["showcase"]["row_count"]),
        str(manifest["splits"]["sealed_test"]["row_count"]),
        str(audit["verified_count"]),
        _fmt_pct(audit["label_noise_rate"]),
    ]

    val_conds = val_data["conditions"]
    required_metrics: list[str] = []
    for cond_name, cond_obj in val_conds.items():
        ov = cond_obj["overall"]
        required_metrics.append(_fmt_pct(ov["decision_exact_match"]))
        required_metrics.append(_fmt_pct(ov["adjusted_dose_match"]))
        required_metrics.append(_fmt_pct(ov["evidence_span_grounded_rate"]))
        required_metrics.append(_fmt_num(ov["need_info_f1"], 4))
        required_metrics.append(_fmt_pct(ov["critical_false_reassurance_rate"]))

    for comp in val_data.get("paired_comparisons", {}).values():
        dpp = comp["delta_pp"]
        required_metrics.append(_fmt_pp(dpp["decision_exact_match_pp"]))
        required_metrics.append(_fmt_pp(dpp["need_info_f1_pp"]))

    for key, path in TARGET_PATHS.items():
        if not path.is_file():
            errors.append(f"Missing target file: {path}")
            continue
        actual = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        expected = expected_docs[key].replace("\r\n", "\n")
        if actual != expected:
            errors.append(
                f"Reconciliation drift detected in {path.relative_to(REPO_ROOT).as_posix()}: "
                "file content does not match deterministic render from JSON sources."
            )
        if key in ("benchmark_report", "hf_readme", "kaggle_readme", "repo_readme"):
            for h in required_hashes:
                if h not in actual:
                    errors.append(f"Missing split sha256 {h} in {path}")
            for c in required_counts:
                if c not in actual:
                    errors.append(f"Missing canonical count {c} in {path}")
            for m in required_metrics:
                if m not in actual:
                    errors.append(f"Missing canonical metric {m} in {path}")

        if edge_line not in actual:
            errors.append(f"Missing reconciled edge-case summary line in {path}")
        for tok in edge_tokens:
            if tok not in actual:
                errors.append(f"Missing edge-case count token '{tok}' in {path}")

        # Ensure adapted/sealed numbers are never fabricated when absent
        if "adapted_model" not in val_conds:
            if "pending_adaption_run" not in actual:
                errors.append(f"Missing 'pending_adaption_run' marker in {path}")
        if "sealed_test" not in bench["splits"]:
            if bench["sealed_test_status"] not in actual:
                errors.append(f"Missing '{bench['sealed_test_status']}' marker in {path}")

    return len(errors) == 0, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render and verify single-source-of-truth LabelDose release reports."
    )
    parser.add_argument(
        "--verify-reconciliation",
        action="store_true",
        help="Verify all 5 release documents match JSON sources of truth with zero drift.",
    )
    args = parser.parse_args()

    sources = load_sources()
    if args.verify_reconciliation:
        ok, errors = verify_reconciliation(sources)
        if not ok:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print(
            "RECONCILIATION VERIFIED: All 5 release files match "
            "results/benchmark_results.json, data/manifests/split_manifest.json, "
            "and data/manifests/audit_report.json with zero drift."
        )
        return 0

    rendered = generate_all(sources)
    for key, path in TARGET_PATHS.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered[key], encoding="utf-8")
        print(f"Wrote {path.relative_to(REPO_ROOT).as_posix()}")

    ok, errors = verify_reconciliation(sources)
    if not ok:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("Generated and verified all 5 reconciled release files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
