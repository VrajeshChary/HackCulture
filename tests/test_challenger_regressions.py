"""Regression tests for bugs discovered during Gate 2 empirical challenger probes."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from labeldose.guardrails import find_span_offsets
from labeldose.scorer import score_predictions, score_row

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_scorer_missing_param_recognizes_gfr_for_sealed_test_st191() -> None:
    """Gold row ST-191 asks for 'GFR (mL/min)'; scorer must count it as targeted NEED_INFO."""
    sealed_path = REPO_ROOT / "data" / "splits" / "sealed_test.jsonl"
    rows = [json.loads(line) for line in sealed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    st_191 = next(r for r in rows if r["id"] == "ST-191")

    scored = score_row(st_191, raw_text=json.dumps(st_191["expected"]))
    assert scored["need_info_gold_pos"] is True
    assert scored["need_info_pred_pos"] is True, (
        f"Gold NEED_INFO question {st_191['expected']['follow_up_question']!r} "
        "was not recognized by MISSING_PARAM_PATTERN"
    )


def test_val_split_pairs_complete_and_oracle_flip_accuracy_is_one() -> None:
    """Every pair_id in val.jsonl must have >=2 members so oracle flip pair accuracy is 1.0."""
    val_path = REPO_ROOT / "data" / "splits" / "val.jsonl"
    rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    pairs: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row.get("pair_id"):
            pairs[row["pair_id"]].append(row["id"])
    singletons = {pid: ids for pid, ids in pairs.items() if len(ids) < 2}
    assert not singletons, f"Found {len(singletons)} orphan singleton pair_ids in val.jsonl: {list(singletons.items())[:5]}"

    oracle_preds = [{"raw_text": json.dumps(row["expected"])} for row in rows]
    report = score_predictions(rows, oracle_preds, n_bootstrap=0)
    assert report["overall"]["counterfactual_flip_pair_accuracy"] == 1.0


def test_find_span_offsets_unicode_casefold_expansion() -> None:
    """Case-insensitive span lookup must return exact original-string slice offsets after length-changing lowercase."""
    span = "Contraindicated in patients with CrCl < 30 mL/min."
    spl_excerpt = f"\u0130stanbul clinic note: {span}"
    start, end = find_span_offsets(span.lower(), spl_excerpt)
    assert start is not None and end is not None
    assert spl_excerpt[start:end] == span
