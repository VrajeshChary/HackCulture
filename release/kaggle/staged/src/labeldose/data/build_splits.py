"""Leakage-controlled dataset split builder for LabelDose."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

from labeldose.data.blacklist import (
    PROJECT_ROOT,
    is_blacklisted,
    load_excluded_source_ids,
    normalize_generic_root,
)
from labeldose.data.clause_extractor import extract_drug_rules, synthesize_rows_for_drug
from labeldose.data.curate_eval_splits import (
    EXTRA_EPC_GUARD_ROOTS,
    SEALED_TEST_DRUG_ROOTS,
    SHOWCASE_DRUG_ROOTS,
    UNSEEN_CLASS_SEALED_ROOTS,
    build_sealed_test_rows,
    build_showcase_rows,
)
from labeldose.schemas import DECISION_VALUES, DatasetRow

RAW_CACHE_PATH = PROJECT_ROOT / "data" / "raw" / "openfda_labels.jsonl"
SPLITS_DIR = PROJECT_ROOT / "data" / "splits"
SPLIT_SEED = 20261214


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def _row_hash(row: dict[str, Any]) -> str:
    payload = f"{_norm_text(row['spl_excerpt'])}||{_norm_text(row['patient_snapshot'])}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _load_clean_raw_records(raw_path: Path = RAW_CACHE_PATH) -> dict[str, dict[str, Any]]:
    excluded_ids = load_excluded_source_ids()
    by_root: dict[str, dict[str, Any]] = {}
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            root = normalize_generic_root(rec.get("generic_name_raw") or rec.get("generic_root", ""))
            if not root:
                continue
            if is_blacklisted(rec["source_id"], root, excluded_ids):
                continue
            rec["generic_root"] = root
            prev = by_root.get(root)
            if prev is None or int(rec.get("richness_score", 0)) > int(prev.get("richness_score", 0)):
                by_root[root] = rec
    return by_root


def build_all_splits(
    raw_path: Path = RAW_CACHE_PATH,
    splits_dir: Path = SPLITS_DIR,
    seed: int = SPLIT_SEED,
) -> dict[str, list[dict[str, Any]]]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    by_root = _load_clean_raw_records(raw_path)

    # 1. Build independent showcase & sealed_test first (non-circular truth)
    showcase_rows = build_showcase_rows(raw_path)
    sealed_test_rows = build_sealed_test_rows(raw_path)

    # Collect held-out EPC classes from unseen_drug_class drugs
    unseen_epc_classes: set[str] = set()
    for r_name in UNSEEN_CLASS_SEALED_ROOTS:
        rec = by_root.get(r_name)
        if rec:
            unseen_epc_classes.update(rec.get("pharm_class_epc") or [])

    reserved_roots = (
        SHOWCASE_DRUG_ROOTS
        | SEALED_TEST_DRUG_ROOTS
        | EXTRA_EPC_GUARD_ROOTS
        | {normalize_generic_root(x) for x in SHOWCASE_DRUG_ROOTS | SEALED_TEST_DRUG_ROOTS | EXTRA_EPC_GUARD_ROOTS}
    )

    # 2. Filter candidate pool for train/val (zero root overlap, zero unseen-EPC overlap)
    pool_rules = []
    skipped_epc = []
    for root, rec in sorted(by_root.items()):
        if root in reserved_roots:
            continue
        rec_epcs = set(rec.get("pharm_class_epc") or [])
        if rec_epcs & unseen_epc_classes:
            skipped_epc.append((root, sorted(rec_epcs & unseen_epc_classes)))
            continue
        extracted = extract_drug_rules(rec)
        if extracted is not None:
            pool_rules.append(extracted)

    # Remove any train/val drug whose spl_excerpt has token Jaccard >= 0.90 with showcase or sealed_test
    eval_excerpt_tokens = [
        _token_set(r["spl_excerpt"])
        for r in (showcase_rows + sealed_test_rows)
    ]
    clean_pool = []
    for er in pool_rules:
        t_set = _token_set(er.spl_excerpt)
        if any(_jaccard(t_set, et) >= 0.90 for et in eval_excerpt_tokens):
            continue
        clean_pool.append(er)

    # Stratified split of clean_pool into val (30 roots) and train (remaining roots)
    # Stratify by whether drug has (renal, hepatic, interaction) diversity
    rng = random.Random(seed)
    strata: dict[tuple[bool, bool, bool], list[Any]] = {}
    for er in clean_pool:
        key = (
            bool(er.renal_clauses),
            bool(er.hepatic_clauses),
            bool(er.interaction_clauses),
        )
        strata.setdefault(key, []).append(er)

    val_rules: list[Any] = []
    train_rules: list[Any] = []
    target_val_roots = 30
    total_pool = len(clean_pool)
    for key, items in sorted(strata.items()):
        items = list(items)
        rng.shuffle(items)
        n_val = max(1, round(len(items) * (target_val_roots / total_pool)))
        if len(items) == 1:
            n_val = 0
        val_rules.extend(items[:n_val])
        train_rules.extend(items[n_val:])

    # Adjust val size cleanly to ~30 roots while keeping >= 135 train roots
    if len(val_rules) > 32:
        rng.shuffle(val_rules)
        excess = val_rules[32:]
        val_rules = val_rules[:32]
        train_rules.extend(excess)
    elif len(val_rules) < 28:
        rng.shuffle(train_rules)
        needed = 28 - len(val_rules)
        val_rules.extend(train_rules[:needed])
        train_rules = train_rules[needed:]

    # Cross-split near-dup check between train and val excerpts (Jaccard < 0.90)
    val_tokens = [_token_set(er.spl_excerpt) for er in val_rules]
    final_train_rules = []
    for er in train_rules:
        t_set = _token_set(er.spl_excerpt)
        if any(_jaccard(t_set, vt) >= 0.90 for vt in val_tokens):
            continue
        final_train_rules.append(er)

    train_rows: list[dict[str, Any]] = []
    for er in final_train_rules:
        train_rows.extend(synthesize_rows_for_drug(er, split="train", seed=seed, id_prefix="TR"))

    val_rows: list[dict[str, Any]] = []
    for er in val_rules:
        val_rows.extend(synthesize_rows_for_drug(er, split="val", seed=seed + 1, id_prefix="VA"))

    # Exact hash deduplication across all splits (prioritizing showcase > sealed_test > val > train)
    seen_hashes: set[str] = set()
    for split_list in (showcase_rows, sealed_test_rows):
        for r in split_list:
            seen_hashes.add(_row_hash(r))

    def dedup_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        kept = []
        for r in rows:
            h = _row_hash(r)
            if h not in seen_hashes:
                seen_hashes.add(h)
                kept.append(r)
        pair_counts = Counter(r["pair_id"] for r in kept if r.get("pair_id"))
        incomplete = {pid for pid, cnt in pair_counts.items() if cnt < 2}
        if incomplete:
            kept = [r for r in kept if r.get("pair_id") not in incomplete]
        return kept

    val_rows = dedup_rows(val_rows)
    train_rows = dedup_rows(train_rows)

    # Deterministic order per split
    splits = {
        "train": train_rows,
        "val": val_rows,
        "showcase": showcase_rows,
        "sealed_test": sealed_test_rows,
    }

    # Explicit pair-completeness assertion across all 4 splits
    for split_name, rows in splits.items():
        pair_members: dict[str, list[str]] = {}
        for r in rows:
            pid = r.get("pair_id")
            if pid:
                pair_members.setdefault(pid, []).append(r["id"])
        singletons = {pid: ids for pid, ids in pair_members.items() if len(ids) < 2}
        if singletons:
            raise AssertionError(
                f"Split {split_name} contains {len(singletons)} singleton pair_ids: {list(singletons.items())[:5]}"
            )

    # Validate every single row via DatasetRow & write JSONL files (preserving frozen eval splits byte-identical)
    for split_name, rows in splits.items():
        validated = [DatasetRow.model_validate(r).model_dump() for r in rows]
        out_path = splits_dir / f"{split_name}.jsonl"
        if split_name in {"showcase", "sealed_test"} and out_path.exists():
            with open(out_path, "r", encoding="utf-8") as f:
                existing = [json.loads(line) for line in f if line.strip()]
            if existing == validated:
                dec_counts = Counter(r["expected"]["decision"] for r in validated)
                roots = {r["generic_root"] for r in validated}
                print(
                    f"[split] {split_name} (preserved byte-identical): rows={len(validated)}, "
                    f"unique_roots={len(roots)}, decisions={dict(dec_counts)}"
                )
                continue
        with open(out_path, "w", encoding="utf-8") as f:
            for r in validated:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        dec_counts = Counter(r["expected"]["decision"] for r in validated)
        roots = {r["generic_root"] for r in validated}
        print(
            f"[split] {split_name}: rows={len(validated)}, unique_roots={len(roots)}, "
            f"decisions={dict(dec_counts)}"
        )

    # Verify train class balance >= 12% per DecisionEnum
    n_tr = len(splits["train"])
    tr_counts = Counter(r["expected"]["decision"] for r in splits["train"])
    for d in DECISION_VALUES:
        pct = tr_counts[d] / n_tr if n_tr else 0.0
        if pct < 0.12:
            raise RuntimeError(f"Train class {d} below 12%: {tr_counts[d]}/{n_tr} ({pct:.1%})")

    if skipped_epc:
        print(f"[split] Held-out EPC guard excluded {len(skipped_epc)} train/val candidate roots: {skipped_epc[:5]}...")

    return splits


if __name__ == "__main__":
    build_all_splits()
