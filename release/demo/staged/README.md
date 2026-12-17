---
title: LabelDose
emoji: 💊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: apache-2.0
pinned: false
short_description: FDA Drug Label Renal, Hepatic & CYP Dosing Exception Resolver
---

# LabelDose — Interactive Capability Showcase

**LabelDose** adapts `Qwen/Qwen3.5-0.8B` (`revision: 2fc06364715b967f1860aea9cf38778875588b17`, `Apache-2.0`) with Adaption (`Adaptive Data` + `AutoScientist`) and deterministic label-span guardrails to resolve FDA Structured Product Labeling (SPL) renal, hepatic, and CYP/P-gp dosing exceptions.

## Judge Walkthrough & Endpoints
- `GET /health` — Live vs. Replay capability status & pinned `checkpoint_version`
- `GET /api/showcase` — Signature 3-case clinical story (`showcase.jsonl`) + saved replay fallback (`results/predictions/showcase_replay.json`)
- `GET /api/benchmark` — Reconciled benchmark metrics (`results/benchmark_results.json` & `results/edge_case_report.json`)
- `POST /api/analyze` — Side-by-side Base vs. Adapted + Guardrails comparison with `<mark>` verbatim span offsets

See `WALKTHROUGH_90S.md` for the 90-second demonstration script.

> **Research-Use Disclaimer**: Research-only clinical decision-support (CDS) label-auditing tool; not autonomous prescribing.
