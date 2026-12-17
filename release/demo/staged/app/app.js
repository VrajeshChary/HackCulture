/* LabelDose Interactive Showcase Frontend */
(() => {
  "use strict";

  const CUSTOM_TEMPLATE = {
    id: "CUSTOM-INPUT",
    story_step: "Custom SPL",
    drug_name: "ranolazine",
    patient_snapshot:
      "64-year-old male with chronic angina; CrCl 68 mL/min; no liver cirrhosis; taking clarithromycin 500 mg twice daily (strong CYP3A4 inhibitor).",
    spl_excerpt:
      "2.1 Dosing Information: Initiate ranolazine extended-release tablet dosing at 500 mg twice daily and increase to 1000 mg twice daily as needed. Limit the maximum dose to 500 mg twice daily in patients on moderate CYP3A inhibitors such as diltiazem, verapamil, and erythromycin. 4 CONTRAINDICATIONS: Ranolazine is contraindicated in patients taking strong CYP3A inhibitors (such as ketoconazole, itraconazole, clarithromycin) or in patients with liver cirrhosis. 8.7 Renal Impairment: Monitor renal function periodically in patients with moderate to severe renal impairment.",
    expected: null,
  };

  const state = {
    health: null,
    showcase: null,
    benchmark: null,
    itemsById: new Map(),
    activeCaseKey: "case1",
    activeItemId: "SC-CASE1A",
    activeSpanSource: "adapted",
    lastResponse: null,
    requestSeq: 0,
    activeRequestId: null,
    abortController: null,
    debounceTimer: null,
  };

  const els = {
    provenancePill: document.getElementById("provenance-pill"),
    provenanceLabel: document.getElementById("provenance-label"),
    checkpointPill: document.getElementById("checkpoint-pill"),
    disclaimerText: document.getElementById("disclaimer-text"),

    storyPills: Array.from(document.querySelectorAll(".story-pill[data-case]")),
    btnReset: document.getElementById("btn-reset"),
    modeSelect: document.getElementById("mode-select"),
    showcaseSelect: document.getElementById("showcase-item-select"),
    storySummary: document.getElementById("story-summary"),
    variantPills: document.getElementById("variant-pills"),
    activeCaseBadge: document.getElementById("active-case-badge"),

    factRenalInput: document.getElementById("fact-renal-input"),
    applyRenalBtn: document.getElementById("apply-renal-btn"),
    factComedSelect: document.getElementById("fact-comed-select"),
    factHepaticSelect: document.getElementById("fact-hepatic-select"),
    clearLabBtn: document.getElementById("clear-lab-btn"),

    analyzeForm: document.getElementById("analyze-form"),
    drugInput: document.getElementById("drug-name-input"),
    patientInput: document.getElementById("patient-snapshot-input"),
    splInput: document.getElementById("spl-excerpt-input"),
    drugCount: document.getElementById("drug-count"),
    patientCount: document.getElementById("patient-count"),
    splCount: document.getElementById("spl-count"),
    compareBaseCheckbox: document.getElementById("compare-base-checkbox"),
    analyzeBtn: document.getElementById("analyze-btn"),
    errorBanner: document.getElementById("error-banner"),

    decisionChangedBadge: document.getElementById("decision-changed-badge"),
    copyOutputBtn: document.getElementById("copy-output-btn"),
    impactSummary: document.getElementById("impact-summary"),
    goldRow: document.getElementById("gold-reference-row"),
    goldDecisionPill: document.getElementById("gold-decision-pill"),
    goldDoseText: document.getElementById("gold-dose-text"),

    spanTabs: Array.from(document.querySelectorAll(".span-tab")),
    spanStatusPill: document.getElementById("span-status-pill"),
    spanOffsetPill: document.getElementById("span-offset-pill"),
    selectedSpanQuote: document.getElementById("selected-span-quote"),
    highlightedSplContainer: document.getElementById("highlighted-spl-container"),

    benchmarkSubtitle: document.getElementById("benchmark-subtitle"),
    sealedStatusPill: document.getElementById("sealed-status-pill"),
    benchmarkTbody: document.getElementById("benchmark-tbody"),
    pairedBox: document.getElementById("paired-comparisons-box"),
    limitationsList: document.getElementById("limitations-list"),
    edgeCaseSummary: document.getElementById("edge-case-summary"),
    footerRequestId: document.getElementById("footer-request-id"),
  };

  function updateCharCounters() {
    els.drugCount.textContent = `${els.drugInput.value.length} / 200`;
    els.patientCount.textContent = `${els.patientInput.value.length} / 2000`;
    els.splCount.textContent = `${els.splInput.value.length} / 8000`;
  }

  function showError(msg) {
    if (!msg) {
      els.errorBanner.textContent = "";
      els.errorBanner.classList.add("hidden");
      return;
    }
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  }

  function setDecisionPill(el, decision) {
    const valid = ["STANDARD", "DOSE_REDUCE", "CONTRAINDICATED", "MONITOR", "NEED_INFO"];
    el.className = "decision-pill";
    if (decision && valid.includes(decision)) {
      el.classList.add(`decision-${decision}`);
      el.textContent = decision;
    } else {
      el.textContent = decision || "—";
    }
  }

  function renderFlags(container, resp) {
    container.innerHTML = "";
    if (!resp) {
      return;
    }
    const groundedChip = document.createElement("span");
    groundedChip.className = resp.evidence_grounded
      ? "flag-chip flag-chip-ok"
      : "flag-chip flag-chip-warn";
    groundedChip.textContent = resp.evidence_grounded ? "span_grounded" : "span_ungrounded";
    container.appendChild(groundedChip);

    const flags = Array.isArray(resp.guardrail_flags) ? resp.guardrail_flags : [];
    for (const fl of flags) {
      const chip = document.createElement("span");
      chip.className = "flag-chip flag-chip-warn";
      chip.textContent = fl;
      container.appendChild(chip);
    }
  }

  function renderCard(prefix, resp) {
    const pill = document.getElementById(`${prefix}-decision-pill`);
    const dose = document.getElementById(`${prefix}-dose`);
    const followupBlock = document.getElementById(`${prefix}-followup-block`);
    const followup = document.getElementById(`${prefix}-followup`);
    const flags = document.getElementById(`${prefix}-flags`);
    const modeTag = document.getElementById(`${prefix}-mode-tag`);
    const latency = document.getElementById(`${prefix}-latency`);

    if (!resp) {
      setDecisionPill(pill, "N/A");
      dose.textContent = "Not evaluated (compare disabled or offline)";
      followupBlock.classList.add("hidden");
      flags.innerHTML = "";
      modeTag.textContent = "unavailable";
      latency.textContent = "— ms";
      return;
    }

    setDecisionPill(pill, resp.decision);
    dose.textContent = resp.adjusted_dose || "None (no dosing regimen recommended)";

    if (resp.follow_up_question) {
      followup.textContent = resp.follow_up_question;
      followupBlock.classList.remove("hidden");
    } else {
      followup.textContent = "";
      followupBlock.classList.add("hidden");
    }

    renderFlags(flags, resp);
    modeTag.textContent = `${resp.inference_mode} · ${resp.checkpoint_version}`;
    latency.textContent = `${Number(resp.latency_ms || 0).toFixed(1)} ms`;
  }

  function updateProvenanceHeader(adaptedResp) {
    els.provenancePill.className = "provenance-pill";
    if (!adaptedResp) {
      const liveReady = state.health && state.health.live_adapted_available;
      if (liveReady) {
        els.provenancePill.classList.add("provenance-live");
        els.provenanceLabel.textContent = "LIVE INFERENCE READY";
      } else {
        els.provenancePill.classList.add("provenance-replay");
        els.provenanceLabel.textContent = "SAVED REPLAY";
      }
      if (state.health) {
        els.checkpointPill.textContent = state.health.checkpoint_version;
      }
      return;
    }

    if (adaptedResp.inference_mode === "live_adapted" || adaptedResp.inference_mode === "live_base") {
      els.provenancePill.classList.add("provenance-live");
      els.provenanceLabel.textContent = "LIVE INFERENCE";
    } else if (adaptedResp.inference_mode === "saved_replay") {
      els.provenancePill.classList.add("provenance-replay");
      els.provenanceLabel.textContent = "SAVED REPLAY";
    } else {
      els.provenancePill.classList.add("provenance-fallback");
      els.provenanceLabel.textContent = "RULE BASELINE FALLBACK";
    }
    els.checkpointPill.textContent = adaptedResp.checkpoint_version;
  }

  function renderEvidenceInspector() {
    const splText = els.splInput.value || "";
    const resp = state.lastResponse;
    let sourceObj = null;
    if (resp) {
      if (state.activeSpanSource === "adapted") sourceObj = resp.adapted;
      else if (state.activeSpanSource === "base") sourceObj = resp.base;
      else if (state.activeSpanSource === "rule_baseline") sourceObj = resp.rule_baseline;
    }

    els.highlightedSplContainer.textContent = "";
    if (!sourceObj) {
      els.spanStatusPill.textContent = "Grounded: —";
      els.spanOffsetPill.textContent = "Offsets: —";
      els.selectedSpanQuote.textContent = "No output selected for this condition.";
      els.highlightedSplContainer.textContent = splText;
      return;
    }

    const span = sourceObj.verbatim_evidence_span || "";
    let start = typeof sourceObj.span_start === "number" ? sourceObj.span_start : null;
    let end = typeof sourceObj.span_end === "number" ? sourceObj.span_end : null;

    if ((start === null || end === null || end <= start || end > splText.length) && span) {
      const idx = splText.indexOf(span);
      if (idx !== -1) {
        start = idx;
        end = idx + span.length;
      }
    }

    els.spanStatusPill.textContent = sourceObj.evidence_grounded
      ? "Grounded: VERIFIED"
      : "Grounded: UNGROUNDED";
    els.spanOffsetPill.textContent =
      start !== null && end !== null ? `Offsets: [${start}:${end}]` : "Offsets: unmapped";
    els.selectedSpanQuote.textContent = span || "—";

    if (start !== null && end !== null && start >= 0 && end <= splText.length && start < end) {
      const before = splText.slice(0, start);
      const match = splText.slice(start, end);
      const after = splText.slice(end);
      els.highlightedSplContainer.appendChild(document.createTextNode(before));
      const mark = document.createElement("mark");
      mark.className = "evidence-mark";
      mark.textContent = match;
      els.highlightedSplContainer.appendChild(mark);
      els.highlightedSplContainer.appendChild(document.createTextNode(after));
    } else {
      els.highlightedSplContainer.textContent = splText;
    }
  }

  function renderGoldReference(item) {
    if (!item || !item.expected) {
      els.goldRow.classList.add("hidden");
      return;
    }
    setDecisionPill(els.goldDecisionPill, item.expected.decision);
    els.goldDoseText.textContent =
      item.expected.adjusted_dose ||
      item.expected.follow_up_question ||
      "Contraindicated / No dosing regimen";
    els.goldRow.classList.remove("hidden");
  }

  function syncFactControlsFromSnapshot(snapshotText) {
    const renalMatch = snapshotText.match(
      /(?:egfr|crcl|clcr|creatinine\s+clearance)\s*(?:of|is|=|:|at|returned\s+at)?\s*(\d+(?:\.\d+)?)/i
    );
    els.factRenalInput.value = renalMatch ? renalMatch[1] : "";

    const low = snapshotText.toLowerCase();
    const hasClar = /\bclarithromycin\b/.test(low) && !/\b(?:no|not|without|stopped)\s+[^.;]*clarithromycin\b/.test(low);
    const hasDilt = /\bdiltiazem\b/.test(low) && !/\b(?:no|not|without|stopped)\s+[^.;]*diltiazem\b/.test(low);
    if (hasClar) {
      els.factComedSelect.value = "clarithromycin";
    } else if (hasDilt) {
      els.factComedSelect.value = "diltiazem";
    } else {
      els.factComedSelect.value = "none";
    }

    const hasCirrhosis =
      /\b(?:documented\s+)?liver\s+cirrhosis\b|\bcirrhosis\b/.test(low) &&
      !/\bno\s+(?:liver\s+)?cirrhosis\b/.test(low);
    els.factHepaticSelect.value = hasCirrhosis ? "cirrhosis" : "normal";
  }

  function applyRenalValueEdit(newVal) {
    const trimmed = String(newVal || "").trim();
    if (!trimmed) return;
    let text = els.patientInput.value;

    const existingNumeric =
      /(?:estimated\s+)?(?:egfr|crcl|clcr|creatinine\s+clearance)\s*(?:of|is|=|:|at|returned\s+at)?\s*\d+(?:\.\d+)?(?:\s*mL\/min(?:ute)?(?:\/1\.73\s*m2)?)?/i;
    const pendingPhrase =
      /(?:outpatient\s+renal\s+panel\s+and\s+clcr\s+not\s+yet\s+resulted|baseline\s+(?:creatinine\s+clearance|crcl\/egfr)\s+(?:unavailable|pending)[^.;]*)/i;

    if (existingNumeric.test(text)) {
      text = text.replace(existingNumeric, `CrCl ${trimmed} mL/min`);
    } else if (pendingPhrase.test(text)) {
      text = text.replace(pendingPhrase, `creatinine clearance returned at ${trimmed} mL/min`);
    } else {
      text = text.replace(/[.\s]+$/, "") + `; CrCl ${trimmed} mL/min.`;
    }
    els.patientInput.value = text;
    updateCharCounters();
    scheduleAnalyze(50);
  }

  function clearDecisiveLabToMissing() {
    let text = els.patientInput.value;
    const existingNumeric =
      /(?:mildly\s+reduced\s+renal\s+function\s*\([^)]+\)|severe\s+renal\s+impairment\s+with\s+crcl\s+\d+(?:\.\d+)?\s*mL\/min|(?:normal\s+renal\s+function\s*)?\(?(?:estimated\s+)?(?:egfr|crcl|clcr|creatinine\s+clearance)\s*(?:of|is|=|:|at|returned\s+at)?\s*\d+(?:\.\d+)?[^.;)]*\)?)/i;

    if (existingNumeric.test(text)) {
      text = text.replace(existingNumeric, "baseline CrCl/eGFR pending (not yet resulted)");
    } else if (!/pending|not\s+yet\s+resulted|unavailable|missing/i.test(text)) {
      text = text.replace(/[.\s]+$/, "") + "; baseline CrCl/eGFR pending (not yet resulted).";
    }
    els.patientInput.value = text;
    els.factRenalInput.value = "";
    updateCharCounters();
    scheduleAnalyze(50);
  }

  function applyComedEdit(comedValue) {
    let text = els.patientInput.value;
    const comedPhrase =
      /(?:no\s+interacting\s+co-med(?:ication)?s|no\s+cyp(?:3a4?)?(?:\s*(?:or|\/)\s*p-?gp)?\s+inhibitors(?:\s+or\s+inducers)?|taking\s+(?:diltiazem|clarithromycin)[^.;]*)/gi;

    let replacement = "no CYP3A4 or P-gp inhibitors";
    if (comedValue === "diltiazem") {
      replacement = "taking diltiazem 180 mg daily (moderate CYP3A4 inhibitor)";
    } else if (comedValue === "clarithromycin") {
      replacement = "taking clarithromycin 500 mg twice daily (strong CYP3A4 and P-gp inhibitor)";
    }

    if (text.search(comedPhrase) !== -1) {
      text = text.replace(comedPhrase, replacement);
    } else {
      text = text.replace(/[.\s]+$/, "") + `; ${replacement}.`;
    }
    els.patientInput.value = text;
    updateCharCounters();
    scheduleAnalyze(50);
  }

  function applyHepaticEdit(hepaticValue) {
    let text = els.patientInput.value;
    const hepaticPhrase =
      /(?:no\s+(?:liver\s+)?cirrhosis(?:\s*\([^)]*\))?|documented\s+liver\s+cirrhosis(?:\s+on\s+abdominal\s+ultrasound)?|liver\s+enzymes\s+normal|hepatic\s+panel\s+unremarkable|normal\s+hepatic\s+function)/gi;

    const replacement =
      hepaticValue === "cirrhosis"
        ? "documented liver cirrhosis on abdominal ultrasound"
        : "no liver cirrhosis (normal hepatic function)";

    if (hepaticPhrase.test(text)) {
      text = text.replace(hepaticPhrase, replacement);
    } else {
      text = text.replace(/[.\s]+$/, "") + `; ${replacement}.`;
    }
    els.patientInput.value = text;
    updateCharCounters();
    scheduleAnalyze(50);
  }

  function scheduleAnalyze(delayMs = 150) {
    if (state.debounceTimer) {
      clearTimeout(state.debounceTimer);
    }
    state.debounceTimer = setTimeout(() => {
      runAnalyze();
    }, delayMs);
  }

  async function runAnalyze() {
    showError(null);
    const drugName = els.drugInput.value;
    const patientSnapshot = els.patientInput.value;
    const splExcerpt = els.splInput.value;

    if (!drugName.trim() || !patientSnapshot.trim() || !splExcerpt.trim()) {
      showError("Drug name, patient snapshot, and FDA SPL excerpt are all required.");
      return;
    }

    if (state.abortController) {
      state.abortController.abort();
    }
    const controller = new AbortController();
    state.abortController = controller;

    state.requestSeq += 1;
    const reqId = `req-${state.requestSeq}-${Date.now()}`;
    state.activeRequestId = reqId;
    els.analyzeBtn.disabled = true;
    els.analyzeBtn.textContent = "Analyzing...";

    try {
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          drug_name: drugName,
          spl_excerpt: splExcerpt,
          patient_snapshot: patientSnapshot,
          request_id: reqId,
          mode: els.modeSelect.value,
          compare_base: els.compareBaseCheckbox.checked,
        }),
      });

      const data = await resp.json();
      if (state.activeRequestId !== reqId) {
        return; // Ignore stale response
      }

      if (!resp.ok) {
        const errCode = data.error_code || `HTTP_${resp.status}`;
        showError(`${errCode}: ${data.message || "Request failed."}`);
        return;
      }

      state.lastResponse = data;
      renderCard("adapted", data.adapted);
      renderCard("base", data.base);
      renderCard("rule", data.rule_baseline);
      updateProvenanceHeader(data.adapted);

      els.impactSummary.textContent = data.impact_summary;
      if (data.decision_changed) {
        els.decisionChangedBadge.classList.remove("hidden");
      } else {
        els.decisionChangedBadge.classList.add("hidden");
      }
      els.footerRequestId.textContent = `Request ID: ${data.request_id || reqId}`;
      renderEvidenceInspector();
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      showError(`Network/API error: ${err ? err.message : String(err)}`);
    } finally {
      if (state.activeRequestId === reqId) {
        els.analyzeBtn.disabled = false;
        els.analyzeBtn.textContent = "Analyze Dosing Rules";
      }
    }
  }

  function loadItemIntoWorkbench(item) {
    if (!item) return;
    state.activeItemId = item.id;
    els.activeCaseBadge.textContent = item.id;
    els.drugInput.value = item.drug_name || "";
    els.patientInput.value = item.patient_snapshot || "";
    els.splInput.value = item.spl_excerpt || "";
    updateCharCounters();
    syncFactControlsFromSnapshot(item.patient_snapshot || "");
    renderGoldReference(item);
    els.showcaseSelect.value = state.itemsById.has(item.id) ? item.id : "";

    Array.from(els.variantPills.querySelectorAll(".variant-pill")).forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.itemId === item.id);
    });

    runAnalyze();
  }

  function selectStoryCase(caseKey) {
    state.activeCaseKey = caseKey;
    els.storyPills.forEach((p) => {
      p.classList.toggle("active", p.dataset.case === caseKey);
    });

    els.variantPills.innerHTML = "";
    if (caseKey === "custom") {
      els.storySummary.textContent =
        "Enter any FDA SPL excerpt and patient clinical snapshot, or edit the preloaded template below.";
      loadItemIntoWorkbench(CUSTOM_TEMPLATE);
      return;
    }

    const stories = (state.showcase && state.showcase.story_cases) || [];
    const story = stories.find((s) => s.case_key === caseKey);
    if (!story) return;

    els.storySummary.textContent = story.summary;
    const variantLabels = {
      "SC-CASE1A": "1A: Normal CrCl 88 (STANDARD)",
      "SC-CASE1B": "1B: Elderly CrCl 52 (MONITOR)",
      "SC-CASE2A": "2A: Diltiazem (DOSE_REDUCE)",
      "SC-CASE2B": "2B: + Cirrhosis (CONTRAINDICATED)",
      "SC-CASE2C": "2C: CrCl 26 (MONITOR)",
      "SC-CASE3A": "3A: CLcr Pending (NEED_INFO)",
      "SC-CASE3B": "3B: CLcr 68 (STANDARD)",
    };

    for (const vid of story.variant_ids) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "variant-pill";
      btn.dataset.itemId = vid;
      btn.textContent = variantLabels[vid] || vid;
      btn.addEventListener("click", () => {
        const item = state.itemsById.get(vid);
        if (item) loadItemIntoWorkbench(item);
      });
      els.variantPills.appendChild(btn);
    }

    const primary = state.itemsById.get(story.primary_id);
    if (primary) {
      loadItemIntoWorkbench(primary);
    }
  }

  function fmtPct(val) {
    if (val === null || val === undefined) return "—";
    return `${(Number(val) * 100).toFixed(1)}%`;
  }

  function renderBenchmark(bench) {
    if (!bench || !bench.available) {
      els.benchmarkSubtitle.textContent = "Benchmark report unavailable.";
      els.benchmarkTbody.innerHTML = '<tr><td colspan="8">No benchmark results found.</td></tr>';
      return;
    }

    const spName = bench.active_split;
    const sp = spName && bench.splits ? bench.splits[spName] : null;
    els.sealedStatusPill.textContent = bench.sealed_test_status || "unknown";

    if (!sp) {
      els.benchmarkSubtitle.textContent = "No split metrics present.";
      return;
    }

    els.benchmarkSubtitle.textContent = `Split: ${spName} (n=${sp.row_count}, ${sp.unique_generic_roots} unique generic drugs) · Base: ${bench.base_model_id}`;

    const condLabels = {
      simple_domain_method: "Rule Baseline (Regex)",
      well_prompted_base: "Well-Prompted Base (Qwen3.5-0.8B)",
      adapted_model: "Adapted Model (Raw LoRA)",
      complete_application: "LabelDose (Adapted + Guardrails)",
    };

    els.benchmarkTbody.innerHTML = "";
    const order = [
      "simple_domain_method",
      "well_prompted_base",
      "adapted_model",
      "complete_application",
    ];
    for (const key of order) {
      const c = sp.conditions[key];
      if (!c) continue;
      const ov = c.overall || {};
      const ci = (c.cluster_bootstrap_95ci || {}).decision_exact_match;
      const ciStr =
        ci && ci.ci_low !== null
          ? ` [${(ci.ci_low * 100).toFixed(1)}%, ${(ci.ci_high * 100).toFixed(1)}%]`
          : "";

      const tr = document.createElement("tr");
      const cells = [
        condLabels[key] || key,
        `${fmtPct(ov.decision_exact_match)}${ciStr}`,
        fmtPct(ov.adjusted_dose_match),
        fmtPct(ov.counterfactual_flip_pair_accuracy),
        fmtPct(ov.invariance_pair_accuracy),
        ov.need_info_f1 !== undefined ? Number(ov.need_info_f1).toFixed(3) : "—",
        fmtPct(ov.evidence_span_grounded_rate),
        fmtPct(ov.critical_false_reassurance_rate),
      ];
      for (const txt of cells) {
        const td = document.createElement("td");
        td.textContent = txt;
        tr.appendChild(td);
      }
      els.benchmarkTbody.appendChild(tr);
    }

    els.pairedBox.innerHTML = "";
    const paired = sp.paired_comparisons || {};
    for (const [compKey, comp] of Object.entries(paired)) {
      const div = document.createElement("div");
      div.className = "paired-row";
      const dpp = comp.delta_pp || {};
      const title = document.createElement("strong");
      title.textContent = compKey.replace(/_vs_/g, " vs ").replace(/_/g, " ");
      const stats = document.createElement("div");
      stats.textContent = `Wins: ${comp.wins} | Ties (correct/wrong): ${comp.ties_both_correct}/${comp.ties_both_wrong} | Regressions: ${comp.regressions} | Decision Δ: ${dpp.decision_exact_match_pp >= 0 ? "+" : ""}${dpp.decision_exact_match_pp} pp | Flip Pair Δ: ${dpp.counterfactual_flip_pair_accuracy_pp >= 0 ? "+" : ""}${dpp.counterfactual_flip_pair_accuracy_pp} pp`;
      div.appendChild(title);
      div.appendChild(stats);
      els.pairedBox.appendChild(div);
    }

    els.limitationsList.innerHTML = "";
    for (const lim of bench.known_limitations || []) {
      const li = document.createElement("li");
      li.textContent = lim;
      els.limitationsList.appendChild(li);
    }

    if (bench.edge_case_report) {
      const ec = bench.edge_case_report;
      const summary = ec.summary || {};
      const passed = ec.passed ?? summary.passed_cases ?? summary.passed;
      const total = ec.total ?? summary.total_cases ?? summary.total ?? summary.matrix_rows_total;
      const failed = ec.failed ?? summary.failed_cases ?? summary.failed;
      const domainTotal = summary.domain_edge_cases_total;
      const families = summary.domain_families_count;
      const pairs = summary.paired_behavior_total_pairs;
      const detailParts = [];
      if (domainTotal !== undefined && families !== undefined) {
        detailParts.push(`${domainTotal} domain cases across ${families} families`);
      }
      if (pairs !== undefined) {
        detailParts.push(`${pairs} paired checks`);
      }
      if (failed !== undefined && failed !== null) {
        detailParts.push(`${failed} failed`);
      }
      const details = detailParts.length ? ` (${detailParts.join(", ")})` : "";
      els.edgeCaseSummary.textContent = `Edge-case suite: ${passed ?? "?"} / ${total ?? "?"} matrix checks passing${details}.`;
    } else {
      els.edgeCaseSummary.textContent = "Edge-case suite report (M5): pending execution.";
    }
  }

  function wireEvents() {
    els.storyPills.forEach((pill) => {
      pill.addEventListener("click", () => selectStoryCase(pill.dataset.case));
    });

    els.btnReset.addEventListener("click", () => {
      if (state.activeCaseKey === "custom") {
        loadItemIntoWorkbench(CUSTOM_TEMPLATE);
      } else {
        const orig = state.itemsById.get(state.activeItemId);
        if (orig) loadItemIntoWorkbench(orig);
      }
    });

    els.showcaseSelect.addEventListener("change", () => {
      const id = els.showcaseSelect.value;
      const item = state.itemsById.get(id);
      if (item) {
        if (id.startsWith("SC-CASE1")) state.activeCaseKey = "case1";
        else if (id.startsWith("SC-CASE2")) state.activeCaseKey = "case2";
        else if (id.startsWith("SC-CASE3")) state.activeCaseKey = "case3";
        else state.activeCaseKey = "additional";
        els.storyPills.forEach((p) => {
          p.classList.toggle("active", p.dataset.case === state.activeCaseKey);
        });
        loadItemIntoWorkbench(item);
      }
    });

    els.modeSelect.addEventListener("change", () => runAnalyze());
    els.compareBaseCheckbox.addEventListener("change", () => runAnalyze());

    els.applyRenalBtn.addEventListener("click", () => {
      applyRenalValueEdit(els.factRenalInput.value);
    });
    els.factRenalInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        applyRenalValueEdit(els.factRenalInput.value);
      }
    });
    els.factRenalInput.addEventListener("change", () => {
      if (els.factRenalInput.value !== "") {
        applyRenalValueEdit(els.factRenalInput.value);
      }
    });

    els.clearLabBtn.addEventListener("click", clearDecisiveLabToMissing);
    els.factComedSelect.addEventListener("change", () => applyComedEdit(els.factComedSelect.value));
    els.factHepaticSelect.addEventListener("change", () => applyHepaticEdit(els.factHepaticSelect.value));

    els.drugInput.addEventListener("input", updateCharCounters);
    els.patientInput.addEventListener("input", updateCharCounters);
    els.splInput.addEventListener("input", updateCharCounters);

    els.analyzeForm.addEventListener("submit", (e) => {
      e.preventDefault();
      runAnalyze();
    });

    els.spanTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        state.activeSpanSource = tab.dataset.spanSource;
        els.spanTabs.forEach((t) => {
          const active = t === tab;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        renderEvidenceInspector();
      });
    });

    els.copyOutputBtn.addEventListener("click", async () => {
      if (!state.lastResponse) return;
      const text = JSON.stringify(state.lastResponse, null, 2);
      try {
        await navigator.clipboard.writeText(text);
        const orig = els.copyOutputBtn.textContent;
        els.copyOutputBtn.textContent = "Copied!";
        setTimeout(() => {
          els.copyOutputBtn.textContent = orig;
        }, 1400);
      } catch (_err) {
        showError("Clipboard copy blocked by browser; inspect response JSON via developer tools.");
      }
    });
  }

  async function init() {
    wireEvents();
    try {
      const [healthRes, showcaseRes, benchRes] = await Promise.all([
        fetch("/health"),
        fetch("/api/showcase"),
        fetch("/api/benchmark"),
      ]);
      state.health = await healthRes.json();
      state.showcase = await showcaseRes.json();
      state.benchmark = await benchRes.json();

      if (state.health && state.health.disclaimer) {
        els.disclaimerText.textContent = state.health.disclaimer;
      }
      updateProvenanceHeader(null);

      const items = (state.showcase && state.showcase.items) || [];
      for (const item of items) {
        state.itemsById.set(item.id, item);
        const opt = document.createElement("option");
        opt.value = item.id;
        opt.textContent = `${item.id} — ${item.drug_name} (${item.slice || item.story_step})`;
        els.showcaseSelect.appendChild(opt);
      }

      renderBenchmark(state.benchmark);
      selectStoryCase("case1");
    } catch (err) {
      showError(`Failed to initialize LabelDose showcase: ${err ? err.message : String(err)}`);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
