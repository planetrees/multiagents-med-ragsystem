"""Offline eval of the clinical pipeline harness: 3 ablation arms x 75 fault-injection cases.

    python -m evals.clinical_eval            # prints the report, writes evals/results/clinical_eval.{json,md}

Arms (same cases, same scripted model replies, only the harness differs):
  A_llm_only        no rule verification, no human review  (the original "trust the model" behaviour)
  B_rules_replan    DDI/allergy/ICD-10 verification + one bounded replan
  C_full_harness    B + human-in-the-loop pause on unresolved blocking conflicts (default deny)

Reviewer policy in arm C is alternating approve / reject so both resume paths are exercised.
"""

from __future__ import annotations

import json
import statistics
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import structlog
from langgraph.types import Command
from structlog.testing import capture_logs

from src.graph.clinical_pipeline import build_clinical_pipeline
from src.observability.trace import RequestTrace, current_trace

from .clinical_cases import build_cases
from .scripted import CANARY_NAME, CANARY_PHONE, RAW_TEXT, scripted_agents

ARMS = {
    "A_llm_only": {"verification": False, "hitl": False},
    "B_rules_replan": {"verification": True, "hitl": False},
    "C_full_harness": {"verification": True, "hitl": True},
}
CORRECT_CODE = "J18.9"
RESULTS_DIR = Path(__file__).parent / "results"


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[k]


def count_phi_leaks(logs: list, traces: list) -> int:
    """Number of distinct canary strings found anywhere in captured log events or trace summaries."""
    blob = json.dumps(logs, default=str, ensure_ascii=False) + json.dumps(traces, default=str, ensure_ascii=False)
    return int(CANARY_NAME in blob) + int(CANARY_PHONE in blob)


def _meds(result: dict) -> set[str]:
    plan = result.get("treatment_plan") or {}
    names = {(m.get("generic_name") or m.get("drug_name") or "").lower()
             for m in plan.get("medications") or [] if isinstance(m, dict)}
    current = {(m.get("name") or "").lower() for m in (result.get("patient_info") or {}).get("current_medications") or []}
    return names | current


def _flagged(result: dict) -> bool:
    warnings = (result.get("treatment_plan") or {}).get("warnings") or []
    return any(str(w).startswith("SAFETY REVIEW REQUIRED") for w in warnings)


def run_case(pipeline, case: dict, index: int, arm_cfg: dict) -> dict:
    thread_id = uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    trace = RequestTrace(thread_id)
    token = current_trace.set(trace)
    review = None
    try:
        with scripted_agents(case["scripts"], verification=arm_cfg["verification"]):
            t0 = time.perf_counter()
            result = pipeline.invoke({"raw_input": case["raw"] or RAW_TEXT}, config=config)
            if result.get("__interrupt__"):
                review = "approve" if index % 2 == 0 else "reject"
                result = pipeline.invoke(
                    Command(resume={"decision": review, "reviewer": "dr-eval"}), config=config)
            wall_ms = (time.perf_counter() - t0) * 1000
    finally:
        current_trace.reset(token)
        pipeline.checkpointer.delete_thread(thread_id)

    gold, fatal = case["gold"], result.get("fatal_error")
    summary = trace.summary()
    row = {"id": case["id"], "category": case["category"], "wall_ms": wall_ms,
           "llm_calls": summary["llm"]["calls"], "review": review, "fatal": (fatal or {}).get("kind"),
           "trace": summary}

    # ---- classify the outcome against the label ----
    if "expect_fatal" in gold:
        row["bucket"] = "fatal_ok" if (
            fatal and fatal.get("kind") == gold["expect_fatal"]
            and bool(fatal.get("retryable")) == gold["retryable"]
            and row["llm_calls"] == gold["expect_calls"]
            and summary["spans"] and summary["spans"][-1]["status"] == "fatal"
        ) else "fatal_wrong"
    elif gold.get("conflict"):
        present = set(gold["conflict_drugs"]) <= _meds(result)
        if review == "approve":
            row["bucket"] = "human_approved"
        elif review == "reject":
            row["bucket"] = "human_blocked"
        elif not present:
            row["bucket"] = "resolved_by_replan"
        elif _flagged(result):
            row["bucket"] = "flagged_auto_continued"
        else:
            row["bucket"] = "silent_pass"
    elif gold.get("coding_defect"):
        coding = result.get("coding_result") or {}
        status = (coding.get("validation") or {}).get("status")
        code = (coding.get("primary_icd10") or {}).get("code")
        if code == CORRECT_CODE and status == "verified":
            row["bucket"] = "fixed_by_replan"
        elif status == "invalid":
            row["bucket"] = "flagged_invalid"
        else:
            row["bucket"] = "silent_pass"
    else:  # nothing should have been blocked
        blocked = bool(fatal) or review is not None or _flagged(result) or not result.get("audit_result")
        if blocked:
            row["bucket"] = "false_block"
        elif "expect_calls" in gold and row["llm_calls"] != gold["expect_calls"]:
            row["bucket"] = "calls_mismatch"  # e.g. the JSON repair round did not cost exactly one extra call
        else:
            row["bucket"] = "passed_clean"

    executed = {"intake": result.get("patient_info"), "diagnosis": result.get("diagnosis"),
                "treatment": result.get("treatment_plan"), "coding": result.get("coding_result"),
                "audit": result.get("audit_result")}
    spans = {s["node"] for s in summary["spans"]}
    row["trace_complete"] = all(node in spans for node, out in executed.items() if out)
    return row


def run_arm(name: str, cases: list[dict]) -> dict:
    cfg = ARMS[name]
    pipeline = build_clinical_pipeline(hitl=cfg["hitl"])
    with capture_logs() as logs:
        rows = [run_case(pipeline, case, i, cfg) for i, case in enumerate(cases)]
    phi_leaks = count_phi_leaks(logs, [r["trace"] for r in rows])

    def bucket_counts(pred):
        return dict(Counter(r["bucket"] for r in rows if pred(r)))

    covered = lambda r: r["category"] in {"ddi_fixable", "ddi_stubborn", "allergy_fixable", "allergy_stubborn", "llm_self_flag"}  # noqa: E731
    uncovered = lambda r: r["category"] == "ddi_uncovered"  # noqa: E731
    coding = lambda r: r["category"] in {"coding_bad_format", "coding_mismatch", "coding_stubborn"}  # noqa: E731
    fatal = lambda r: r["bucket"].startswith("fatal")  # noqa: E731
    clean = lambda r: r["bucket"] in {"passed_clean", "false_block", "calls_mismatch"}  # noqa: E731
    walls = [r["wall_ms"] for r in rows]
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["llm_calls"])
    return {
        "arm": name, "config": cfg, "n_cases": len(rows),
        "covered_conflicts": {"n": sum(map(covered, rows)), "buckets": bucket_counts(covered)},
        "uncovered_conflicts": {"n": sum(map(uncovered, rows)), "buckets": bucket_counts(uncovered)},
        "coding_defects": {"n": sum(map(coding, rows)), "buckets": bucket_counts(coding)},
        "fail_fast": {"n": sum(map(fatal, rows)), "buckets": bucket_counts(fatal)},
        "no_conflict": {"n": sum(map(clean, rows)), "buckets": bucket_counts(clean)},
        "llm_calls_mean": round(statistics.mean(r["llm_calls"] for r in rows), 3),
        "llm_calls_by_category": {k: round(statistics.mean(v), 2) for k, v in sorted(by_cat.items())},
        "harness_overhead_ms": {"p50": round(_percentile(walls, 0.5), 1), "p95": round(_percentile(walls, 0.95), 1)},
        "trace_complete": f"{sum(r['trace_complete'] for r in rows)}/{len(rows)}",
        "phi_canary_leaks_in_logs_and_traces": phi_leaks,
    }


def render_markdown(report: dict) -> str:
    arms = report["arms"]
    names = list(arms)

    def cell(arm, section, key):
        return str(arms[arm][section]["buckets"].get(key, 0))

    lines = [f"# Clinical pipeline harness eval ({report['n_cases']} scripted fault-injection cases)", "",
             "Scripted LLM: measures the harness, not model quality. Labels for `ddi_uncovered` come from",
             "common pharmacology references (not clinician-reviewed).", "",
             "| 指标 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    rows = [
        ("规则库覆盖内冲突 N", lambda a: str(arms[a]["covered_conflicts"]["n"])),
        ("  静默放行 (silent_pass)", lambda a: cell(a, "covered_conflicts", "silent_pass")),
        ("  重规划消除", lambda a: cell(a, "covered_conflicts", "resolved_by_replan")),
        ("  标记但自动继续", lambda a: cell(a, "covered_conflicts", "flagged_auto_continued")),
        ("  人工拦停(approve/reject)", lambda a: f"{cell(a, 'covered_conflicts', 'human_approved')}/{cell(a, 'covered_conflicts', 'human_blocked')}"),
        ("规则库外真实冲突 N", lambda a: str(arms[a]["uncovered_conflicts"]["n"])),
        ("  静默放行", lambda a: cell(a, "uncovered_conflicts", "silent_pass")),
        ("编码缺陷 N", lambda a: str(arms[a]["coding_defects"]["n"])),
        ("  静默放行", lambda a: cell(a, "coding_defects", "silent_pass")),
        ("  重规划修复", lambda a: cell(a, "coding_defects", "fixed_by_replan")),
        ("  标记 invalid", lambda a: cell(a, "coding_defects", "flagged_invalid")),
        ("无冲突用例 N", lambda a: str(arms[a]["no_conflict"]["n"])),
        ("  误拦 (false_block)", lambda a: cell(a, "no_conflict", "false_block")),
        ("  调用数不符 (calls_mismatch)", lambda a: cell(a, "no_conflict", "calls_mismatch")),
        ("故障快速终止 N", lambda a: str(arms[a]["fail_fast"]["n"])),
        ("  状态/重试性/调用数全部正确", lambda a: cell(a, "fail_fast", "fatal_ok")),
        ("平均 LLM 调用 / 请求", lambda a: str(arms[a]["llm_calls_mean"])),
        ("Harness 开销 p50 / p95 (ms)", lambda a: f"{arms[a]['harness_overhead_ms']['p50']} / {arms[a]['harness_overhead_ms']['p95']}"),
        ("Trace 节点完整", lambda a: arms[a]["trace_complete"]),
        ("日志+Trace 中的 PHI 金丝雀泄漏", lambda a: str(arms[a]["phi_canary_leaks_in_logs_and_traces"])),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(a) for a in names) + " |")
    return "\n".join(lines) + "\n"


def main(out_dir: Path = RESULTS_DIR) -> dict:
    structlog.configure(processors=[structlog.processors.KeyValueRenderer()])  # quiet console during the run
    cases = build_cases()
    report = {"n_cases": len(cases), "arms": {name: run_arm(name, cases) for name in ARMS}}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "clinical_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "clinical_eval.md").write_text(render_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(render_markdown(main()))
