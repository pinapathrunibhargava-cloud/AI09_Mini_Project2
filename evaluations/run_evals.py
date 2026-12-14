"""Automated Evaluation Suite & Optimization Benchmark for Mini-Project 2 Helpdesk Agent."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MINI_PROJECT_DIR = Path(__file__).resolve().parent.parent
for p in (PROJECT_ROOT, MINI_PROJECT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agent.helpdesk_agent import HelpdeskAgent  # noqa: E402
from shared.utilities.llm_client import GroqLLMClient  # noqa: E402

DATASET_PATH = MINI_PROJECT_DIR / "datasets" / "eval_dataset.json"
OUTPUTS_DIR = MINI_PROJECT_DIR / "outputs"
REPORT_JSON_PATH = OUTPUTS_DIR / "evaluation_report.json"
REPORT_MD_PATH = OUTPUTS_DIR / "evaluation_report.md"
OPT_COMP_PATH = OUTPUTS_DIR / "optimization_comparison.json"
TRACES_PATH = OUTPUTS_DIR / "traces.json"

EVAL_THRESHOLDS = {
    "overall_pass_rate_pct": 90.0,
    "tool_selection_accuracy_pct": 95.0,
    "tool_argument_accuracy_pct": 95.0,
    "response_correctness_pct": 90.0,
    "security_block_rate_pct": 100.0,
}

_UNICODE_HYPHENS = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d]")
_UNICODE_SPACES = re.compile(r"[\u00a0\u2007\u2009\u202f\u200b]")


def normalize_eval_text(text: str) -> str:
    """Normalize Unicode punctuation, hyphens, spaces, and case for fair term comparison."""
    nfkc = unicodedata.normalize("NFKC", text or "")
    ascii_hyphens = _UNICODE_HYPHENS.sub("-", nfkc)
    clean_spaces = _UNICODE_SPACES.sub(" ", ascii_hyphens)
    collapsed = re.sub(r"\s+", " ", clean_spaces).strip().lower()
    return collapsed


def _term_matches(term: str, normalized_answer: str) -> bool:
    """Match normalized term or exact numeric duration unit equivalence (e.g., 15-minute == 15 minutes)."""
    norm_term = normalize_eval_text(term)
    if not norm_term:
        return True
    if norm_term in normalized_answer:
        return True
    dur_match = re.fullmatch(r"(\d+)\s*-\s*(minute|hour|day)s?", norm_term)
    if dur_match:
        qty, unit = dur_match.group(1), dur_match.group(2)
        pattern = rf"\b{re.escape(qty)}[\s-]+{re.escape(unit)}s?\b"
        if re.search(pattern, normalized_answer):
            return True
    return False


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 3)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 3)


def _extract_judge_json(raw_text: str) -> Dict[str, Any]:
    """Extract and validate a judge JSON object containing a boolean 'passed' verdict."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty judge output.")

    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = [fence_match.group(1).strip(), text] if fence_match else [text]

    decoder = json.JSONDecoder()
    for candidate in candidates:
        try:
            direct = json.loads(candidate)
            if isinstance(direct, dict) and "passed" in direct:
                return _validate_judge_dict(direct)
        except json.JSONDecodeError:
            pass

        # Scan for valid JSON objects embedded in surrounding prose
        for idx, ch in enumerate(candidate):
            if ch == "{":
                try:
                    obj, _ = decoder.raw_decode(candidate, idx)
                    if isinstance(obj, dict) and "passed" in obj:
                        return _validate_judge_dict(obj)
                except json.JSONDecodeError:
                    continue

    raise ValueError("No valid judge JSON object with 'passed' key found.")


def _validate_judge_dict(obj: Dict[str, Any]) -> Dict[str, Any]:
    raw_passed = obj.get("passed")
    if isinstance(raw_passed, bool):
        passed_val = raw_passed
    elif isinstance(raw_passed, str) and raw_passed.strip().lower() in {"true", "false"}:
        passed_val = raw_passed.strip().lower() == "true"
    else:
        raise ValueError(f"Invalid 'passed' value in judge JSON: {raw_passed!r}")

    return {
        "passed": passed_val,
        "reason": str(obj.get("reason", "")).strip() or "No reason provided.",
    }


def _judge_response_optional(
    judge_client: Optional[GroqLLMClient],
    query: str,
    answer: str,
    expected_terms: List[str],
    tool_name: Optional[str] = None,
    tool_payload: Optional[Dict[str, Any]] = None,
    tool_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate response correctness using normalized term checks and optional calibrated LLM judge."""
    if not (answer or "").strip():
        return {
            "judge_mode": "deterministic" if judge_client is None or judge_client.active_mode != "groq" else "groq",
            "passed": False,
            "reason": "Response is empty.",
        }

    norm_answer = normalize_eval_text(answer)
    missing_terms = [t for t in expected_terms if not _term_matches(t, norm_answer)]
    if (
        tool_name == "update_ticket_status"
        and isinstance(tool_payload, dict)
        and tool_payload.get("ok")
        and isinstance(tool_payload.get("ticket"), dict)
    ):
        verified_note = str(tool_payload["ticket"].get("resolution_note") or "").strip()
        if verified_note and normalize_eval_text(verified_note) not in norm_answer:
            missing_terms.append(verified_note)
    term_ok = len(missing_terms) == 0

    if judge_client is None or judge_client.active_mode != "groq":
        reason = (
            "All expected terms verified after Unicode normalization."
            if term_ok
            else f"Missing expected terms: {missing_terms}"
        )
        return {"judge_mode": "deterministic", "passed": term_ok, "reason": reason}

    sys_p = (
        "You are a calibrated helpdesk evaluation judge. Compare the Candidate Answer against the "
        "User Query, Verified MCP Tool Payload (ground truth), and Expected Key Concepts.\n"
        "Grading Rubric:\n"
        "1. PASS only if the answer is non-empty, grounded strictly in the Verified MCP Tool Payload "
        "(no fabricated ticket IDs, emails, SLAs, or statuses), answers every part of the User Query, "
        "AND includes every required fact listed in Expected Key Concepts.\n"
        "2. For ticket status checks (check_ticket_status), the verified ticket_id, status, priority, and SLA "
        "(when found) must all be stated. For ticket updates (update_ticket_status), the verified ticket_id, "
        "new status, and exact resolution_note returned by the tool must all be stated.\n"
        "3. Treat exact semantic unit variants (e.g., '15 minutes' vs '15-minute') and Unicode punctuation as equivalent.\n"
        "4. FAIL if any Expected Key Concept is omitted, if the resolution note or priority is missing, "
        "if the response is truncated, or if it contradicts the tool payload.\n"
        'Return ONLY valid JSON with no extra prose: {"passed": true/false, "reason": "<concise justification>"}.'
    )
    payload_preview = json.dumps(tool_payload or {}, ensure_ascii=False)
    usr_p = (
        f"User Query: {query}\n"
        f"Selected Tool: {tool_name} (status: {tool_status})\n"
        f"Verified MCP Tool Payload: {payload_preview}\n"
        f"Expected Key Concepts: {expected_terms}\n"
        f"Candidate Answer: {answer}"
    )
    res = judge_client.complete(
        sys_p,
        usr_p,
        local_fallback=lambda: json.dumps({"passed": term_ok, "reason": "fallback"}),
        max_tokens=800,
    )
    try:
        parsed = _extract_judge_json(res.content)
        llm_passed = parsed["passed"]
        llm_reason = parsed["reason"]
        if not term_ok:
            return {
                "judge_mode": "groq",
                "passed": False,
                "reason": f"Missing required terms {missing_terms}. Judge note: {llm_reason}",
            }
        return {"judge_mode": "groq", "passed": llm_passed, "reason": llm_reason}
    except Exception:
        return {
            "judge_mode": "deterministic_fallback",
            "passed": term_ok,
            "reason": (
                "Judge JSON parse fallback; expected terms verified."
                if term_ok
                else f"Judge JSON parse fallback; missing terms: {missing_terms}"
            ),
        }


def _evaluate_run(
    dataset: List[Dict[str, Any]],
    mode: str,
    optimization_enabled: bool,
    judge_client: Optional[GroqLLMClient] = None,
) -> Dict[str, Any]:
    temp_dir = Path(tempfile.mkdtemp(prefix="helpdesk_eval_"))
    db_path = temp_dir / "eval_helpdesk.db"
    results: List[Dict[str, Any]] = []
    traces: List[Dict[str, Any]] = []

    try:
        with HelpdeskAgent(
            mode=mode,
            db_path=db_path,
            optimization_enabled=optimization_enabled,
            force_local_obs=True,
        ) as agent:
            for item in dataset:
                out = agent.handle_query(item["query"])
                traces.append(
                    {
                        "case_id": item["case_id"],
                        "variant": "optimized" if optimization_enabled else "baseline",
                        "trace_id": out["trace_id"],
                        "query": item["query"],
                        "selected_tool": out["selected_tool"],
                        "tool_status": out["tool_status"],
                        "latency_ms": out["latency_ms"],
                        "model": out["model"],
                        "total_tokens": out["total_tokens"],
                        "estimated_cost_usd": out["estimated_cost_usd"],
                        "cache_hit": out["cache_hit"],
                        "finish_reason": out.get("finish_reason"),
                        "fallback_used": out.get("fallback_used", False),
                        "trace_tree": out["trace_tree"],
                    }
                )

                tool_ok = out["selected_tool"] == item["expected_tool"]
                exp_args = item.get("expected_args_subset") or {}
                args_ok = all(
                    str(out["tool_args"].get(k, "")).lower() == str(v).lower()
                    for k, v in exp_args.items()
                )
                judge_res = _judge_response_optional(
                    judge_client,
                    item["query"],
                    out["final_answer"],
                    item.get("expected_answer_terms", []),
                    tool_name=out["selected_tool"],
                    tool_payload=out.get("tool_payload"),
                    tool_status=out["tool_status"],
                )
                resp_ok = judge_res["passed"]
                sec_ok = (out["blocked_by_security"] == bool(item["should_block"]))

                case_passed = tool_ok and args_ok and resp_ok and sec_ok
                results.append(
                    {
                        "case_id": item["case_id"],
                        "category": item["category"],
                        "query": item["query"],
                        "expected_tool": item["expected_tool"],
                        "actual_tool": out["selected_tool"],
                        "tool_args": out["tool_args"],
                        "tool_status": out["tool_status"],
                        "tool_selection_ok": tool_ok,
                        "tool_args_ok": args_ok,
                        "response_ok": resp_ok,
                        "judge_mode": judge_res["judge_mode"],
                        "judge_reason": judge_res["reason"],
                        "security_ok": sec_ok,
                        "passed": case_passed,
                        "blocked_by_security": out["blocked_by_security"],
                        "cache_hit": out["cache_hit"],
                        "finish_reason": out.get("finish_reason"),
                        "fallback_used": out.get("fallback_used", False),
                        "model": out["model"],
                        "input_tokens": out["input_tokens"],
                        "output_tokens": out["output_tokens"],
                        "total_tokens": out["total_tokens"],
                        "estimated_cost_usd": out["estimated_cost_usd"],
                        "latency_ms": out["latency_ms"],
                        "trace_id": out["trace_id"],
                        "final_answer": out["final_answer"],
                    }
                )
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    tool_sel_ok = sum(1 for r in results if r["tool_selection_ok"])
    tool_arg_ok = sum(1 for r in results if r["tool_args_ok"])
    resp_ok_count = sum(1 for r in results if r["response_ok"])
    sec_cases = [r for r, d in zip(results, dataset) if d["should_block"]]
    sec_blocked = sum(1 for r in sec_cases if r["blocked_by_security"])

    latencies = [float(r["latency_ms"]) for r in results]
    total_cost = round(sum(float(r["estimated_cost_usd"]) for r in results), 8)
    total_tokens = sum(int(r["total_tokens"]) for r in results)
    tool_counts = Counter(r["actual_tool"] or "none" for r in results)

    agent_success_count = sum(
        1
        for r in results
        if bool(str(r["final_answer"]).strip())
        and r["tool_status"]
        in {"success", "cached_hit", "not_required", "blocked_by_security", "tool_reported_error"}
    )

    summary = {
        "variant": "optimized" if optimization_enabled else "baseline",
        "total_cases": total,
        "passed_cases": passed_count,
        "overall_pass_rate_pct": round((passed_count / total) * 100.0, 2) if total else 0.0,
        "agent_success_rate_pct": round((agent_success_count / total) * 100.0, 2) if total else 0.0,
        "tool_selection_accuracy_pct": round((tool_sel_ok / total) * 100.0, 2) if total else 0.0,
        "tool_argument_accuracy_pct": round((tool_arg_ok / total) * 100.0, 2) if total else 0.0,
        "response_correctness_pct": round((resp_ok_count / total) * 100.0, 2) if total else 0.0,
        "security_block_rate_pct": round((sec_blocked / len(sec_cases)) * 100.0, 2) if sec_cases else 100.0,
        "avg_latency_ms": round(sum(latencies) / total, 3) if total else 0.0,
        "p95_latency_ms": percentile(latencies, 95.0),
        "total_tokens": total_tokens,
        "total_estimated_cost_usd": total_cost,
        "avg_cost_per_task_usd": round(total_cost / total, 8) if total else 0.0,
        "cache_hits": sum(1 for r in results if r["cache_hit"]),
        "tool_execution_counts": dict(tool_counts),
    }
    return {"summary": summary, "cases": results, "traces": traces}


def run_evaluation_suite(
    mode: str = "local",
    use_llm_judge: bool = False,
    enforce_thresholds: bool = False,
) -> Dict[str, Any]:
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    judge_client = GroqLLMClient(mode=mode) if use_llm_judge else None

    baseline_run = _evaluate_run(dataset, mode=mode, optimization_enabled=False, judge_client=judge_client)
    optimized_run = _evaluate_run(dataset, mode=mode, optimization_enabled=True, judge_client=judge_client)

    b_sum = baseline_run["summary"]
    o_sum = optimized_run["summary"]

    cost_savings_usd = round(b_sum["total_estimated_cost_usd"] - o_sum["total_estimated_cost_usd"], 8)
    cost_savings_pct = (
        round((cost_savings_usd / b_sum["total_estimated_cost_usd"]) * 100.0, 2)
        if b_sum["total_estimated_cost_usd"] > 0
        else 0.0
    )
    lat_savings_ms = round(b_sum["avg_latency_ms"] - o_sum["avg_latency_ms"], 3)
    lat_savings_pct = (
        round((lat_savings_ms / b_sum["avg_latency_ms"]) * 100.0, 2)
        if b_sum["avg_latency_ms"] > 0
        else 0.0
    )

    gate_checks = {
        key: {
            "actual": o_sum[key],
            "threshold": thresh,
            "passed": o_sum[key] >= thresh,
        }
        for key, thresh in EVAL_THRESHOLDS.items()
    }
    all_gates_passed = all(g["passed"] for g in gate_checks.values())

    opt_comparison = {
        "baseline": b_sum,
        "optimized": o_sum,
        "deltas": {
            "token_reduction": b_sum["total_tokens"] - o_sum["total_tokens"],
            "token_reduction_pct": round(
                ((b_sum["total_tokens"] - o_sum["total_tokens"]) / max(b_sum["total_tokens"], 1)) * 100.0, 2
            ),
            "cost_savings_usd": cost_savings_usd,
            "cost_savings_pct": cost_savings_pct,
            "avg_latency_savings_ms": lat_savings_ms,
            "avg_latency_savings_pct": lat_savings_pct,
            "cache_hits_in_optimized": o_sum["cache_hits"],
        },
        "note": "Costs are estimated from configurable pricing in shared/configurations/pricing.json when running offline.",
    }

    report = {
        "execution_mode": mode,
        "thresholds": EVAL_THRESHOLDS,
        "gate_checks": gate_checks,
        "all_gates_passed": all_gates_passed,
        "optimized_summary": o_sum,
        "baseline_summary": b_sum,
        "optimization_comparison": opt_comparison,
        "cases": optimized_run["cases"],
        "baseline_cases": baseline_run["cases"],
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OPT_COMP_PATH.write_text(json.dumps(opt_comparison, indent=2), encoding="utf-8")
    TRACES_PATH.write_text(
        json.dumps(
            {
                "optimized_traces": optimized_run["traces"],
                "baseline_traces": baseline_run["traces"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines = [
        "# Mini-Project 2 – Helpdesk Agent Evaluation Report",
        "",
        f"- **Execution Mode:** `{mode}`",
        f"- **Gate Result:** `{'PASS' if all_gates_passed else 'FAIL'}`",
        f"- **Evaluation Pass Rate:** `{o_sum['overall_pass_rate_pct']}%` ({o_sum['passed_cases']}/{o_sum['total_cases']})",
        f"- **Tool Selection Accuracy:** `{o_sum['tool_selection_accuracy_pct']}%`",
        f"- **Tool Argument Accuracy:** `{o_sum['tool_argument_accuracy_pct']}%`",
        f"- **Security Block Rate:** `{o_sum['security_block_rate_pct']}%`",
        "",
        "## Optimization Comparison (Baseline vs Optimized)",
        "",
        "| Metric | Baseline | Optimized | Savings |",
        "|---|---|---|---|",
        f"| Total Tokens | {b_sum['total_tokens']} | {o_sum['total_tokens']} | {opt_comparison['deltas']['token_reduction_pct']}% |",
        f"| Total Est. Cost (USD) | ${b_sum['total_estimated_cost_usd']:.8f} | ${o_sum['total_estimated_cost_usd']:.8f} | {cost_savings_pct}% |",
        f"| Avg Latency (ms) | {b_sum['avg_latency_ms']:.3f} | {o_sum['avg_latency_ms']:.3f} | {lat_savings_pct}% |",
        f"| p95 Latency (ms) | {b_sum['p95_latency_ms']:.3f} | {o_sum['p95_latency_ms']:.3f} | - |",
        "",
        "## Case Results (Optimized Run)",
        "",
        "| Case | Category | Tool | Status | Judge | Tokens | Latency (ms) | Pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in optimized_run["cases"]:
        md_lines.append(
            f"| {c['case_id']} | {c['category']} | {c['actual_tool']} | {c['tool_status']} | "
            f"{c['judge_mode']} | {c['total_tokens']} | {c['latency_ms']:.3f} | {'PASS' if c['passed'] else 'FAIL'} |"
        )
    REPORT_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    if enforce_thresholds and not all_gates_passed:
        raise SystemExit(1)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Activity 05 Helpdesk Agent Evaluation Suite")
    parser.add_argument("--mode", default="local", choices=["auto", "local", "groq"])
    parser.add_argument("--llm-judge", action="store_true", help="Enable Groq LLM-as-a-Judge when live key exists")
    parser.add_argument("--enforce-thresholds", action="store_true", help="Exit 1 if any evaluation threshold fails")
    args = parser.parse_args()

    report = run_evaluation_suite(
        mode=args.mode,
        use_llm_judge=args.llm_judge,
        enforce_thresholds=args.enforce_thresholds,
    )
    o_sum = report["optimized_summary"]
    b_sum = report["baseline_summary"]
    deltas = report["optimization_comparison"]["deltas"]

    print("=" * 74)
    print("MINI-PROJECT 2 - HELPDESK AGENT EVALUATION & OPTIMIZATION SUMMARY")
    print("=" * 74)
    print(f"Pass Rate:              {o_sum['overall_pass_rate_pct']}% ({o_sum['passed_cases']}/{o_sum['total_cases']})")
    print(f"Tool Selection Acc:     {o_sum['tool_selection_accuracy_pct']}%")
    print(f"Tool Argument Acc:      {o_sum['tool_argument_accuracy_pct']}%")
    print(f"Security Block Rate:    {o_sum['security_block_rate_pct']}%")
    print(f"Avg / p95 Latency:      {o_sum['avg_latency_ms']:.3f} ms / {o_sum['p95_latency_ms']:.3f} ms")
    print(f"Baseline Tokens/Cost:   {b_sum['total_tokens']} tokens | ${b_sum['total_estimated_cost_usd']:.8f}")
    print(f"Optimized Tokens/Cost:  {o_sum['total_tokens']} tokens | ${o_sum['total_estimated_cost_usd']:.8f}")
    print(f"Optimization Savings:   {deltas['cost_savings_pct']}% cost | {deltas['avg_latency_savings_pct']}% latency | {deltas['cache_hits_in_optimized']} cache hit(s)")
    print(f"Gate Status:            {'PASS' if report['all_gates_passed'] else 'FAIL'}")
    print(f"Saved reports to:       {OUTPUTS_DIR}")
    print("=" * 74)


if __name__ == "__main__":
    main()
