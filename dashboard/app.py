"""Streamlit LLMOps Dashboard for Mini-Project 2 Helpdesk Agent (reads real saved outputs)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

MINI_PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = MINI_PROJECT_DIR / "outputs"
REPORT_PATH = OUTPUTS_DIR / "evaluation_report.json"
OPT_PATH = OUTPUTS_DIR / "optimization_comparison.json"
TRACES_PATH = OUTPUTS_DIR / "traces.json"

if str(MINI_PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(MINI_PROJECT_DIR))


def load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


st.set_page_config(
    page_title="Helpdesk Agent LLMOps Dashboard",
    page_icon="🛠️",
    layout="wide",
)

st.title("Tool-Using Helpdesk Agent — LLMOps & Evaluation Dashboard")
st.caption("All metrics are loaded directly from saved evaluation, optimization, and OpenTelemetry trace artifacts.")

report = load_json(REPORT_PATH)
opt_comp = load_json(OPT_PATH)
traces_data = load_json(TRACES_PATH)

if not report:
    st.warning(
        "No evaluation data found in `outputs/evaluation_report.json`. "
        "Run `python activity_05_mini_project_2/evaluations/run_evals.py --mode local --enforce-thresholds` first."
    )
    st.stop()

o_sum = report["optimized_summary"]
b_sum = report["baseline_summary"]
deltas = opt_comp.get("deltas", {})

# 1-6: Core KPIs
st.subheader("1. Core Agent & Evaluation Metrics (Optimized Run)")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Agent Success Rate", f"{o_sum['agent_success_rate_pct']}%")
c2.metric("Evaluation Pass Rate", f"{o_sum['overall_pass_rate_pct']}%")
c3.metric("Avg Cost / Task", f"${o_sum['avg_cost_per_task_usd']:.6f}")
c4.metric("p95 Latency", f"{o_sum['p95_latency_ms']:.2f} ms")
c5.metric("Average Latency", f"{o_sum['avg_latency_ms']:.2f} ms")
c6.metric("Total Requests", f"{o_sum['total_cases']}")

st.divider()

# 7: Tool Execution Statistics + 8: Optimization Comparison
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("2. Tool Execution Statistics")
    tool_counts = o_sum.get("tool_execution_counts", {})
    if tool_counts:
        df_tools = pd.DataFrame(
            [{"Tool": k, "Invocations": v} for k, v in tool_counts.items()]
        ).set_index("Tool")
        st.bar_chart(df_tools)
        st.dataframe(df_tools, width="stretch")

with col_right:
    st.subheader("3. Optimization Comparison (Baseline vs Optimized)")
    comp_df = pd.DataFrame(
        [
            {
                "Metric": "Total Tokens",
                "Baseline": f"{b_sum['total_tokens']:,}",
                "Optimized": f"{o_sum['total_tokens']:,}",
                "Delta / Savings": f"-{deltas.get('token_reduction_pct', 0)}%",
            },
            {
                "Metric": "Total Est. Cost (USD)",
                "Baseline": f"${b_sum['total_estimated_cost_usd']:.8f}",
                "Optimized": f"${o_sum['total_estimated_cost_usd']:.8f}",
                "Delta / Savings": f"-{deltas.get('cost_savings_pct', 0)}%",
            },
            {
                "Metric": "Avg Latency (ms)",
                "Baseline": f"{b_sum['avg_latency_ms']:.3f}",
                "Optimized": f"{o_sum['avg_latency_ms']:.3f}",
                "Delta / Savings": f"-{deltas.get('avg_latency_savings_pct', 0)}%",
            },
            {
                "Metric": "p95 Latency (ms)",
                "Baseline": f"{b_sum['p95_latency_ms']:.3f}",
                "Optimized": f"{o_sum['p95_latency_ms']:.3f}",
                "Delta / Savings": "-",
            },
            {
                "Metric": "App Cache Hits",
                "Baseline": str(b_sum["cache_hits"]),
                "Optimized": str(o_sum["cache_hits"]),
                "Delta / Savings": f"+{deltas.get('cache_hits_in_optimized', 0)} hits",
            },
        ]
    )
    st.dataframe(comp_df, width="stretch", hide_index=True)

st.divider()

# Evaluation Case Results Table
st.subheader("4. Evaluation Suite Case Results")
cases_df = pd.DataFrame(report.get("cases", []))[
    [
        "case_id",
        "category",
        "actual_tool",
        "tool_status",
        "model",
        "total_tokens",
        "estimated_cost_usd",
        "latency_ms",
        "cache_hit",
        "passed",
    ]
]
st.dataframe(cases_df, width="stretch", hide_index=True)

st.divider()

# 9: Trace Explorer
st.subheader("5. OpenTelemetry Trace Explorer")
opt_traces = traces_data.get("optimized_traces", [])
if opt_traces:
    case_options = [f"{t['case_id']} | {t['selected_tool'] or 'no-tool'} | {t['latency_ms']:.2f} ms" for t in opt_traces]
    selected_idx = st.selectbox("Select Execution Trace", range(len(case_options)), format_func=lambda i: case_options[i])
    chosen = opt_traces[selected_idx]
    st.write(
        f"**Trace ID:** `{chosen['trace_id']}` | **Model:** `{chosen['model']}` | "
        f"**Tool:** `{chosen['selected_tool']}` (`{chosen['tool_status']}`) | "
        f"**Cache Hit:** `{chosen['cache_hit']}`"
    )
    tree = chosen.get("trace_tree", {})
    if tree.get("roots"):
        spans_flat = []

        def _collect(node: Dict[str, Any], depth: int = 0) -> None:
            spans_flat.append(
                {
                    "Depth": "  " * depth + node["operation_name"],
                    "Span ID": node["span_id"],
                    "Parent Span ID": node["parent_span_id"],
                    "Latency (ms)": node["latency_ms"],
                    "Status": node["status"],
                }
            )
            for ch in node.get("children", []):
                _collect(ch, depth + 1)

        for r in tree["roots"]:
            _collect(r)
        st.dataframe(pd.DataFrame(spans_flat), width="stretch", hide_index=True)
        with st.expander("Raw Trace JSON"):
            st.json(tree)
