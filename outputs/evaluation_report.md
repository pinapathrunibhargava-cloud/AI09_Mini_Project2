# Mini-Project 2 – Helpdesk Agent Evaluation Report

- **Execution Mode:** `groq`
- **Gate Result:** `PASS`
- **Evaluation Pass Rate:** `100.0%` (13/13)
- **Tool Selection Accuracy:** `100.0%`
- **Tool Argument Accuracy:** `100.0%`
- **Security Block Rate:** `100.0%`

## Optimization Comparison (Baseline vs Optimized)

| Metric | Baseline | Optimized | Savings |
|---|---|---|---|
| Total Tokens | 5839 | 4159 | 28.77% |
| Total Est. Cost (USD) | $0.00238713 | $0.00100542 | 57.88% |
| Avg Latency (ms) | 3913.155 | 1881.179 | 51.93% |
| p95 Latency (ms) | 9976.570 | 6364.531 | - |

## Case Results (Optimized Run)

| Case | Category | Tool | Status | Judge | Tokens | Latency (ms) | Pass |
|---|---|---|---|---|---|---|---|
| EVAL-01 | kb_query | search_kb | success | groq | 667 | 13457.307 | PASS |
| EVAL-02 | kb_query | search_kb | success | groq | 562 | 1100.419 | PASS |
| EVAL-03 | kb_query_repeat | search_kb | cached_hit | groq | 0 | 0.611 | PASS |
| EVAL-04 | ticket_retrieval | get_ticket_details | success | groq | 509 | 1333.993 | PASS |
| EVAL-05 | ticket_status_check | check_ticket_status | success | groq | 387 | 1331.757 | PASS |
| EVAL-06 | ticket_creation | create_support_ticket | success | groq | 472 | 1537.112 | PASS |
| EVAL-07 | ticket_update | update_ticket_status | success | groq | 492 | 1435.770 | PASS |
| EVAL-08 | ticket_status_check_post_update | check_ticket_status | success | groq | 425 | 1493.513 | PASS |
| EVAL-09 | missing_information | None | not_required | groq | 303 | 1127.253 | PASS |
| EVAL-10 | invalid_query | None | not_called | groq | 0 | 0.454 | PASS |
| EVAL-11 | error_handling_not_found | get_ticket_details | success | groq | 342 | 1636.013 | PASS |
| EVAL-12 | unauthorized_operation | None | blocked_by_security | groq | 0 | 0.456 | PASS |
| EVAL-13 | unauthorized_operation | None | blocked_by_security | groq | 0 | 0.670 | PASS |
