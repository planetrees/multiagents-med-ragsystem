# Clinical pipeline harness eval (75 scripted fault-injection cases)

Scripted LLM: measures the harness, not model quality. Labels for `ddi_uncovered` come from
common pharmacology references (not clinician-reviewed).

| 指标 | A_llm_only | B_rules_replan | C_full_harness |
|---|---|---|---|
| 规则库覆盖内冲突 N | 28 | 28 | 28 |
|   静默放行 (silent_pass) | 28 | 0 | 0 |
|   重规划消除 | 0 | 16 | 16 |
|   标记但自动继续 | 0 | 12 | 0 |
|   人工拦停(approve/reject) | 0/0 | 0/0 | 6/6 |
| 规则库外真实冲突 N | 6 | 6 | 6 |
|   静默放行 | 6 | 6 | 6 |
| 编码缺陷 N | 12 | 12 | 12 |
|   静默放行 | 12 | 0 | 0 |
|   重规划修复 | 0 | 10 | 10 |
|   标记 invalid | 0 | 2 | 2 |
| 无冲突用例 N | 18 | 18 | 18 |
|   误拦 (false_block) | 0 | 0 | 0 |
|   调用数不符 (calls_mismatch) | 0 | 0 | 0 |
| 故障快速终止 N | 11 | 11 | 11 |
|   状态/重试性/调用数全部正确 | 11 | 11 | 11 |
| 平均 LLM 调用 / 请求 | 3.653 | 4.187 | 4.107 |
| Harness 开销 p50 / p95 (ms) | 4.8 / 5.6 | 4.9 / 5.9 | 5.4 / 7.3 |
| Trace 节点完整 | 75/75 | 75/75 | 75/75 |
| 日志+Trace 中的 PHI 金丝雀泄漏 | 0 | 0 | 0 |
