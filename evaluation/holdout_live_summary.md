# Measured live local-model holdout — December 22, 2026

Source: [GitHub Actions real model benchmark, run 51089740620](https://github.com/MyGitmyth/llm-eval-observability/actions/runs/51089740620/job/157756299323). The actual Ollama service ran `qwen3:0.6b` on all 50 synthetic questions (25 answerable and 25 matched unanswerable). The uploaded run artifact contains per-case traces and raw metrics. No adapter was tuned on this split.

| Metric | First evidence | Lexical | Qwen3 0.6B |
|---|---:|---:|---:|
| Overall accuracy | 10% (5/50) | 52% (26/50) | 58% (29/50) |
| Positive quote accuracy | 20% (5/25) | 96% (24/25) | 84% (21/25) |
| Negative abstention | 0% (0/25) | 8% (2/25) | 32% (8/25) |
| Exact citation validity | 100% | 100% | 98.90% |
| Adapter exceptions | 0 | 0 | 0 |
| p50 latency | 0.002 ms | 0.013 ms | 1282.8465 ms |
| p95 latency | 0.006 ms | 0.017 ms | 1869.432 ms |

**Regression gate against lexical: failed** — answerable quote accuracy dropped from 96% to 84%, beyond the allowed 5-percentage-point drop. Although the model improved overall accuracy by 6 percentage points and negative abstention by 24 points, it still answered 17 of the 25 unanswerable cases. Exact citation validity does not establish that a citation answers the question.

This is evidence for retaining the regression gate and improving answerability checks, not a claim that Qwen3 0.6B is production-ready. The run completed without adapter exceptions; the measured quality gate is nevertheless a failure.
