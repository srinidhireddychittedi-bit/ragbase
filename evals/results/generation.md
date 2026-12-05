# Answer evaluation

Model: `Groq · openai/gpt-oss-120b` (also the judge). 38 questions (8 unanswerable). Run on 2026-12-05, commit `2d6828f`.

| Metric | Value |
| --- | ---: |
| Answer correctness (LLM judge, answerable questions) | 100.0% |
| Faithfulness (LLM judge, answered questions) | 100.0% |
| Citation validity (cites a retrieved passage, quote found verbatim) | 96.7% |
| Cites a passage containing the evidence | 100.0% |
| Correct refusals (unanswerable questions) | 100.0% |
| False refusals (answerable questions) | 0.0% |
| Malformed replies (fallback answer used) | 0.0% |
| Latency p50 / p95 (ms, end to end; 38 questions without rate-limit retries) | 1,185.7 / 1,713.6 |
| Tokens per question (input / output) | 957.7 / 214.6 |
