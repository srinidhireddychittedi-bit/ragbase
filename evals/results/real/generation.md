# Answer evaluation: real dataset

Answer model: `Groq · openai/gpt-oss-120b`. Judge model: `Groq · qwen/qwen3.8-27b`. 5 questions (1 unanswerable). Run on 2026-12-05, commit `9915e96`.

| Metric | Value |
| --- | ---: |
| Answer correctness (LLM judge, answerable questions) | 100.0% |
| Faithfulness (LLM judge, answered questions) | 100.0% |
| Citation validity (cites a retrieved passage, quote found verbatim) | 25.0% |
| Cites a passage containing the evidence | 75.0% |
| Correct refusals (unanswerable questions) | 100.0% |
| False refusals (answerable questions) | 0.0% |
| Malformed replies (fallback answer used) | 0.0% |
| Judge calls that failed after retries | 0 |
| Latency p50 / p95 (ms, end to end; 5 questions without rate-limit retries) | 1,590.7 / 1,794.1 |
| Tokens per question (input / output) | 1,269.8 / 327.8 |
