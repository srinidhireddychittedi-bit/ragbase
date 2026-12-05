# Evaluation

A small, reproducible benchmark for RagBase's retrieval and answers.

```sh
pip install -e ".[dev]"                     # reportlab generates the corpus
python -m evals.run_eval                    # retrieval only: local models, no LLM
python -m evals.run_eval --generation       # also answer and grade with the configured LLM
python -m evals.run_eval --dataset real     # 10 real public PDFs instead (see real/)
```

Results are written to `results/<dataset>/` as JSON (every question) and Markdown, and
record the commit they were measured on. The runner refuses to start with uncommitted
changes, so that commit always describes the code and questions that produced them.
There are two datasets: `fictional` (below, the default and the CI gate) and `real`
([`real/`](real/README.md): papers, NIST standards and an FAA manual, downloaded on first
use).

## Data

- **Corpus** ([`corpus.py`](corpus.py)): ten fictional documents, generated as PDFs at run
  time: an employee handbook, a drone manual, a sleep study and a transit annual report,
  which hold the answers, plus six distractors on the same companies and topics (an IT
  policy, a benefits overview, an app guide, a quick-start guide, a sleep leaflet and a
  budget proposal). Several distractors contain near-miss facts, such as a 30% low-battery
  *warning* next to the 20% return-home level, or a *proposed* 2026 fare next to the
  current one. The content is invented, so the model can't answer from memory.
- **Questions** ([`dataset.jsonl`](dataset.jsonl)): 38 questions. There are 30 answerable
  ones: 10 direct facts, 8 paraphrases with little word overlap, 6 exact identifiers (error
  codes, names) and 6 needing two passages. The other 8 are plausible questions the
  documents can't answer.
- **Labels**: each answerable question lists short *evidence* phrases. A retrieved passage
  is relevant if it contains one of them (ignoring case and whitespace). That keeps labels
  valid when chunking changes, and a test checks that every phrase survives PDF extraction
  and chunking.

## Metrics

Retrieval, for each mode (`bm25`, `vector`, `hybrid`, and both with the FlashRank
reranker). Each mode returns 8 passages, and the app sends the top 4 to the LLM:

| Metric | Meaning |
| --- | --- |
| hit@k | A relevant passage is in the top k |
| recall@k | Fraction of the question's evidence phrases found in the top k |
| MRR | 1 / rank of the first relevant passage |
| NDCG@4 | Rank-weighted relevance of the top 4, against the best possible order |

Answers (`--generation`):

| Metric | Meaning |
| --- | --- |
| Answer correctness | LLM judge: does the answer state the reference answer's key facts? (refusals count as wrong) |
| Faithfulness | LLM judge: is every claim supported by the retrieved passages? |
| Citation validity | The answer cites at least one retrieved passage, and every quote appears in it word for word |
| Cites evidence | A cited passage contains an evidence phrase |
| Correct / false refusals | `answerable=false` on unanswerable / answerable questions |
| Latency, tokens | End-to-end p50 / p95 per question; input and output tokens |

## Limitations

- The corpus is small (40 chunks) and synthetic, so absolute scores are higher than on
  real document collections. The comparison between modes is the useful part.
- With 30 answerable questions, one question moves hit@k or recall@k by 3.3 points, so
  small differences between modes are noise.
- The judge is an LLM. By default it is a different model from a different vendor
  (`--judge-model`, default `qwen/qwen3.8-27b` on Groq), so it isn't grading its own
  model family. With Ollama, pass `--judge-model`, or the answer model judges itself.
  Both model names are written into the results.
- The reference answers were trimmed after the first run with gpt-oss-120b. That run
  marked 4 correct answers as wrong because the references held details the questions
  never asked for (e.g. "plus public holidays"). The questions and evidence labels were
  not changed.
- Groq's free tier allows 8,000 tokens per minute. Use `--pace 25` there: questions
  that hit the limit are retried by the SDK, and those are left out of the latency
  percentiles.
