"""Evaluate RagBase on a benchmark: a corpus of PDFs plus a question set.

    python -m evals.run_eval                    # retrieval metrics for every search mode
    python -m evals.run_eval --dataset real     # the same on 10 real public PDFs
    python -m evals.run_eval --generation       # + answers from the configured LLM, judged
    python -m evals.run_eval --fail-under 0.9   # exit 1 if the gate metric is below 0.9 (CI)

Datasets: ``fictional`` (default) generates 10 invented documents, so no model knows
the answers; ``real`` downloads 10 public papers, standards and manuals (see
evals/real/). Retrieval needs only the local embedding and reranking models
(downloaded once into the data dir).

Generation answers with the LLM configured as for the app (Ollama, or Groq when
GROQ_API_KEY is set) and grades correctness and faithfulness with a separate judge
model (--judge-model; on Groq the default is a different vendor's model, so the judge
isn't grading its own model family). Results are written to evals/results/<dataset>/
as JSON and Markdown.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from evals.corpus import build_corpus
from evals.metrics import (
    evidence_hits,
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from evals.real.download import download_all
from ragbase.bm25 import BM25Index
from ragbase.chain import QAChain, QAResult, format_context
from ragbase.config import LLMProvider, Settings
from ragbase.embeddings import Embedder, FastEmbedder
from ragbase.ingestor import Ingestor
from ragbase.retriever import FlashRankReranker, HybridSearcher, Reranker, VectorSearcher
from ragbase.uploader import StoredFile
from ragbase.vector_store import VectorStore, collection_name

EVALS_DIR = Path(__file__).resolve().parent
DATASET = EVALS_DIR / "dataset.jsonl"
REAL_DATASET = EVALS_DIR / "real" / "questions.jsonl"
RESULTS_DIR = EVALS_DIR / "results"
LLM_CONTEXT_K = 4  # the default pipeline sends the top 4 reranked passages to the LLM
# Default judge on Groq: a different vendor than the default answer model
# (openai/gpt-oss-120b), to avoid a judge favouring answers from its own model family.
DEFAULT_GROQ_JUDGE = "qwen/qwen3.8-27b"


@dataclass
class Question:
    id: str
    type: str
    question: str
    answerable: bool
    reference_answer: str | None
    evidence: list[str]


def load_dataset(path: Path = DATASET) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]


@dataclass(frozen=True)
class Dataset:
    questions: Path
    corpus: Callable[[Path], list[Path]]  # given a scratch dir, returns the PDFs to index


DATASETS = {
    # Generated at run time into the scratch dir.
    "fictional": Dataset(DATASET, build_corpus),
    # Downloaded once into evals/real/pdfs/ (pinned by SHA-256) and reused.
    "real": Dataset(REAL_DATASET, lambda _scratch: download_all()),
}


# --- index -----------------------------------------------------------------------------


@dataclass
class Corpus:
    store: VectorStore
    files: list[StoredFile]
    hashes: list[str]
    chunks: list[Document]


def build_index(settings: Settings, pdfs: Sequence[Path], embedder: Embedder) -> Corpus:
    """Index the corpus PDFs into an in-memory vector store."""
    files = []
    for path in pdfs:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append(StoredFile(name=path.name, path=path, sha256=digest))
    store = VectorStore(
        embedder,
        collection=collection_name(
            settings.embedding_model, settings.chunk_size, settings.chunk_overlap
        ),
    )
    result = Ingestor(store, settings.chunk_size, settings.chunk_overlap).ingest(files)
    return Corpus(store, files, result.file_hashes, store.documents(result.file_hashes))


def missing_evidence(questions: Sequence[Question], chunks: Sequence[Document]) -> list[str]:
    """Evidence phrases found in no chunk: such a label can never count as retrieved.

    Usually a typo, or text that PDF extraction renders differently (ligatures,
    hyphenation, a phrase split across pages).
    """
    texts = [c.page_content for c in chunks]
    return [
        f"{q.id}: {phrase!r}"
        for q in questions
        for phrase in q.evidence
        if not any(evidence_hits(texts, [phrase]))
    ]


# --- retrieval -------------------------------------------------------------------------

Search = Callable[[str], list[Document]]


def search_modes(
    corpus: Corpus, settings: Settings, reranker: Reranker | None
) -> dict[str, Search]:
    """Every retrieval configuration to compare, each returning ``retriever_k`` passages."""
    depth = settings.retriever_k
    vector = VectorSearcher(corpus.store, corpus.hashes)
    keyword = BM25Index(corpus.chunks)
    hybrid = HybridSearcher([vector, keyword], rrf_k=settings.rrf_k)
    modes: dict[str, Search] = {
        "bm25": lambda q: keyword.search(q, depth),
        "vector": lambda q: vector.search(q, depth),
        "hybrid": lambda q: hybrid.search(q, depth),
    }
    if reranker is not None:
        modes["vector+rerank"] = lambda q: reranker.rerank(q, vector.search(q, depth), depth)
        modes["hybrid+rerank"] = lambda q: reranker.rerank(q, hybrid.search(q, depth), depth)
    return modes


def evaluate_retrieval(
    questions: Sequence[Question],
    modes: dict[str, Search],
    chunks: Sequence[Document],
    depth: int = 8,
) -> dict[str, Any]:
    """hit@k, recall@k, MRR and NDCG for each mode, over the answerable questions."""
    k = LLM_CONTEXT_K
    answerable = [q for q in questions if q.answerable]
    summary: dict[str, Any] = {}
    per_question: dict[str, list[dict]] = {}
    # Relevant passages in the whole corpus per question (the ideal ranking for NDCG).
    corpus_texts = [c.page_content for c in chunks]
    n_relevant = {
        q.id: sum(1 for hit in evidence_hits(corpus_texts, q.evidence) if hit) for q in answerable
    }
    for name, search in modes.items():
        rows = []
        for q in answerable:
            start = time.perf_counter()
            passages = search(q.question)
            latency_ms = (time.perf_counter() - start) * 1000
            hits = evidence_hits([p.page_content for p in passages], q.evidence)
            rows.append(
                {
                    "id": q.id,
                    "type": q.type,
                    "hit@1": hit_at_k(hits, 1),
                    f"hit@{k}": hit_at_k(hits, k),
                    f"recall@{k}": recall_at_k(hits, k, len(q.evidence)),
                    f"recall@{depth}": recall_at_k(hits, depth, len(q.evidence)),
                    "mrr": reciprocal_rank(hits),
                    f"ndcg@{k}": ndcg_at_k(hits, k, n_relevant[q.id]),
                    "first_relevant_rank": next((i for i, h in enumerate(hits, 1) if h), None),
                    "latency_ms": round(latency_ms, 2),
                }
            )
        metric_names = [
            m for m in rows[0] if m not in ("id", "type", "first_relevant_rank", "latency_ms")
        ]
        summary[name] = {m: round(mean([r[m] for r in rows]) or 0.0, 4) for m in metric_names}
        latencies = [r["latency_ms"] for r in rows]
        summary[name]["latency_p50_ms"] = round(percentile(latencies, 50) or 0.0, 2)
        summary[name]["latency_p95_ms"] = round(percentile(latencies, 95) or 0.0, 2)
        per_question[name] = rows
    return {"summary": summary, "questions": per_question}


# --- generation ------------------------------------------------------------------------


class Verdict(BaseModel):
    # passed comes first and reason is optional: smaller judge models sometimes drop
    # the second field, and the verdict is the part that matters.
    passed: bool
    reason: str = Field(default="", description="One sentence explaining the verdict.")


# Spelled out because some judge models ignore the JSON schema and invent field names
# ("pass", "verdict"); naming the exact shape in the prompt avoids most of that.
_REPLY_FORMAT = (
    # (doubled braces: this text goes through the prompt template)
    ' Reply with only this JSON object: {{"passed": true or false, "reason": "one sentence"}}.'
)

_CORRECTNESS = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade answers to questions about a set of documents. Compare the candidate "
            "answer with the reference answer. passed=true if the candidate answers what "
            "the question asks with the same facts as the reference (wording may differ; "
            "extra correct detail is fine, and reference details the question does not ask "
            "for are optional). passed=false if it contradicts the reference, misses "
            "something the question asks for, or declines to answer." + _REPLY_FORMAT,
        ),
        (
            "human",
            "Question: {question}\nReference answer: {reference}\nCandidate answer: {answer}",
        ),
    ]
)

_FAITHFULNESS = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You check answers for hallucinations. passed=true only if every factual claim "
            "in the answer is supported by the passages. Ignore citation markers like [1]. "
            "Do not use outside knowledge." + _REPLY_FORMAT,
        ),
        ("human", "Passages:\n{context}\n\nAnswer: {answer}"),
    ]
)


class Judge:
    """LLM-as-judge for correctness and faithfulness (returns None if the judge fails).

    ``method`` is passed to ``with_structured_output`` ("json_schema" for real judges:
    on Groq it is more reliable than tool calling for some models). A malformed verdict
    is retried up to ``attempts`` times in total.
    """

    def __init__(self, llm: BaseChatModel, method: str | None = None, attempts: int = 3) -> None:
        self._grader = (
            llm.with_structured_output(Verdict, method=method)
            if method
            else llm.with_structured_output(Verdict)
        )
        self.attempts = attempts
        self.failures = 0

    def _ask(self, prompt: ChatPromptTemplate, **values: str) -> bool | None:
        for attempt in range(1, self.attempts + 1):
            try:
                verdict = self._grader.invoke(prompt.format_messages(**values))
            except Exception as error:  # a broken judge call shouldn't stop the whole run
                print(f"  judge attempt {attempt} failed: {error}", file=sys.stderr)
                continue
            if isinstance(verdict, Verdict):
                return verdict.passed
        self.failures += 1
        return None

    def correct(self, question: str, reference: str, answer: str) -> bool | None:
        return self._ask(_CORRECTNESS, question=question, reference=reference, answer=answer)

    def faithful(self, answer: str, sources: Sequence[Document]) -> bool | None:
        return self._ask(_FAITHFULNESS, context=format_context(sources), answer=answer)


def _tokens(usage: dict[str, Any]) -> tuple[int, int]:
    return (
        sum(u.get("input_tokens", 0) for u in usage.values()),
        sum(u.get("output_tokens", 0) for u in usage.values()),
    )


def _cites_evidence(result: QAResult, evidence: Sequence[str]) -> bool:
    cited = [result.sources[c.source_id - 1].page_content for c in result.answer.citations]
    # Each element is a set of evidence indexes: test for non-empty sets, not for their
    # members (``any({0})`` is False, because evidence index 0 is falsy).
    return any(hits for hits in evidence_hits(cited, evidence))


class RetryCounter(logging.Handler):
    """Counts HTTP retries logged by the Groq / OpenAI SDKs (mostly 429 rate limits).

    A retried call includes the SDK's wait in its latency, so those questions are
    left out of the latency percentiles instead of being reported as model speed.
    """

    LOGGERS = ("groq._base_client", "openai._base_client")

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("Retrying request"):
            self.count += 1

    def __enter__(self) -> RetryCounter:
        for name in self.LOGGERS:
            logger = logging.getLogger(name)
            logger.addHandler(self)
            logger.setLevel(logging.INFO)
        return self

    def __exit__(self, *exc: object) -> None:
        for name in self.LOGGERS:
            logging.getLogger(name).removeHandler(self)


def evaluate_generation(
    questions: Sequence[Question], qa: QAChain, judge: Judge, pace_s: float = 0.0
) -> dict[str, Any]:
    """Answer and grade every question.

    ``pace_s`` waits between questions to stay under an API's tokens-per-minute limit
    (Groq's free tier allows 8,000 tokens per minute).
    """
    from langchain_core.callbacks import get_usage_metadata_callback

    rows = []
    for i, q in enumerate(questions):
        if pace_s and i:
            time.sleep(pace_s)
        start = time.perf_counter()
        with RetryCounter() as retries, get_usage_metadata_callback() as usage:
            result = qa.ask(q.question)
        latency_ms = (time.perf_counter() - start) * 1000
        input_tokens, output_tokens = _tokens(usage.usage_metadata)
        answer = result.answer
        answered = answer.answerable
        row: dict[str, Any] = {
            "id": q.id,
            "type": q.type,
            "expected_answerable": q.answerable,
            "answered": answered,
            "answer": answer.answer,
            "citations": len(answer.citations),
            "citations_valid": (
                bool(answer.citations)
                and not result.dropped_citations
                and not result.unverified_quotes
            )
            if answered
            else None,
            "cites_evidence": _cites_evidence(result, q.evidence)
            if answered and q.answerable
            else None,
            "correct": None,
            "faithful": None,
            "fallback": result.fallback,
            "latency_ms": round(latency_ms, 1),
            "rate_limit_retries": retries.count,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }
        if q.answerable:
            # A refusal of an answerable question counts as incorrect.
            row["correct"] = (
                judge.correct(q.question, q.reference_answer or "", answer.answer)
                if answered
                else False
            )
        if answered:
            row["faithful"] = judge.faithful(answer.answer, result.sources)
        print(f"  {q.id} answered={answered} correct={row['correct']} faithful={row['faithful']}")
        rows.append(row)

    answerable = [r for r in rows if r["expected_answerable"]]
    unanswerable = [r for r in rows if not r["expected_answerable"]]
    latencies = [r["latency_ms"] for r in rows if not r["rate_limit_retries"]]
    summary = {
        "answer_correctness": mean([r["correct"] for r in answerable]),
        "faithfulness": mean([r["faithful"] for r in rows if r["answered"]]),
        "citation_validity": mean([r["citations_valid"] for r in rows if r["answered"]]),
        "cites_evidence": mean([r["cites_evidence"] for r in answerable if r["answered"]]),
        "correct_refusal_rate": mean([not r["answered"] for r in unanswerable]),
        "false_refusal_rate": mean([not r["answered"] for r in answerable]),
        "fallback_rate": mean([r["fallback"] for r in rows]),
        "judge_failures": judge.failures,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_questions": len(latencies),
        "avg_input_tokens": mean([r["input_tokens"] for r in rows]),
        "avg_output_tokens": mean([r["output_tokens"] for r in rows]),
    }
    summary = {k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}
    return {"summary": summary, "questions": rows}


# --- reporting -------------------------------------------------------------------------


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=EVALS_DIR, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def git_commit() -> str | None:
    """The short hash of the checked-out commit, or None outside a git checkout."""
    out = _git("rev-parse", "--short", "HEAD")
    return out.strip() if out else None


def uncommitted_changes() -> list[str]:
    """Modified, staged or untracked files (gitignored files such as the models don't count).

    Results must describe a commit someone can check out, so the CLI refuses to run
    when this isn't empty.
    """
    out = _git("status", "--porcelain")
    return out.splitlines() if out else []


def run_metadata(
    settings: Settings, questions: Sequence[Question], corpus: Corpus, dataset: str = "fictional"
) -> dict:
    return {
        "dataset": dataset,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "commit": git_commit(),
        "python": platform.python_version(),
        "questions": len(questions),
        "answerable": sum(q.answerable for q in questions),
        "documents": len(corpus.files),
        "chunks": len(corpus.chunks),
        "embedding_model": settings.embedding_model,
        "reranker_model": settings.reranker_model if settings.rerank_enabled else None,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "retriever_k": settings.retriever_k,
        "llm_context_k": LLM_CONTEXT_K,
    }


def _fmt(value: Any, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.1%}" if percent else f"{value:,.1f}" if value >= 10 else f"{value:.3f}"
    return str(value)


def retrieval_markdown(meta: dict, retrieval: dict) -> str:
    summary = retrieval["summary"]
    metrics = list(next(iter(summary.values())))
    lines = [
        f"# Retrieval evaluation: {meta.get('dataset', 'fictional')} dataset",
        "",
        f"{meta['answerable']} answerable questions over {meta['documents']} documents "
        f"({meta['chunks']} chunks of {meta['chunk_size']} characters). Embeddings: "
        f"`{meta['embedding_model']}`, reranker: `{meta['reranker_model']}`. Each mode "
        f"returns {meta['retriever_k']} passages; the app sends the top "
        f"{meta['llm_context_k']} to the LLM. Run on {meta['date']}, commit `{meta['commit']}`.",
        "",
        "| Mode | " + " | ".join(metrics) + " |",
        "| --- |" + " ---: |" * len(metrics),
    ]
    for mode, values in summary.items():
        cells = [_fmt(values[m]) if "latency" in m else f"{values[m]:.3f}" for m in metrics]
        lines.append(f"| {mode} | " + " | ".join(cells) + " |")
    lines += ["", "## By question type (hybrid+rerank if available, else hybrid)", ""]
    mode = "hybrid+rerank" if "hybrid+rerank" in summary else "hybrid"
    rows = retrieval["questions"][mode]
    k = meta["llm_context_k"]
    lines += [
        f"| Type | Questions | hit@{k} | recall@{k} | MRR |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for qtype in dict.fromkeys(r["type"] for r in rows):
        group = [r for r in rows if r["type"] == qtype]
        lines.append(
            f"| {qtype} | {len(group)} | {mean([r[f'hit@{k}'] for r in group]):.3f} | "
            f"{mean([r[f'recall@{k}'] for r in group]):.3f} | "
            f"{mean([r['mrr'] for r in group]):.3f} |"
        )
    misses = [r["id"] for r in rows if not r[f"hit@{k}"]]
    lines += [
        "",
        f"Questions with no relevant passage in the top {k} ({mode}): "
        + (", ".join(misses) if misses else "none")
        + ".",
    ]
    return "\n".join(lines) + "\n"


def judge_settings(settings: Settings, judge_model: str | None) -> Settings:
    """Settings for the judge: same provider as the answers, a different model."""
    groq = settings.resolved_provider is LLMProvider.GROQ
    if judge_model is None:
        if not groq:
            # Ollama has no model we can assume is installed besides the answer model.
            print(
                "warning: no --judge-model given, so the answer model also judges",
                file=sys.stderr,
            )
            return settings
        judge_model = DEFAULT_GROQ_JUDGE
    field = "groq_model" if groq else "ollama_model"
    return settings.model_copy(update={field: judge_model})


def generation_markdown(meta: dict, generation: dict) -> str:
    s = generation["summary"]
    rows = [
        (
            "Answer correctness (LLM judge, answerable questions)",
            _fmt(s["answer_correctness"], True),
        ),
        ("Faithfulness (LLM judge, answered questions)", _fmt(s["faithfulness"], True)),
        (
            "Citation validity (cites a retrieved passage, quote found verbatim)",
            _fmt(s["citation_validity"], True),
        ),
        ("Cites a passage containing the evidence", _fmt(s["cites_evidence"], True)),
        ("Correct refusals (unanswerable questions)", _fmt(s["correct_refusal_rate"], True)),
        ("False refusals (answerable questions)", _fmt(s["false_refusal_rate"], True)),
        ("Malformed replies (fallback answer used)", _fmt(s["fallback_rate"], True)),
        ("Judge calls that failed after retries", str(s["judge_failures"])),
        (
            f"Latency p50 / p95 (ms, end to end; {s['latency_questions']} questions "
            "without rate-limit retries)",
            f"{_fmt(s['latency_p50_ms'])} / {_fmt(s['latency_p95_ms'])}",
        ),
        (
            "Tokens per question (input / output)",
            f"{_fmt(s['avg_input_tokens'])} / {_fmt(s['avg_output_tokens'])}",
        ),
    ]
    lines = [
        f"# Answer evaluation: {meta.get('dataset', 'fictional')} dataset",
        "",
        f"Answer model: `{meta['answer_model']}`. Judge model: `{meta['judge_model']}`"
        + (" (the same model)" if meta["answer_model"] == meta["judge_model"] else "")
        + f". {meta['questions']} questions "
        f"({meta['questions'] - meta['answerable']} unanswerable). Run on {meta['date']}, "
        f"commit `{meta['commit']}`.",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
        *[f"| {name} | {value} |" for name, value in rows],
    ]
    return "\n".join(lines) + "\n"


def write(name: str, data: dict, markdown: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n")
    (directory / f"{name}.md").write_text(markdown)
    print(f"wrote {directory / name}.json and .md")


# --- CLI -------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="fictional")
    parser.add_argument(
        "--generation", action="store_true", help="also evaluate answers (needs an LLM)"
    )
    parser.add_argument(
        "--pace", type=float, default=0.0, help="seconds to wait between questions (API limits)"
    )
    parser.add_argument(
        "--judge-model",
        help=f"model that grades the answers, on the same provider (Groq default: "
        f"{DEFAULT_GROQ_JUDGE})",
    )
    parser.add_argument("--no-rerank", action="store_true", help="skip the reranked modes")
    parser.add_argument("--output-dir", type=Path, help="default: evals/results/<dataset>/")
    parser.add_argument("--fail-under", type=float, help="minimum value of the gate metric")
    parser.add_argument("--gate-mode", default="hybrid+rerank")
    parser.add_argument("--gate-metric", default=f"recall@{LLM_CONTEXT_K}")
    args = parser.parse_args(argv)

    if git_commit() is None:
        print("error: run the eval from a git checkout, so results name a commit", file=sys.stderr)
        return 2
    changes = uncommitted_changes()
    if changes:
        print(
            "error: commit or stash your changes first, so the results describe a real "
            "commit:\n" + "\n".join(f"  {line}" for line in changes),
            file=sys.stderr,
        )
        return 2

    settings = Settings()  # .env and RAGBASE_* variables apply, as in the app
    dataset = DATASETS[args.dataset]
    output_dir = args.output_dir or RESULTS_DIR / args.dataset
    questions = load_dataset(dataset.questions)
    with tempfile.TemporaryDirectory() as tmp:
        embedder = FastEmbedder(settings.embedding_model, cache_dir=settings.models_dir)
        corpus = build_index(settings, dataset.corpus(Path(tmp)), embedder)
        missing = missing_evidence(questions, corpus.chunks)
        if missing:
            print("Evidence phrases not found in any chunk:", file=sys.stderr)
            print("\n".join(f"  {m}" for m in missing), file=sys.stderr)
            return 2
        reranker = (
            None
            if args.no_rerank
            else FlashRankReranker(settings.reranker_model, cache_dir=settings.models_dir)
        )
        meta = run_metadata(settings, questions, corpus, args.dataset)
        if reranker is None:
            meta["reranker_model"] = None

        print(f"Retrieval: {meta['answerable']} questions, {meta['chunks']} chunks")
        retrieval = evaluate_retrieval(
            questions,
            search_modes(corpus, settings, reranker),
            corpus.chunks,
            depth=settings.retriever_k,
        )
        write(
            "retrieval",
            {"meta": meta, **retrieval},
            retrieval_markdown(meta, retrieval),
            output_dir,
        )
        print(retrieval_markdown(meta, retrieval))

        if args.generation:
            from ragbase.model import create_llm, describe_llm
            from ragbase.pipeline import build_pipeline

            llm = create_llm(settings)
            pipeline = build_pipeline(corpus.files, settings, corpus.store, llm=llm)
            judge_config = judge_settings(settings, args.judge_model)
            judge = Judge(create_llm(judge_config), method="json_schema")
            meta = {
                **meta,
                "answer_model": describe_llm(settings),
                "judge_model": describe_llm(judge_config),
            }
            print(f"Generation with {meta['answer_model']}, judged by {meta['judge_model']}")
            generation = evaluate_generation(questions, pipeline.qa, judge, pace_s=args.pace)
            markdown = generation_markdown(meta, generation)
            write("generation", {"meta": meta, **generation}, markdown, output_dir)
            print(markdown)

    if args.fail_under is not None:
        value = retrieval["summary"].get(args.gate_mode, {}).get(args.gate_metric)
        if value is None:
            print(f"gate metric {args.gate_mode} {args.gate_metric} not found", file=sys.stderr)
            return 2
        if value < args.fail_under:
            print(f"FAIL: {args.gate_mode} {args.gate_metric} = {value:.3f} < {args.fail_under}")
            return 1
        print(f"OK: {args.gate_mode} {args.gate_metric} = {value:.3f} >= {args.fail_under}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
