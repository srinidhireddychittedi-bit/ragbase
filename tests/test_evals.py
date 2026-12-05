"""The evaluation harness: metrics, dataset integrity, and a dry run with fakes.

No models are downloaded: the corpus is indexed with the hashing test embedder and
the LLM and judge are scripted fakes.
"""

import hashlib
import io
import logging
from pathlib import Path

import pytest

from evals import run_eval
from evals.corpus import DOCUMENTS, build_corpus
from evals.metrics import (
    evidence_hits,
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from evals.real import download
from evals.run_eval import (
    DATASETS,
    DEFAULT_GROQ_JUDGE,
    REAL_DATASET,
    Judge,
    RetryCounter,
    _cites_evidence,
    build_index,
    evaluate_generation,
    evaluate_retrieval,
    generation_markdown,
    judge_settings,
    load_dataset,
    missing_evidence,
    retrieval_markdown,
    run_metadata,
    search_modes,
)
from ragbase.chain import QAChain, validate_answer
from ragbase.config import Settings
from ragbase.retriever import Retriever, VectorSearcher
from ragbase.schemas import Answer, Citation
from tests.helpers import HashEmbedder, answer_reply, fake_model, tool_reply

# --- metrics ---------------------------------------------------------------------------


def test_evidence_hits_ignore_case_and_whitespace():
    passages = ["The  Battery\nlasts 34 minutes.", "nothing here", "34 MINUTES and E-214"]
    assert evidence_hits(passages, ["battery lasts 34", "e-214"]) == [{0}, set(), {1}]


def test_rank_metrics():
    hits = [set(), {0}, set(), {1}]  # evidence 0 at rank 2, evidence 1 at rank 4
    assert hit_at_k(hits, 1) == 0.0 and hit_at_k(hits, 2) == 1.0
    assert recall_at_k(hits, 2, 2) == 0.5 and recall_at_k(hits, 4, 2) == 1.0
    assert reciprocal_rank(hits) == 0.5
    assert reciprocal_rank([set(), set()]) == 0.0
    # Relevant at ranks 2 and 4 of 2 relevant passages: (1/log2(3) + 1/log2(5)) / (1 + 1/log2(3))
    assert ndcg_at_k(hits, 4, 2) == pytest.approx(0.6509, abs=1e-4)
    assert ndcg_at_k([{0}, {1}], 4, 2) == 1.0
    assert ndcg_at_k([set()], 4, 0) == 0.0


def test_summary_helpers():
    assert mean([1, None, 0, True]) == pytest.approx(2 / 3)
    assert mean([None]) is None
    assert percentile([10, 20, 30, 40], 50) == 25
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 50) is None


# --- dataset ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    settings = Settings(_env_file=None)
    return build_index(settings, build_corpus(tmp_path_factory.mktemp("corpus")), HashEmbedder())


def test_dataset_is_well_formed():
    questions = load_dataset()
    assert len(questions) >= 30
    assert len({q.id for q in questions}) == len(questions)
    unanswerable = [q for q in questions if not q.answerable]
    assert len(unanswerable) >= 5
    assert all(not q.evidence and q.reference_answer is None for q in unanswerable)
    assert all(q.evidence and q.reference_answer for q in questions if q.answerable)
    assert {q.type for q in questions} == {
        "fact",
        "paraphrase",
        "keyword",
        "multi_hop",
        "unanswerable",
    }


def test_every_evidence_phrase_is_in_the_indexed_corpus(corpus):
    """Labels must stay valid: each phrase has to survive PDF extraction and chunking."""
    assert len(corpus.files) == len(DOCUMENTS)
    texts = [c.page_content for c in corpus.chunks]
    for q in load_dataset():
        for phrase in q.evidence:
            assert any(evidence_hits(texts, [phrase])), f"{q.id}: {phrase!r} not in any chunk"


def test_missing_evidence_names_unknown_phrases(corpus):
    questions = [q for q in load_dataset() if q.id == "q01"]
    assert missing_evidence(questions, corpus.chunks) == []
    questions[0].evidence = ["27 days of paid annual leave", "no such phrase anywhere"]
    assert missing_evidence(questions, corpus.chunks) == ["q01: 'no such phrase anywhere'"]


def test_real_dataset_uses_the_same_format():
    assert set(DATASETS) == {"fictional", "real"}
    questions = load_dataset(REAL_DATASET)
    assert len(questions) >= 5
    assert len({q.id for q in questions}) == len(questions)
    assert all(not q.evidence and q.reference_answer is None for q in questions if not q.answerable)
    assert all(q.evidence and q.reference_answer for q in questions if q.answerable)
    assert {q.type for q in questions} <= {
        "fact",
        "paraphrase",
        "keyword",
        "multi_hop",
        "unanswerable",
    }


def test_real_sources_are_pinned():
    names = [s.name for s in download.SOURCES]
    assert len(names) == 10 and len(set(names)) == 10
    assert all(len(s.sha256) == 64 and s.url.startswith("https://") for s in download.SOURCES)
    assert all(s.license for s in download.SOURCES)


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _source(data: bytes) -> download.Source:
    digest = hashlib.sha256(data).hexdigest()
    return download.Source("doc.pdf", "Doc", "https://example.org/doc.pdf", digest, "CC0")


def test_fetch_saves_a_file_with_the_pinned_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: _Response(b"%PDF"))
    path = download.fetch(_source(b"%PDF"), tmp_path)
    assert path.read_bytes() == b"%PDF"

    # An identical copy on disk is reused without downloading.
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: 1 / 0)
    assert download.fetch(_source(b"%PDF"), tmp_path) == path


def test_fetch_rejects_a_changed_document(tmp_path, monkeypatch):
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: _Response(b"new"))
    with pytest.raises(download.DownloadError, match="has changed"):
        download.fetch(_source(b"old"), tmp_path)
    assert list(tmp_path.iterdir()) == []  # nothing half-written or wrong is kept


def test_corpus_pdfs_are_reproducible(tmp_path: Path, corpus):
    again = build_index(Settings(_env_file=None), build_corpus(tmp_path), HashEmbedder())
    assert again.hashes == corpus.hashes


# --- dry runs --------------------------------------------------------------------------


def test_retrieval_eval_dry_run(corpus):
    settings = Settings(_env_file=None)
    questions = load_dataset()
    result = evaluate_retrieval(
        questions, search_modes(corpus, settings, reranker=None), corpus.chunks
    )
    assert set(result["summary"]) == {"bm25", "vector", "hybrid"}
    for values in result["summary"].values():
        assert all(0.0 <= values[m] <= 1.0 for m in ("hit@1", "hit@4", "recall@4", "mrr"))
    # Keyword search on exact phrases should find most evidence even with a toy embedder.
    assert result["summary"]["bm25"]["hit@4"] > 0.7
    markdown = retrieval_markdown(run_metadata(settings, questions, corpus), result)
    assert "| hybrid |" in markdown


def test_generation_eval_dry_run(corpus):
    questions = [q for q in load_dataset() if q.id in ("q01", "q31")]  # answerable, not
    verdict = lambda passed: tool_reply("Verdict", {"reason": "ok", "passed": passed})  # noqa: E731
    llm = fake_model(
        answer_reply(
            "27 days [1].", citations=[{"source_id": 1, "file": "x", "page": 1, "quote": "27"}]
        ),
        verdict(True),  # correctness of q01
        verdict(False),  # faithfulness of q01
        answer_reply("Not in the documents.", citations=[], answerable=False),  # q31
    )
    qa = QAChain(llm, Retriever(VectorSearcher(corpus.store, corpus.hashes), k=4))
    result = evaluate_generation(questions, qa, Judge(llm))

    s = result["summary"]
    assert s["answer_correctness"] == 1.0
    assert s["faithfulness"] == 0.0
    assert s["correct_refusal_rate"] == 1.0
    assert s["false_refusal_rate"] == 0.0
    assert s["latency_p50_ms"] is not None
    q01, q31 = result["questions"]
    assert q31["correct"] is None and q31["faithful"] is None  # nothing to grade
    assert q01["citations"] == 1
    assert q01["rate_limit_retries"] == 0


def test_judge_retries_a_malformed_verdict():
    llm = fake_model(
        tool_reply("Verdict", {"reason": "forgot the verdict"}),  # invalid: no "passed"
        tool_reply("Verdict", {"passed": True}),
    )
    judge = Judge(llm)
    assert judge.correct("q", "ref", "answer") is True
    assert judge.failures == 0

    broken = Judge(fake_model(*[tool_reply("Verdict", {})] * 3))
    assert broken.correct("q", "ref", "answer") is None
    assert broken.failures == 1


def test_judge_model_defaults_to_a_different_groq_model():
    groq = Settings(_env_file=None, groq_api_key="test-key")
    assert judge_settings(groq, None).groq_model == DEFAULT_GROQ_JUDGE != groq.groq_model
    assert judge_settings(groq, "openai/gpt-oss-20b").groq_model == "openai/gpt-oss-20b"
    assert groq.groq_model == "openai/gpt-oss-120b"  # the answer settings are unchanged

    ollama = Settings(_env_file=None, llm_provider="ollama")
    assert judge_settings(ollama, None) is ollama  # nothing else to assume is installed
    assert judge_settings(ollama, "qwen3:8b").ollama_model == "qwen3:8b"


def test_generation_markdown_names_both_models():
    meta = {
        "dataset": "real",
        "questions": 5,
        "answerable": 4,
        "date": "2026-01-01",
        "commit": "abc1234",
        "answer_model": "Groq · a",
        "judge_model": "Groq · b",
    }
    summary = dict.fromkeys(
        [
            "answer_correctness",
            "faithfulness",
            "citation_validity",
            "cites_evidence",
            "correct_refusal_rate",
            "false_refusal_rate",
            "fallback_rate",
            "latency_p50_ms",
            "latency_p95_ms",
            "avg_input_tokens",
            "avg_output_tokens",
        ],
        1.0,
    ) | {"latency_questions": 5, "judge_failures": 0}
    markdown = generation_markdown(meta, {"summary": summary})
    assert "Answer model: `Groq · a`. Judge model: `Groq · b`." in markdown
    assert "(the same model)" in generation_markdown(
        {**meta, "judge_model": "Groq · a"}, {"summary": summary}
    )


def test_cites_evidence_counts_the_first_evidence_phrase(corpus):
    # Regression: evidence index 0 is falsy, so any({0}) wrongly said "not cited".
    passage = next(c for c in corpus.chunks if "27 days of paid annual leave" in c.page_content)
    answer = Answer(
        answer="27 days [1].",
        citations=[Citation(source_id=1, file="x", page=1, quote="27 days")],
        confidence="high",
        answerable=True,
    )
    result = validate_answer(answer, [passage])
    assert _cites_evidence(result, ["27 days of paid annual leave"])
    assert not _cites_evidence(result, ["E-214"])


def test_results_name_the_checked_out_commit(corpus):
    meta = run_metadata(Settings(_env_file=None), load_dataset(), corpus)
    assert meta["commit"] == run_eval.git_commit()
    assert meta["commit"] and len(meta["commit"]) >= 7


def test_cli_refuses_to_run_with_uncommitted_changes(monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "uncommitted_changes", lambda: [" M evals/dataset.jsonl"])
    monkeypatch.setattr(run_eval, "build_index", lambda *a: pytest.fail("must not index"))
    assert run_eval.main([]) == 2
    assert "evals/dataset.jsonl" in capsys.readouterr().err


def test_cli_refuses_to_run_outside_git(monkeypatch, capsys):
    monkeypatch.setattr(run_eval, "git_commit", lambda: None)
    assert run_eval.main([]) == 2
    assert "git checkout" in capsys.readouterr().err


def test_retry_counter_counts_sdk_retry_logs():
    log = logging.getLogger("groq._base_client")
    with RetryCounter() as retries:
        log.info("Retrying request to %s in %f seconds", "/chat/completions", 1.0)
        log.info("Sending HTTP Request")
    assert retries.count == 1
