"""Download the real-document benchmark corpus: 10 public, freely licensed PDFs.

    python -m evals.real.download            # into evals/real/pdfs/ (gitignored)

The PDFs are not committed. Each source is pinned by URL and SHA-256, so every run
indexes exactly the same bytes; a file that changed upstream is rejected rather than
silently giving different results. Files already present with the right hash are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

PDF_DIR = Path(__file__).resolve().parent / "pdfs"
USER_AGENT = "ragbase-eval-downloader/1.0"


@dataclass(frozen=True)
class Source:
    name: str  # file name in the corpus (questions refer to documents by content, not name)
    title: str
    url: str
    sha256: str
    license: str


SOURCES = (
    # Research papers on arXiv under Creative Commons licenses (pinned versions).
    Source(
        "self_rag.pdf",
        "Asai et al., Self-RAG: Learning to Retrieve, Generate, and Critique (2023)",
        "https://arxiv.org/pdf/2310.11511v1",
        "d9eaa1398abac0df67a9d0933a5bf8b6d9d83d2e72da2a486073cd842dd52978",
        "CC BY 4.0",
    ),
    Source(
        "ragas.pdf",
        "Es et al., Ragas: Automated Evaluation of Retrieval Augmented Generation (2023)",
        "https://arxiv.org/pdf/2309.15217v2",
        "6c24762a3f277fd120ed1adf34b01420ecf92f18ff6d1b5435fa0a09cb804ecb",
        "CC BY 4.0",
    ),
    Source(
        "raptor.pdf",
        "Sarthi et al., RAPTOR: Recursive Abstractive Processing for Tree-Organized "
        "Retrieval (2024)",
        "https://arxiv.org/pdf/2401.18059v1",
        "01319e2e6e6ecfd504ee1bbda41d023f9e060bd3505ab3c161baa1d6d696cf75",
        "CC BY 4.0",
    ),
    Source(
        "beir.pdf",
        "Thakur et al., BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of "
        "Information Retrieval Models (2021)",
        "https://arxiv.org/pdf/2104.08663v4",
        "1925755aeb627123d1a63c66f02e5aa2432f7e92751a02bea7c8c3b6bbb6ec33",
        "CC BY-SA 4.0",
    ),
    Source(
        "sentence_bert.pdf",
        "Reimers & Gurevych, Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks (2019)",
        "https://arxiv.org/pdf/1908.10084v1",
        "92366d22fc0521350d6cbe0ad72bcee754f90e88181d7b4a8e2adb1e7e594fec",
        "CC BY-SA 4.0",
    ),
    # U.S. government publications: works of the U.S. federal government are not
    # subject to copyright in the United States (17 U.S.C. 105).
    Source(
        "nist_ai_rmf.pdf",
        "NIST AI 100-1, Artificial Intelligence Risk Management Framework (AI RMF 1.0)",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf",
        "7576edb531d9848825814ee88e28b1795d3a84b435b4b797d3670eafdc4a89f1",
        "U.S. government work (public domain in the U.S.)",
    ),
    Source(
        "nist_genai_profile.pdf",
        "NIST AI 600-1, AI RMF: Generative Artificial Intelligence Profile",
        "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf",
        "6e73620ab6b64e90ef2c04bf0e0d6246185a2f4b1b13cab0df494496cff89b6a",
        "U.S. government work (public domain in the U.S.)",
    ),
    Source(
        "nist_sp_800_63b.pdf",
        "NIST SP 800-63B, Digital Identity Guidelines: Authentication and Lifecycle Management",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf",
        "ccfce7510a1267933f912d023306c6e7d485f21be63d271108b61aad6139127e",
        "U.S. government work (public domain in the U.S.)",
    ),
    Source(
        "nist_sp_1270.pdf",
        "NIST SP 1270, Towards a Standard for Identifying and Managing Bias in AI",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.1270.pdf",
        "334042ba11ed24d7446cc31967e6e1eb4921f50a17eec4eb14ef1bff078f1e09",
        "U.S. government work (public domain in the U.S.)",
    ),
    Source(
        "faa_remote_pilot_study_guide.pdf",
        "FAA-G-8082-22, Remote Pilot – Small Unmanned Aircraft Systems Study Guide",
        "https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/"
        "aviation/remote_pilot_study_guide.pdf",
        "55d0e7772ecd16dc201f21b0286f9d7777f67e894a97a9b074fa27464903e05f",
        "U.S. government work (public domain in the U.S.)",
    ),
)


class DownloadError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(source: Source, dest: Path, timeout: float = 120) -> Path:
    """Download one source into ``dest`` unless an identical copy is already there."""
    path = dest / source.name
    if path.exists() and sha256_of(path) == source.sha256:
        return path
    request = urllib.request.Request(source.url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != source.sha256:
        raise DownloadError(
            f"{source.name}: downloaded file has SHA-256 {digest}, expected {source.sha256}. "
            f"The document at {source.url} has changed; update the pin (and re-check the "
            "questions' evidence) before comparing results."
        )
    dest.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)  # never leave a half-written PDF under the final name
    return path


def download_all(dest: Path = PDF_DIR, sources: Sequence[Source] = SOURCES) -> list[Path]:
    paths = []
    for source in sources:
        path = fetch(source, dest)
        print(f"  {source.name} ({path.stat().st_size / 1e6:.1f} MB) - {source.license}")
        paths.append(path)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, default=PDF_DIR, help="where to save the PDFs")
    args = parser.parse_args(argv)
    print(f"Downloading {len(SOURCES)} PDFs into {args.dir}")
    try:
        download_all(args.dir)
    except (DownloadError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
