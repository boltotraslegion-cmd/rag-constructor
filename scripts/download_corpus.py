"""Download a small arXiv test corpus into corpus/ (P0.8 evaluation data).

One PDF per document_id referenced by datasets/scientific_manual_25.
corpus/ is gitignored; the downloaded files are local evaluation fixtures,
not repository content. Re-runnable: existing files are skipped.

Usage: .venv/Scripts/python scripts/download_corpus.py
"""

import ssl
import time
import urllib.request
from pathlib import Path

import arxiv
import certifi

OUT_DIR = Path(__file__).resolve().parent.parent / "corpus"

# document_id from the dataset -> arXiv query for a representative paper
DOCUMENT_QUERIES = {
    "thermodynamics.pdf": 'cat:physics.hist-ph AND abs:"second law of thermodynamics"',
    "classical-mechanics.pdf": 'cat:physics.class-ph AND abs:"harmonic oscillator"',
    "quantum-mechanics.pdf": 'cat:quant-ph AND abs:"uncertainty principle"',
    "real-analysis.pdf": 'cat:math.CA AND abs:"Cauchy sequence"',
    "linear-algebra.pdf": 'cat:math.RA AND abs:"eigenvalue"',
    "organic-chemistry.pdf": 'cat:physics.chem-ph AND abs:"organic reaction"',
    "physical-chemistry.pdf": 'cat:physics.chem-ph AND abs:"Gibbs free energy"',
    "algorithms.pdf": 'cat:cs.DS AND abs:"merge sort"',
    "operating-systems.pdf": 'cat:cs.OS AND abs:"deadlock"',
    "machine-learning.pdf": 'cat:cs.LG AND abs:"gradient descent"',
}


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    client = arxiv.Client(delay_seconds=3.0, num_retries=3)
    for document_id, query in DOCUMENT_QUERIES.items():
        dest = OUT_DIR / document_id
        if dest.is_file():
            print(f"skip {document_id} (already present)")
            continue
        search = arxiv.Search(
            query=query,
            max_results=1,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        paper = next(client.results(search), None)
        if paper is None:
            print(f"MISS {document_id}: no result for {query}")
            continue
        with urllib.request.urlopen(paper.pdf_url, context=ssl_context) as response:
            dest.write_bytes(response.read())
        print(f"saved {document_id} <- {paper.title} ({paper.get_short_id()})")
        time.sleep(3.5)


if __name__ == "__main__":
    main()
