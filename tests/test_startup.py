"""Guard the lazy-import design at the CLI boundary.

Importing `corpus_atlas.main` must not pull in the heavy native dependencies (torch,
transformers, sentence-transformers, umap, hdbscan, scikit-learn, pymupdf). If it does,
every lightweight command (`info`, `similar`, `extract`) pays several seconds before it
does any work. These tests check this in a fresh interpreter, because by the time they
run the current process already has everything loaded.
"""

import subprocess
import sys

HEAVY = (
    "torch",
    "transformers",
    "sentence_transformers",
    "umap",
    "hdbscan",
    "sklearn",
    "fitz",
)


def _heavy_loaded_after(module: str) -> set[str]:
    """Import `module` in a subprocess and report which heavy deps came with it."""
    code = (
        "import sys, importlib\n"
        f"importlib.import_module({module!r})\n"
        f"print(' '.join(m for m in {list(HEAVY)!r} if m in sys.modules))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return set(result.stdout.split())


def test_cli_module_pulls_in_no_heavy_dependency():
    assert _heavy_loaded_after("corpus_atlas.main") == set()


def test_retrieval_module_pulls_in_no_heavy_dependency():
    assert _heavy_loaded_after("corpus_atlas.retrieval") == set()


def test_detection_actually_works():
    """Guard against the two tests above passing vacuously."""
    loaded = _heavy_loaded_after("corpus_atlas.topic_modeler")
    assert "sklearn" in loaded
    assert "hdbscan" in loaded
