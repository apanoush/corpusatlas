"""Guard the packaging metadata and the configuration template shipped in the wheel."""

from __future__ import annotations

import tomllib
from importlib.resources import files
from pathlib import Path

from corpus_atlas.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _project() -> dict:
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        return tomllib.load(handle)["project"]


def packaged_template() -> str:
    """The config template as installed users read it."""
    return (
        files("corpus_atlas")
        .joinpath("templates/config.toml")
        .read_text(encoding="utf-8")
    )


def test_template_is_a_valid_configuration(tmp_path):
    target = tmp_path / "config.toml"
    target.write_text(packaged_template(), encoding="utf-8")

    config = load_config(target)

    assert config.paths.patterns == ["*.pdf", "*.html", "*.md"]
    assert config.embedding.model == "all-MiniLM-L6-v2"
    assert config.visualization.output == "topic_map.html"


def test_template_matches_the_example_configuration():
    """One content, two locations: the wheel copy and the repository example."""
    example = (REPO_ROOT / "examples" / "config" / "config.toml").read_text(
        encoding="utf-8"
    )

    assert packaged_template() == example


def test_base_install_does_not_pull_the_image_stack():
    """torchvision arrives only through the `image` extra, not the base install."""
    project = _project()

    assert "sentence-transformers>=3.0" in project["dependencies"]
    assert not any(
        "sentence-transformers[image]" in dep for dep in project["dependencies"]
    )
    assert project["optional-dependencies"]["image"] == [
        "sentence-transformers[image]>=3.0"
    ]


def test_license_metadata_is_the_spdx_expression():
    project = _project()

    assert project["license"] == "AGPL-3.0-only"
    assert project["license-files"] == ["LICENSE"]
