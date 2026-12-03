"""Regression tests for the CLI orchestration helpers."""

from importlib.resources import files as resource_files

from typer.testing import CliRunner

from corpus_atlas.config import Config
from corpus_atlas.db import Database
from corpus_atlas.main import _require_image_deps, _run_extraction, app
from corpus_atlas.source import SourceDocument

runner = CliRunner()


def test_force_re_extracts_an_unchanged_file(tmp_path):
    """`run --force` must not short-circuit on the stored content hash."""
    note = tmp_path / "note.md"
    note.write_text("# Note\n\nBody text.", encoding="utf-8")

    config = Config()
    config.paths.db_path = str(tmp_path / "corpus.db")
    db = Database(config.db_path)
    documents = [SourceDocument(path=note)]

    assert _run_extraction(config, db, documents) == 1
    first = db.get_item(str(note))
    assert first is not None

    assert _run_extraction(config, db, documents) == 0
    unchanged = db.get_item(str(note))
    assert unchanged is not None
    assert unchanged["id"] == first["id"]

    assert _run_extraction(config, db, documents, force=True) == 1
    refreshed = db.get_item(str(note))
    assert refreshed is not None
    assert refreshed["id"] != first["id"]

    db.close()


def _packaged_template() -> str:
    return (
        resource_files("corpus_atlas")
        .joinpath("templates/config.toml")
        .read_text(encoding="utf-8")
    )


def test_init_config_writes_the_packaged_template(tmp_path):
    target = tmp_path / "nested" / "config.toml"

    result = runner.invoke(app, ["init-config", str(target)])

    assert result.exit_code == 0, result.output
    assert target.read_text(encoding="utf-8") == _packaged_template()
    assert "[paths].directories" in result.output


def test_init_config_refuses_to_overwrite(tmp_path):
    target = tmp_path / "config.toml"
    target.write_text("keep me", encoding="utf-8")

    result = runner.invoke(app, ["init-config", str(target)])

    assert result.exit_code == 1
    assert target.read_text(encoding="utf-8") == "keep me"


def test_init_config_force_overwrites(tmp_path):
    target = tmp_path / "config.toml"
    target.write_text("old", encoding="utf-8")

    result = runner.invoke(app, ["init-config", str(target), "--force"])

    assert result.exit_code == 0, result.output
    assert target.read_text(encoding="utf-8") == _packaged_template()


def test_init_config_defaults_to_the_user_config_path(tmp_path, monkeypatch):
    target = tmp_path / "xdg" / "corpusatlas" / "config.toml"
    monkeypatch.setattr("corpus_atlas.main.user_config_path", lambda: target)

    result = runner.invoke(app, ["init-config"])

    assert result.exit_code == 0, result.output
    assert target.is_file()


def test_image_profile_explains_the_missing_extra(tmp_path, monkeypatch):
    (tmp_path / "scan.png").write_bytes(b"")
    db_path = tmp_path / "corpus.db"
    config_path = tmp_path / "config.toml"
    config_path.write_text(
        f'[paths]\ndirectories = ["{tmp_path}"]\npatterns = ["*.png"]\n'
        f'db_path = "{db_path}"\n\n[embedding]\nmodality = "image"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr("corpus_atlas.main.find_spec", lambda name: None)

    result = runner.invoke(app, ["extract", "-c", str(config_path)])

    assert result.exit_code == 1
    assert "corpusatlas[image]" in result.output


def test_image_deps_guard_passes_when_torchvision_is_available(monkeypatch):
    monkeypatch.setattr("corpus_atlas.main.find_spec", lambda name: object())

    _require_image_deps()
