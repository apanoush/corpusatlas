"""Unit tests for configuration loading and profile merging."""

from pathlib import Path

import pytest

from corpus_atlas.config import (
    ConfigError,
    _deep_merge,
    _with_suffix,
    expand_path,
    list_profiles,
    load_config,
    profiles_directory,
    resolve_config_path,
    user_config_path,
)


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


BASE = """\
[paths]
directories = ["base"]
patterns = ["*.md"]
db_path = "corpus_atlas.db"

[embedding]
model = "all-MiniLM-L6-v2"

[profiles.papers.paths]
directories = ["~/papers"]
patterns = ["*.pdf"]

[profiles.papers.preprocess]
steps = [{ op = "truncate", max_chars = 100 }]

[profiles.notes.paths]
directories = ["~/notes"]
db_path = "custom/notes.db"
"""


class TestDeepMerge:
    def test_nested_dicts_merge_recursively(self):
        assert _deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {
            "a": {"x": 1, "y": 3}
        }

    def test_lists_replace(self):
        assert _deep_merge({"p": ["a", "b"]}, {"p": ["c"]}) == {"p": ["c"]}

    def test_base_is_not_mutated(self):
        base = {"a": {"x": 1}}
        _deep_merge(base, {"a": {"x": 2}})
        assert base == {"a": {"x": 1}}


class TestWithSuffix:
    def test_inserts_before_extension(self):
        assert _with_suffix("corpus_atlas.db", "_papers") == "corpus_atlas_papers.db"
        assert _with_suffix("topic_map.html", "_notes") == "topic_map_notes.html"

    def test_handles_paths_and_missing_extension(self):
        assert _with_suffix("/data/a.db", "_x") == "/data/a_x.db"
        assert _with_suffix("noext", "_x") == "noext_x"


class TestProfiles:
    def test_no_profile_uses_top_level(self, tmp_path):
        config = load_config(_write(tmp_path, BASE))

        assert config.profile == ""
        assert config.paths.directories == ["base"]
        assert config.db_path.name == "corpus_atlas.db"

    def test_profile_overrides_paths_and_inherits_the_rest(self, tmp_path):
        config = load_config(_write(tmp_path, BASE), "papers")

        assert config.profile == "papers"
        assert config.paths.directories == ["~/papers"]
        assert config.paths.patterns == ["*.pdf"]
        assert config.embedding.model == "all-MiniLM-L6-v2"  # inherited

    def test_derived_db_path_when_profile_omits_it(self, tmp_path):
        config = load_config(_write(tmp_path, BASE), "papers")

        assert config.db_path.name == "corpus_atlas_papers.db"

    def test_explicit_db_path_is_respected(self, tmp_path):
        config = load_config(_write(tmp_path, BASE), "notes")

        assert config.db_path.name == "notes.db"
        assert config.db_path.parent.name == "custom"

    def test_derived_visualization_output(self, tmp_path):
        config = load_config(_write(tmp_path, BASE), "papers")

        assert config.visualization.output == "topic_map_papers.html"

    def test_preprocess_is_parsed(self, tmp_path):
        config = load_config(_write(tmp_path, BASE), "papers")

        assert config.preprocess.steps == [{"op": "truncate", "max_chars": 100}]

    def test_default_profile_is_used_when_unspecified(self, tmp_path):
        text = 'default_profile = "notes"\n' + BASE
        config = load_config(_write(tmp_path, text))

        assert config.profile == "notes"
        assert config.paths.directories == ["~/notes"]

    def test_explicit_profile_overrides_default(self, tmp_path):
        text = 'default_profile = "notes"\n' + BASE
        config = load_config(_write(tmp_path, text), "papers")

        assert config.profile == "papers"

    def test_unknown_profile_raises_with_available_list(self, tmp_path):
        path = _write(tmp_path, BASE)

        with pytest.raises(ConfigError, match="unknown profile 'missing'"):
            load_config(path, "missing")
        with pytest.raises(ConfigError, match="notes, papers"):
            load_config(path, "missing")

    def test_unknown_profile_when_none_configured(self, tmp_path):
        path = _write(tmp_path, "[paths]\ndirectories = ['.']\n")

        with pytest.raises(ConfigError, match="none configured"):
            load_config(path, "papers")


class TestListProfiles:
    def test_sorted_names(self, tmp_path):
        assert list_profiles(_write(tmp_path, BASE)) == ["notes", "papers"]

    def test_empty_when_absent(self, tmp_path):
        assert list_profiles(_write(tmp_path, "[paths]\n")) == []


def _write_profile(config_path: Path, name: str, text: str) -> Path:
    directory = config_path.parent / "profiles"
    directory.mkdir(exist_ok=True)
    path = directory / f"{name}.toml"
    path.write_text(text, encoding="utf-8")
    return path


class TestProfilesDirectory:
    def test_profile_file_is_discovered_and_inherits(self, tmp_path):
        path = _write(tmp_path, BASE)
        _write_profile(
            path,
            "reports",
            '[paths]\ndirectories = ["~/reports"]\npatterns = ["*.html"]\n',
        )

        config = load_config(path, "reports")

        assert config.profile == "reports"
        assert config.paths.directories == ["~/reports"]
        assert config.embedding.model == "all-MiniLM-L6-v2"  # inherited
        assert config.db_path.name == "corpus_atlas_reports.db"

    def test_inline_and_file_profiles_are_combined(self, tmp_path):
        path = _write(tmp_path, BASE)
        _write_profile(path, "reports", '[paths]\ndirectories = ["~/reports"]\n')

        assert list_profiles(path) == ["notes", "papers", "reports"]

    def test_missing_directory_is_not_an_error(self, tmp_path):
        path = _write(tmp_path, BASE)

        assert list_profiles(path) == ["notes", "papers"]
        assert load_config(path, "papers").profile == "papers"

    def test_duplicate_name_is_an_error(self, tmp_path):
        path = _write(tmp_path, BASE)
        _write_profile(path, "papers", '[paths]\ndirectories = ["~/other"]\n')

        with pytest.raises(ConfigError, match="defined both inline and under"):
            load_config(path, "papers")
        with pytest.raises(ConfigError, match="papers"):
            list_profiles(path)

    def test_profile_filename_must_be_an_identifier(self, tmp_path):
        path = _write(tmp_path, BASE)
        _write_profile(path, "bad name", "[paths]\n")

        with pytest.raises(ConfigError, match="simple identifier"):
            list_profiles(path)

    def test_profiles_dir_override_is_relative_to_the_config(self, tmp_path):
        text = 'profiles_dir = "custom"\n' + BASE
        path = _write(tmp_path, text)
        directory = tmp_path / "custom"
        directory.mkdir()
        (directory / "reports.toml").write_text(
            '[paths]\ndirectories = ["~/reports"]\n', encoding="utf-8"
        )

        config = load_config(path, "reports")

        assert config.paths.directories == ["~/reports"]

    def test_profiles_dir_override_absolute(self, tmp_path):
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "reports.toml").write_text(
            '[paths]\ndirectories = ["~/reports"]\n', encoding="utf-8"
        )
        path = _write(tmp_path, f'profiles_dir = "{elsewhere}"\n' + BASE)

        assert list_profiles(path) == ["notes", "papers", "reports"]

    def test_profiles_dir_that_is_a_file_is_an_error(self, tmp_path):
        (tmp_path / "not_a_dir").write_text("", encoding="utf-8")
        path = _write(tmp_path, 'profiles_dir = "not_a_dir"\n' + BASE)

        with pytest.raises(ConfigError, match="not a directory"):
            list_profiles(path)

    def test_profiles_directory_defaults_next_to_the_config(self, tmp_path):
        path = _write(tmp_path, "[paths]\n")

        assert profiles_directory(path, {}) == (tmp_path / "profiles").resolve()


class TestBackwardCompatibility:
    def test_existing_style_config_still_loads(self, tmp_path):
        text = (
            "[paths]\n"
            'directories = ["data"]\n'
            'patterns = ["*.pdf", "*.html", "*.md"]\n'
            "recursive = true\n"
            'db_path = "corpus_atlas.db"\n'
        )
        config = load_config(_write(tmp_path, text))

        assert config.paths.directories == ["data"]
        assert config.paths.recursive is True
        assert config.preprocess.steps == []
        assert config.preprocess.by_type == {}


def _source_body(
    *,
    kind: str = "database",
    db_path: str = "biblio.db",
    table: str = "papers",
    path_field: str = "file_path",
    title_field: str = "",
    paths: str = "absolute",
    info_fields: str = "[]",
    directories: str = '["."]',
) -> str:
    return (
        "[paths]\n"
        f"directories = {directories}\n"
        "\n[source]\n"
        f'kind = "{kind}"\n'
        f'db_path = "{db_path}"\n'
        f'table = "{table}"\n'
        f'path_field = "{path_field}"\n'
        f'title_field = "{title_field}"\n'
        f'paths = "{paths}"\n'
        f"info_fields = {info_fields}\n"
    )


class TestSourceConfig:
    def test_defaults_to_files(self, tmp_path):
        config = load_config(_write(tmp_path, "[paths]\ndirectories = ['.']\n"))

        assert config.source.kind == "files"
        assert config.source.paths == "absolute"
        assert config.source.info_fields == []

    def test_parses_a_database_source(self, tmp_path):
        config = load_config(
            _write(
                tmp_path,
                _source_body(
                    title_field="title",
                    paths="relative",
                    info_fields='["authors", "year"]',
                ),
            )
        )

        assert config.source.kind == "database"
        assert config.source.table == "papers"
        assert config.source.title_field == "title"
        assert config.source.paths == "relative"
        assert config.source.info_fields == ["authors", "year"]

    def test_invalid_kind(self, tmp_path):
        with pytest.raises(ConfigError, match="source.kind"):
            load_config(_write(tmp_path, _source_body(kind="sqlite")))

    def test_invalid_paths_mode(self, tmp_path):
        with pytest.raises(ConfigError, match="source.paths"):
            load_config(_write(tmp_path, _source_body(paths="mixed")))

    def test_database_source_requires_keys(self, tmp_path):
        with pytest.raises(ConfigError, match="source.table is required"):
            load_config(_write(tmp_path, _source_body(table="")))

    def test_relative_needs_exactly_one_directory(self, tmp_path):
        with pytest.raises(ConfigError, match="exactly one directory"):
            load_config(
                _write(
                    tmp_path,
                    _source_body(paths="relative", directories='["a", "b"]'),
                )
            )

    def test_invalid_identifier(self, tmp_path):
        with pytest.raises(ConfigError, match="simple SQL identifier"):
            load_config(_write(tmp_path, _source_body(table="papers; drop")))

    def test_invalid_info_field(self, tmp_path):
        with pytest.raises(ConfigError, match="info_fields"):
            load_config(_write(tmp_path, _source_body(info_fields='["bad name"]')))


class TestExpandPath:
    def test_expands_environment_variables(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CA_TEST_ROOT", str(tmp_path))

        assert expand_path("$CA_TEST_ROOT/papers") == tmp_path / "papers"
        assert expand_path("${CA_TEST_ROOT}/papers") == tmp_path / "papers"

    def test_expands_tilde(self):
        assert expand_path("~/x") == Path.home() / "x"

    def test_leaves_undefined_variables_in_place(self):
        assert expand_path("$CA_UNDEFINED_VARIABLE/x") == Path(
            "$CA_UNDEFINED_VARIABLE/x"
        )

    def test_db_path_and_directories_expand(self, tmp_path, monkeypatch):
        monkeypatch.setenv("CA_DATA", str(tmp_path))
        config = load_config(
            _write(
                tmp_path,
                '[paths]\ndirectories = ["$CA_DATA/docs"]\ndb_path = "$CA_DATA/x.db"\n',
            )
        )

        assert config.db_path == (tmp_path / "x.db").resolve()
        assert config.expanded_directories == [(tmp_path / "docs").resolve()]


class TestResolveConfigPath:
    def _isolate(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("CORPUS_ATLAS_CONFIG", raising=False)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))

    def test_explicit_path_wins(self, tmp_path, monkeypatch):
        self._isolate(monkeypatch, tmp_path)

        assert resolve_config_path(str(tmp_path / "my.toml")) == tmp_path / "my.toml"

    def test_environment_variable(self, tmp_path, monkeypatch):
        self._isolate(monkeypatch, tmp_path)
        monkeypatch.setenv("CORPUS_ATLAS_CONFIG", str(tmp_path / "env.toml"))

        assert resolve_config_path() == tmp_path / "env.toml"

    def test_user_config_directory(self, tmp_path, monkeypatch):
        self._isolate(monkeypatch, tmp_path)
        user = user_config_path()
        user.parent.mkdir(parents=True)
        user.write_text("")

        assert resolve_config_path() == user

    def test_user_config_wins_over_local(self, tmp_path, monkeypatch):
        self._isolate(monkeypatch, tmp_path)
        user = user_config_path()
        user.parent.mkdir(parents=True)
        user.write_text("")
        local = tmp_path / "config.toml"
        local.write_text("")

        assert resolve_config_path() == user

    def test_local_fallback(self, tmp_path, monkeypatch):
        self._isolate(monkeypatch, tmp_path)
        local = tmp_path / "config.toml"
        local.write_text("")

        assert resolve_config_path() == local

    def test_none_found_raises(self, tmp_path, monkeypatch):
        self._isolate(monkeypatch, tmp_path)

        with pytest.raises(ConfigError, match="no configuration file found"):
            resolve_config_path()

    def test_user_config_path_is_under_the_app_name(self):
        assert user_config_path().name == "config.toml"
        assert user_config_path().parent.name == "corpus-atlas"


IMAGE_PROFILE = """\
[paths]
directories = ["base"]
patterns = ["*.md"]
db_path = "corpus_atlas.db"

[embedding]
model = "all-MiniLM-L6-v2"

[profiles.art_references.paths]
directories = ["~/art"]
patterns = ["*.png"]

[profiles.art_references.embedding]
modality = "image"
model = "clip-ViT-B-32"
"""


class TestEmbeddingModality:
    def test_text_is_the_default(self, tmp_path):
        config = load_config(_write(tmp_path, BASE))

        assert config.embedding.modality == "text"
        assert config.embedding.text_model == ""

    def test_image_modality_defaults_a_text_model(self, tmp_path):
        config = load_config(_write(tmp_path, IMAGE_PROFILE), "art_references")

        assert config.embedding.modality == "image"
        assert config.embedding.model == "clip-ViT-B-32"
        assert config.embedding.text_model.endswith("clip-ViT-B-32-multilingual-v1")

    def test_explicit_text_model_is_respected(self, tmp_path):
        text = IMAGE_PROFILE + 'text_model = "custom/text"\n'
        config = load_config(_write(tmp_path, text), "art_references")

        assert config.embedding.text_model == "custom/text"

    def test_text_modality_ignores_text_model_default(self, tmp_path):
        text = '[embedding]\nmodality = "text"\n'
        config = load_config(_write(tmp_path, text))

        assert config.embedding.text_model == ""

    def test_invalid_modality(self, tmp_path):
        text = '[embedding]\nmodality = "audio"\n'
        with pytest.raises(ConfigError, match="embedding.modality"):
            load_config(_write(tmp_path, text))

    def test_reported_in_profiles_listing(self, tmp_path):
        assert "art_references" in list_profiles(_write(tmp_path, IMAGE_PROFILE))


class TestCaptioningConfig:
    def test_defaults(self, tmp_path):
        config = load_config(_write(tmp_path, "[paths]\n"))

        assert config.captioning.model == "Salesforce/blip-image-captioning-base"
        assert config.captioning.device == "cpu"

    def test_parsed_overrides(self, tmp_path):
        text = '[captioning]\nmodel = "other/captioner"\ndevice = "cuda"\n'
        config = load_config(_write(tmp_path, text))

        assert config.captioning.model == "other/captioner"
        assert config.captioning.device == "cuda"
