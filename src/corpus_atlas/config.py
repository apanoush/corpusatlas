from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import platformdirs

from corpus_atlas.thumbnails import DEFAULT_MAX_EDGE

#: A simple SQL identifier, used to validate names taken from configuration.
IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: Application name used for the platform config directory.
APP_NAME = "corpus-atlas"

#: Accepted values for `embedding.modality`: what the embedder consumes.
MODALITIES = ("text", "image")

#: Text encoder aligned to the image embeddings of ``clip-ViT-B-32``. Image profiles
#: embed their search queries with it, in the same vector space as the image vectors.
DEFAULT_IMAGE_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"


class ConfigError(ValueError):
    """Raised when the configuration file is invalid or names a missing profile."""


def expand_path(value: str) -> Path:
    """Expand environment variables and ``~`` in a configured path.

    The counterpart of Rust's ``shellexpand``. Undefined variables are left in place,
    which then surfaces later as a missing file rather than being silently dropped.
    """
    return Path(os.path.expandvars(value)).expanduser()


@dataclass
class PathsConfig:
    directories: list[str] = field(default_factory=lambda: ["."])
    patterns: list[str] = field(default_factory=lambda: ["*.pdf", "*.html", "*.md"])
    recursive: bool = True
    db_path: str = "corpus_atlas.db"


@dataclass
class EmbeddingConfig:
    model: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    device: str = "cpu"
    #: What the embedder consumes: "text" (default) or "image". Drives extraction,
    #: hashing, and which encoder the pipeline uses for the corpus.
    modality: str = "text"
    #: Text encoder aligned to `model` for image profiles (search queries). Ignored
    #: for text profiles.
    text_model: str = ""


@dataclass
class TopicModelingConfig:
    min_topic_size: int = 5
    min_samples: int = 1
    cluster_selection_method: str = "eom"
    n_neighbors: int = 15
    n_components: int = 5
    umap_metric: str = "cosine"
    umap_random_state: int = 42
    extra_stopwords: list[str] = field(default_factory=list)


@dataclass
class LLMConfig:
    provider: str = "huggingface"
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "cpu"
    cache_dir: str = ""


@dataclass
class VisualizationConfig:
    output: str = "topic_map.html"
    min_label_size: int = 15
    #: Embed a small preview of each image document so the hover card can show it. Only
    #: has an effect when the corpus contains image files.
    thumbnails: bool = True
    #: Longest edge of an embedded thumbnail, in pixels.
    thumbnail_size: int = DEFAULT_MAX_EDGE


@dataclass
class CaptioningConfig:
    """Captioner for image-modality profiles: turns an image into its `content_text`."""

    model: str = "Salesforce/blip-image-captioning-base"
    device: str = "cpu"


@dataclass
class PreprocessConfig:
    """Ordered text-cleanup steps, optionally specialised per file extension."""

    steps: list[dict[str, Any]] = field(default_factory=list)
    by_type: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


@dataclass
class SourceConfig:
    """Where a profile's documents come from: the filesystem or an external SQLite DB."""

    kind: str = "files"  # "files" | "database"
    db_path: str = ""
    table: str = ""
    path_field: str = ""
    title_field: str = ""
    #: How paths in an external database are interpreted: "absolute" | "relative".
    paths: str = "absolute"
    info_fields: list[str] = field(default_factory=list)


@dataclass
class Config:
    paths: PathsConfig = field(default_factory=PathsConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    topic_modeling: TopicModelingConfig = field(default_factory=TopicModelingConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    captioning: CaptioningConfig = field(default_factory=CaptioningConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    source: SourceConfig = field(default_factory=SourceConfig)
    #: Name of the active profile, or "" when running the top-level configuration.
    profile: str = ""

    @property
    def db_path(self) -> Path:
        return expand_path(self.paths.db_path).resolve()

    @property
    def expanded_directories(self) -> list[Path]:
        return [expand_path(d).resolve() for d in self.paths.directories]


def _nested_get(raw: dict[str, Any], *keys: str, default: Any = None) -> Any:
    d = raw
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` into `base`. Lists and scalars replace."""
    result = dict(base)
    for key, value in override.items():
        existing = result.get(key)
        if isinstance(value, dict) and isinstance(existing, dict):
            result[key] = _deep_merge(existing, value)
        else:
            result[key] = value
    return result


def _with_suffix(value: str, suffix: str) -> str:
    """Insert `suffix` before a path's extension: corpus_atlas.db -> corpus_atlas_x.db."""
    path = Path(value)
    return str(path.with_name(f"{path.stem}{suffix}{path.suffix}"))


def profiles_directory(path: str | Path, raw: dict[str, Any]) -> Path:
    """The directory holding profile files, resolved from ``profiles_dir``.

    Defaults to a ``profiles/`` directory next to the configuration file, so the normal
    personal config reads ``~/.config/corpus-atlas/profiles/`` and a ``-c ./config.toml``
    dev config reads ``./profiles/``. A configured value that is relative resolves against
    the configuration file's directory rather than the process working directory.
    """
    config_path = Path(path)
    configured = raw.get("profiles_dir") or ""
    if not configured:
        return (config_path.parent / "profiles").resolve()

    directory = expand_path(configured)
    if not directory.is_absolute():
        directory = config_path.parent / directory
    return directory.resolve()


def _read_profile_files(directory: Path) -> dict[str, dict[str, Any]]:
    """Read the ``*.toml`` profile files in a directory, keyed by filename stem."""
    if not directory.exists():
        return {}
    if not directory.is_dir():
        raise ConfigError(f"profiles_dir {directory} is not a directory")

    profiles: dict[str, dict[str, Any]] = {}
    for file in sorted(directory.glob("*.toml")):
        name = file.stem
        if not IDENTIFIER_RE.match(name):
            raise ConfigError(
                f"profile file {file} must be named after a simple identifier, "
                f"got {name!r}"
            )
        profiles[name] = _read_toml(file)
    return profiles


def _collect_profiles(
    path: str | Path, raw: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Combine inline ``[profiles.<name>]`` tables with profile files on disk."""
    inline = raw.get("profiles") or {}
    if not isinstance(inline, dict):
        raise ConfigError("the 'profiles' section must be a table of named profiles")

    directory = profiles_directory(path, raw)
    from_files = _read_profile_files(directory)
    duplicated = sorted(set(inline) & set(from_files))
    if duplicated:
        names = ", ".join(duplicated)
        raise ConfigError(
            f"profile(s) defined both inline and under {directory}: {names}"
        )

    return {**from_files, **inline}


def list_profiles(path: str | Path) -> list[str]:
    """Return the names of the profiles defined for a configuration file.

    Profiles come from inline ``[profiles.<name>]`` tables and from the ``*.toml`` files
    in the profiles directory (see :func:`profiles_directory`).
    """
    return sorted(_collect_profiles(path, _read_toml(path)))


def user_config_path() -> Path:
    """The platform configuration file for this application.

    On Linux this is ``$XDG_CONFIG_HOME/corpus-atlas/config.toml`` (usually
    ``~/.config/corpus-atlas/config.toml``).
    """
    return Path(platformdirs.user_config_dir(APP_NAME)) / "config.toml"


def resolve_config_path(explicit: str = "") -> Path:
    """Find the configuration file to use.

    Precedence: the explicit ``--config`` value, then ``$CORPUS_ATLAS_CONFIG``, then the
    platform configuration directory, then ``./config.toml``. An unknown path is not
    validated here; :func:`load_config` reports a missing file.
    """
    if explicit:
        return expand_path(explicit).resolve()

    from_env = os.environ.get("CORPUS_ATLAS_CONFIG")
    if from_env:
        return expand_path(from_env).resolve()

    candidates = [user_config_path(), Path("config.toml")]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = ", ".join(str(candidate) for candidate in candidates)
    raise ConfigError(
        "no configuration file found; pass --config PATH, set CORPUS_ATLAS_CONFIG, "
        f"or create one of: {searched}"
    )


def load_config(path: str | Path, profile: str | None = None) -> Config:
    """Load a configuration file, optionally overlaying a named profile.

    Top-level sections are shared defaults; a profile is deep-merged over them. Profiles
    are declared inline under ``profiles.<name>`` or as ``<name>.toml`` files in the
    profiles directory (see :func:`profiles_directory`). When no profile is requested,
    ``default_profile`` from the file is used if present. A profile that does not set
    ``db_path`` or ``visualization.output`` gets values derived from the base ones, so
    profiles never share a database or a map.
    """
    raw = _read_toml(path)
    profiles = _collect_profiles(path, raw)

    name = profile or raw.get("default_profile") or ""
    if name and name not in profiles:
        available = ", ".join(sorted(profiles)) or "none configured"
        raise ConfigError(f"unknown profile {name!r} (available: {available})")

    base = {
        key: value
        for key, value in raw.items()
        if key not in ("profiles", "profiles_dir")
    }
    merged = _deep_merge(base, profiles.get(name, {})) if name else base
    if name:
        merged = _apply_profile_defaults(merged, profiles.get(name, {}), name)

    return _build_config(merged, name)


def _apply_profile_defaults(
    merged: dict[str, Any], profile_table: dict[str, Any], name: str
) -> dict[str, Any]:
    """Derive per-profile artefacts when the profile does not set them explicitly."""
    if _nested_get(profile_table, "paths", "db_path", default=None) is None:
        base_db = _nested_get(merged, "paths", "db_path", default="corpus_atlas.db")
        merged.setdefault("paths", {})["db_path"] = _with_suffix(base_db, f"_{name}")
    if _nested_get(profile_table, "visualization", "output", default=None) is None:
        base_output = _nested_get(
            merged, "visualization", "output", default="topic_map.html"
        )
        merged.setdefault("visualization", {})["output"] = _with_suffix(
            base_output, f"_{name}"
        )
    return merged


def _build_config(raw: dict[str, Any], profile: str) -> Config:
    modality = _nested_get(raw, "embedding", "modality", default="text")
    text_model = _nested_get(raw, "embedding", "text_model", default="")
    if modality == "image" and not text_model:
        # Image profiles need an aligned text encoder for queries and captions; default
        # to the multilingual CLIP text tower rather than requiring it in every file.
        text_model = DEFAULT_IMAGE_TEXT_MODEL

    config = Config(
        paths=PathsConfig(
            directories=_nested_get(raw, "paths", "directories", default=["."]),
            patterns=_nested_get(
                raw, "paths", "patterns", default=["*.pdf", "*.html", "*.md"]
            ),
            recursive=_nested_get(raw, "paths", "recursive", default=True),
            db_path=_nested_get(raw, "paths", "db_path", default="corpus_atlas.db"),
        ),
        embedding=EmbeddingConfig(
            model=_nested_get(raw, "embedding", "model", default="all-MiniLM-L6-v2"),
            batch_size=_nested_get(raw, "embedding", "batch_size", default=32),
            device=_nested_get(raw, "embedding", "device", default="cpu"),
            modality=modality,
            text_model=text_model,
        ),
        topic_modeling=TopicModelingConfig(
            min_topic_size=_nested_get(
                raw, "topic_modeling", "min_topic_size", default=5
            ),
            min_samples=_nested_get(raw, "topic_modeling", "min_samples", default=1),
            cluster_selection_method=_nested_get(
                raw, "topic_modeling", "cluster_selection_method", default="eom"
            ),
            n_neighbors=_nested_get(raw, "topic_modeling", "n_neighbors", default=15),
            n_components=_nested_get(raw, "topic_modeling", "n_components", default=5),
            umap_metric=_nested_get(
                raw, "topic_modeling", "umap_metric", default="cosine"
            ),
            umap_random_state=_nested_get(
                raw, "topic_modeling", "umap_random_state", default=42
            ),
            extra_stopwords=_nested_get(
                raw, "topic_modeling", "extra_stopwords", default=[]
            )
            or [],
        ),
        llm=LLMConfig(
            provider=_nested_get(raw, "llm", "provider", default="huggingface"),
            model_name=_nested_get(
                raw, "llm", "model_name", default="Qwen/Qwen2.5-0.5B-Instruct"
            ),
            device=_nested_get(raw, "llm", "device", default="cpu"),
            cache_dir=_nested_get(raw, "llm", "cache_dir", default=""),
        ),
        visualization=VisualizationConfig(
            output=_nested_get(
                raw, "visualization", "output", default="topic_map.html"
            ),
            min_label_size=_nested_get(
                raw, "visualization", "min_label_size", default=15
            ),
            thumbnails=_nested_get(raw, "visualization", "thumbnails", default=True),
            thumbnail_size=_nested_get(
                raw, "visualization", "thumbnail_size", default=DEFAULT_MAX_EDGE
            ),
        ),
        captioning=CaptioningConfig(
            model=_nested_get(
                raw,
                "captioning",
                "model",
                default="Salesforce/blip-image-captioning-base",
            ),
            device=_nested_get(raw, "captioning", "device", default="cpu"),
        ),
        preprocess=PreprocessConfig(
            steps=_nested_get(raw, "preprocess", "steps", default=[]) or [],
            by_type=_nested_get(raw, "preprocess", "by_type", default={}) or {},
        ),
        source=SourceConfig(
            kind=_nested_get(raw, "source", "kind", default="files"),
            db_path=_nested_get(raw, "source", "db_path", default=""),
            table=_nested_get(raw, "source", "table", default=""),
            path_field=_nested_get(raw, "source", "path_field", default=""),
            title_field=_nested_get(raw, "source", "title_field", default=""),
            paths=_nested_get(raw, "source", "paths", default="absolute"),
            info_fields=_nested_get(raw, "source", "info_fields", default=[]) or [],
        ),
        profile=profile,
    )
    _validate_source(config.source, config.paths, profile)
    _validate_embedding(config.embedding, profile)
    return config


def _validate_embedding(embedding: EmbeddingConfig, profile: str) -> None:
    """Validate the embedding modality, raising ConfigError with a located message."""
    where = f"profile {profile!r}" if profile else "configuration"
    if embedding.modality not in MODALITIES:
        allowed = " or ".join(repr(m) for m in MODALITIES)
        raise ConfigError(
            f"{where}: embedding.modality must be {allowed}, got {embedding.modality!r}"
        )


def _validate_source(source: SourceConfig, paths: PathsConfig, profile: str) -> None:
    """Validate the document source, raising ConfigError with a located message."""
    where = f"profile {profile!r}" if profile else "configuration"
    if source.kind not in ("files", "database"):
        raise ConfigError(
            f"{where}: source.kind must be 'files' or 'database', got {source.kind!r}"
        )
    if source.paths not in ("absolute", "relative"):
        raise ConfigError(
            f"{where}: source.paths must be 'absolute' or 'relative', got {source.paths!r}"
        )
    if source.kind != "database":
        return

    for key, value in (
        ("db_path", source.db_path),
        ("table", source.table),
        ("path_field", source.path_field),
    ):
        if not value:
            raise ConfigError(
                f"{where}: source.{key} is required when source.kind = 'database'"
            )
    for key, value in (
        ("table", source.table),
        ("path_field", source.path_field),
        ("title_field", source.title_field),
    ):
        if value and not IDENTIFIER_RE.match(value):
            raise ConfigError(
                f"{where}: source.{key} must be a simple SQL identifier, got {value!r}"
            )
    for field_name in source.info_fields:
        if not IDENTIFIER_RE.match(field_name):
            raise ConfigError(
                f"{where}: source.info_fields entries must be simple SQL identifiers, "
                f"got {field_name!r}"
            )
    if source.paths == "relative" and len(paths.directories) != 1:
        raise ConfigError(
            f"{where}: source.paths = 'relative' needs exactly one directory to resolve "
            f"against, but {len(paths.directories)} are configured"
        )


def _read_toml(path: str | Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        return tomllib.load(f)
