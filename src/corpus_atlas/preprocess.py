"""Declarative text preprocessing applied between extraction and embedding.

Rules live in configuration (``[preprocess]`` and ``[profiles.<name>.preprocess]``) as
an ordered list of steps, optionally specialised per file extension. The pipeline is
intentionally small and pure: :func:`build_preprocessor` compiles the rules once and
returns a ``(text, extension) -> str | None`` callable, where ``None`` means "drop this
document".

Because the extraction cache hashes the *processed* text, editing a rule invalidates the
affected documents and triggers re-embedding rather than silently reusing stale vectors.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from corpus_atlas.config import PreprocessConfig
from corpus_atlas.extractor import _strip_frontmatter

#: The ops accepted in a step's ``op`` key.
OPS: tuple[str, ...] = (
    "strip_frontmatter",
    "keep_abstract",
    "take_section",
    "drop_to_end",
    "regex_replace",
    "truncate",
)

#: Headings that introduce an abstract: English and French, case-insensitive, anchored to
#: the start of a line. A trailing colon, dash or full stop is consumed, and the heading
#: must be alone on its line or followed by that punctuation, so a section titled
#: "Abstract Algebra" is not mistaken for an abstract.
ABSTRACT_START_PATTERN = (
    r"(?im)^[ \t]*(?:abstract|résumé|resume)\b[ \t]*"
    r"(?:[:.\u2013\u2014-][ \t]*|(?=$))"
)

#: Headings that end an abstract: the introduction, a keyword list, or the first numbered
#: or roman-numeral section heading.
ABSTRACT_STOP_PATTERN = (
    r"(?im)^[ \t]*(?:"
    r"(?:introduction|keywords?|index[ \t]+terms|mots[- ]cl[eé]s|"
    r"ccs[ \t]+concepts|acm[ \t]+reference[ \t]+format)\b"
    r"|\d+[.)]?[ \t]+\S"
    r"|[IVXLC]+\.[ \t]+\S"
    r")"
)


class PreprocessError(ValueError):
    """Raised when a preprocessing rule is malformed."""


@dataclass(frozen=True)
class _CompiledStep:
    op: str
    start: re.Pattern[str] | None = None
    stop: re.Pattern[str] | None = None
    pattern: re.Pattern[str] | None = None
    replacement: str = ""
    max_chars: int = 0
    on_missing: str = "keep"


def compile_steps(
    steps: list[dict[str, Any]], where: str = "preprocess.steps"
) -> list[_CompiledStep]:
    """Validate and compile a list of step tables, raising `PreprocessError` on error."""
    if not isinstance(steps, list):
        raise PreprocessError(f"{where}: expected a list of steps")
    return [_compile_step(step, f"{where}[{i}]") for i, step in enumerate(steps)]


def _compile_step(step: Any, where: str) -> _CompiledStep:
    if not isinstance(step, dict):
        raise PreprocessError(f"{where}: each step must be a table")
    op = step.get("op")
    if op not in OPS:
        raise PreprocessError(
            f"{where}: unknown op {op!r}; expected one of {', '.join(OPS)}"
        )

    if op == "strip_frontmatter":
        return _CompiledStep(op=op)

    if op == "keep_abstract":
        on_missing = step.get("on_missing", "drop")
        if on_missing not in ("keep", "drop"):
            raise PreprocessError(f"{where}: on_missing must be 'keep' or 'drop'")
        return _CompiledStep(
            op=op,
            start=_compile_regex(step, "start", where, required=False)
            or re.compile(ABSTRACT_START_PATTERN),
            stop=_compile_regex(step, "stop", where, required=False)
            or re.compile(ABSTRACT_STOP_PATTERN),
            on_missing=on_missing,
        )

    if op == "take_section":
        on_missing = step.get("on_missing", "keep")
        if on_missing not in ("keep", "drop"):
            raise PreprocessError(f"{where}: on_missing must be 'keep' or 'drop'")
        return _CompiledStep(
            op=op,
            start=_compile_regex(step, "start", where, required=True),
            stop=_compile_regex(step, "stop", where, required=False),
            on_missing=on_missing,
        )

    if op == "drop_to_end":
        return _CompiledStep(
            op=op, start=_compile_regex(step, "start", where, required=True)
        )

    if op == "regex_replace":
        return _CompiledStep(
            op=op,
            pattern=_compile_regex(step, "pattern", where, required=True),
            replacement=str(step.get("replacement", "")),
        )

    max_chars = step.get("max_chars")
    if not isinstance(max_chars, int) or max_chars <= 0:
        raise PreprocessError(f"{where}: truncate needs a positive integer max_chars")
    return _CompiledStep(op=op, max_chars=max_chars)


def _compile_regex(
    step: dict[str, Any], key: str, where: str, *, required: bool
) -> re.Pattern[str] | None:
    value = step.get(key)
    if value is None:
        if required:
            raise PreprocessError(f"{where}: missing required key {key!r}")
        return None
    if not isinstance(value, str):
        raise PreprocessError(f"{where}: {key!r} must be a string")
    try:
        return re.compile(value)
    except re.error as exc:
        raise PreprocessError(f"{where}: invalid regex for {key!r}: {exc}") from exc


def run_steps(text: str, steps: list[_CompiledStep]) -> str | None:
    """Apply compiled steps in order. Returns None if a step drops the document."""
    for step in steps:
        result = _apply(text, step)
        if result is None:
            return None
        text = result
    return text


def _apply(text: str, step: _CompiledStep) -> str | None:
    if step.op == "strip_frontmatter":
        # `_strip_frontmatter` returns (body, title); only the body matters here.
        return _strip_frontmatter(text)[0]

    if step.op == "keep_abstract":
        match = step.start.search(text) if step.start else None
        if match is None:
            return None if step.on_missing == "drop" else text
        end = len(text)
        if step.stop is not None:
            stop_match = step.stop.search(text, match.end())
            if stop_match is not None:
                end = stop_match.start()
        section = text[match.end() : end].strip()
        if not section:
            return None if step.on_missing == "drop" else text
        return section

    if step.op == "take_section":
        match = step.start.search(text) if step.start else None
        if match is None:
            return None if step.on_missing == "drop" else text
        end = len(text)
        if step.stop is not None:
            stop_match = step.stop.search(text, match.end())
            if stop_match is not None:
                end = stop_match.start()
        return text[match.end() : end]

    if step.op == "drop_to_end":
        match = step.start.search(text) if step.start else None
        return text if match is None else text[: match.start()]

    if step.op == "regex_replace":
        assert step.pattern is not None
        return step.pattern.sub(step.replacement, text)

    if step.op == "truncate":
        return text[: step.max_chars]

    raise PreprocessError(f"unhandled op {step.op!r}")  # pragma: no cover


def build_preprocessor(
    config: PreprocessConfig,
) -> Callable[[str, str], str | None]:
    """Compile `config` once and return a ``(text, extension) -> str | None`` callable.

    Rules under ``preprocess.by_type.<ext>`` replace the default ``preprocess.steps`` for
    that extension; every other extension uses the default list.
    """
    default_steps = compile_steps(config.steps)
    by_type = {
        extension.lstrip(".").lower(): compile_steps(
            steps, where=f"preprocess.by_type.{extension}"
        )
        for extension, steps in config.by_type.items()
    }

    def preprocess(text: str, extension: str) -> str | None:
        steps = by_type.get(extension.lstrip(".").lower(), default_steps)
        return run_steps(text, steps)

    return preprocess
