"""Unit tests for the declarative preprocessing pipeline."""

import pytest

from corpus_atlas.config import PreprocessConfig
from corpus_atlas.preprocess import (
    PreprocessError,
    build_preprocessor,
    compile_steps,
    run_steps,
)


def _run(text: str, steps: list[dict]) -> str | None:
    return run_steps(text, compile_steps(steps))


PAPER = """\
Title: A Study of Widgets

Abstract
We study widgets in depth. This is the abstract body
spanning two lines.

1 Introduction
Widgets are important and numerous.

References
[1] Someone, 2020.
"""

ABSTRACT_STEPS = [
    {
        "op": "take_section",
        "start": r"(?im)^\s*abstract\b",
        "stop": r"(?im)^\s*1?\.?\s*introduction\b",
        "on_missing": "keep",
    },
    {"op": "drop_to_end", "start": r"(?im)^\s*(references|bibliography)\b"},
    {"op": "regex_replace", "pattern": r"\s+", "replacement": " "},
]


class TestStepValidation:
    def test_unknown_op(self):
        with pytest.raises(PreprocessError, match="unknown op"):
            compile_steps([{"op": "explode"}])

    def test_missing_required_key(self):
        with pytest.raises(PreprocessError, match="missing required key 'start'"):
            compile_steps([{"op": "take_section"}])

    def test_invalid_regex(self):
        with pytest.raises(PreprocessError, match="invalid regex"):
            compile_steps([{"op": "drop_to_end", "start": "("}])

    def test_invalid_on_missing(self):
        with pytest.raises(PreprocessError, match="on_missing"):
            compile_steps(
                [{"op": "take_section", "start": "a", "on_missing": "explode"}]
            )

    def test_truncate_needs_positive_int(self):
        with pytest.raises(PreprocessError, match="max_chars"):
            compile_steps([{"op": "truncate", "max_chars": 0}])
        with pytest.raises(PreprocessError, match="max_chars"):
            compile_steps([{"op": "truncate", "max_chars": "10"}])

    def test_steps_must_be_a_list(self):
        with pytest.raises(PreprocessError, match="expected a list"):
            compile_steps({"op": "truncate"})  # type: ignore[arg-type]


class TestOps:
    def test_strip_frontmatter(self):
        text = "---\ntitle: Hello\n---\nBody text"
        assert _run(text, [{"op": "strip_frontmatter"}]) == "Body text"

    def test_take_section_with_stop(self):
        result = _run(PAPER, [ABSTRACT_STEPS[0]])
        assert "We study widgets" in result
        assert "Introduction" not in result
        assert "References" not in result

    def test_take_section_without_stop_runs_to_end(self):
        result = _run(PAPER, [{"op": "take_section", "start": r"(?im)^\s*abstract\b"}])
        assert "We study widgets" in result
        assert "References" in result

    def test_take_section_on_missing_keep(self):
        text = "no abstract heading here"
        result = _run(
            text,
            [{"op": "take_section", "start": r"(?im)^\s*abstract\b"}],
        )
        assert result == text

    def test_take_section_on_missing_drop(self):
        result = _run(
            "no abstract heading here",
            [
                {
                    "op": "take_section",
                    "start": r"(?im)^\s*abstract\b",
                    "on_missing": "drop",
                }
            ],
        )
        assert result is None

    def test_drop_to_end(self):
        result = _run(PAPER, [{"op": "drop_to_end", "start": r"(?im)^\s*references\b"}])
        assert "Someone, 2020" not in result
        assert "Abstract" in result

    def test_drop_to_end_no_match_keeps_text(self):
        assert (
            _run("plain text", [{"op": "drop_to_end", "start": "zzz"}]) == "plain text"
        )

    def test_regex_replace(self):
        result = _run(
            "a   b\tc", [{"op": "regex_replace", "pattern": r"\s+", "replacement": " "}]
        )
        assert result == "a b c"

    def test_truncate(self):
        assert _run("abcdefghij", [{"op": "truncate", "max_chars": 4}]) == "abcd"

    def test_steps_run_in_order(self):
        result = _run(
            "one   two   three",
            [
                {"op": "regex_replace", "pattern": r"\s+", "replacement": " "},
                {"op": "truncate", "max_chars": 7},
            ],
        )
        assert result == "one two"

    def test_empty_steps_is_a_no_op(self):
        assert _run("unchanged", []) == "unchanged"


class TestBuildPreprocessor:
    def test_abstract_profile_end_to_end(self):
        preprocess = build_preprocessor(PreprocessConfig(steps=ABSTRACT_STEPS))

        result = preprocess(PAPER, "pdf")

        assert result is not None
        assert result.startswith(" We study widgets")
        assert "References" not in result
        assert "Introduction" not in result

    def test_per_type_overrides_default(self):
        config = PreprocessConfig(
            steps=[{"op": "truncate", "max_chars": 5}],
            by_type={"md": [{"op": "truncate", "max_chars": 2}]},
        )
        preprocess = build_preprocessor(config)

        assert preprocess("abcdef", "md") == "ab"
        assert preprocess("abcdef", "pdf") == "abcde"
        assert preprocess("abcdef", "html") == "abcde"

    def test_extension_is_normalised(self):
        config = PreprocessConfig(by_type={"md": [{"op": "truncate", "max_chars": 1}]})
        preprocess = build_preprocessor(config)

        assert preprocess("abc", ".MD") == "a"
        assert preprocess("abc", "md") == "a"

    def test_invalid_config_raises_at_build_time(self):
        with pytest.raises(PreprocessError):
            build_preprocessor(PreprocessConfig(steps=[{"op": "nope"}]))


KEYWORDS_PAPER = """\
Abstract
We study widgets.

Keywords: widgets, deformation

1 Introduction
Widgets matter.
"""


class TestKeepAbstract:
    def test_extracts_the_abstract(self):
        result = _run(PAPER, [{"op": "keep_abstract"}])

        assert result is not None
        assert "We study widgets" in result
        assert "Introduction" not in result
        assert "References" not in result

    def test_stops_at_keywords_before_introduction(self):
        result = _run(KEYWORDS_PAPER, [{"op": "keep_abstract"}])

        assert result is not None
        assert result.strip() == "We study widgets."
        assert "deformation" not in result

    def test_inline_text_after_colon(self):
        text = "Abstract: We study widgets.\n\n1 Introduction\nBody."

        assert _run(text, [{"op": "keep_abstract"}]).strip() == "We study widgets."

    def test_uppercase_heading(self):
        text = "ABSTRACT\nWe study widgets.\n1 Introduction\nBody."

        assert _run(text, [{"op": "keep_abstract"}]).strip() == "We study widgets."

    def test_french_heading(self):
        text = "Résumé\nNous étudions les widgets.\n1 Introduction\nCorps."

        assert (
            _run(text, [{"op": "keep_abstract"}]).strip()
            == "Nous étudions les widgets."
        )

    def test_is_not_fooled_by_abstract_algebra(self):
        text = "Abstract Algebra\nWe study groups and rings.\n1 Introduction\nBody."

        assert _run(text, [{"op": "keep_abstract"}]) is None

    def test_missing_abstract_drops_by_default(self):
        assert _run("Just prose, no heading.", [{"op": "keep_abstract"}]) is None

    def test_on_missing_keep(self):
        text = "Just prose, no heading."

        assert _run(text, [{"op": "keep_abstract", "on_missing": "keep"}]) == text

    def test_empty_abstract_drops(self):
        text = "Abstract\n1 Introduction\nBody."

        assert _run(text, [{"op": "keep_abstract"}]) is None

    def test_custom_start_and_stop(self):
        text = "Summary\nThe gist of it.\nIntroduction\nDetails.\n"
        steps = [
            {
                "op": "keep_abstract",
                "start": r"(?im)^[ \t]*summary\b[ \t]*[:\-]?[ \t]*",
                "stop": r"(?im)^[ \t]*introduction\b",
            }
        ]

        assert _run(text, steps).strip() == "The gist of it."

    def test_invalid_on_missing(self):
        with pytest.raises(PreprocessError, match="on_missing"):
            compile_steps([{"op": "keep_abstract", "on_missing": "explode"}])

    def test_only_applies_where_configured(self):
        config = PreprocessConfig(by_type={"pdf": [{"op": "keep_abstract"}]})
        preprocess = build_preprocessor(config)

        assert preprocess(PAPER, "pdf") is not None
        assert preprocess(PAPER, "md") == PAPER
