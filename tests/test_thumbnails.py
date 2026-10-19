"""Unit tests for the embedded image previews used by the map hover card."""

import base64
import io

from PIL import Image

from corpus_atlas.thumbnails import (
    IMAGE_SUFFIXES,
    is_image,
    thumbnail_data_uri,
    thumbnails_for_paths,
)


def _write_image(path, size=(400, 200), color=(10, 120, 200)) -> str:
    Image.new("RGB", size, color).save(path)
    return str(path)


class TestIsImage:
    def test_accepts_known_suffixes_with_and_without_dot(self):
        for suffix in IMAGE_SUFFIXES:
            assert is_image(suffix)
            assert is_image(suffix.upper())
            assert is_image(f".{suffix}")

    def test_rejects_non_images(self):
        for suffix in ("md", ".pdf", "html", "", "txt"):
            assert not is_image(suffix)


class TestThumbnailDataUri:
    def test_returns_a_webp_data_uri(self, tmp_path):
        path = _write_image(tmp_path / "a.png")

        uri = thumbnail_data_uri(path)

        assert uri is not None
        assert uri.startswith("data:image/webp;base64,")
        payload = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(payload)) as image:
            assert image.format == "WEBP"

    def test_max_edge_is_respected(self, tmp_path):
        path = _write_image(tmp_path / "wide.png", size=(400, 200))

        uri = thumbnail_data_uri(path, max_edge=64)

        assert uri is not None
        payload = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(payload)) as image:
            assert max(image.size) == 64

    def test_small_image_is_not_upscaled(self, tmp_path):
        path = _write_image(tmp_path / "small.png", size=(30, 20))

        uri = thumbnail_data_uri(path, max_edge=160)

        assert uri is not None
        payload = base64.b64decode(uri.split(",", 1)[1])
        with Image.open(io.BytesIO(payload)) as image:
            assert image.size == (30, 20)

    def test_missing_file_returns_none(self, tmp_path):
        assert thumbnail_data_uri(str(tmp_path / "nope.png")) is None

    def test_unreadable_file_returns_none(self, tmp_path):
        bogus = tmp_path / "not_an_image.png"
        bogus.write_bytes(b"this is not a png")

        assert thumbnail_data_uri(str(bogus)) is None


class TestThumbnailsForPaths:
    def test_aligned_output_with_none_for_non_images(self, tmp_path):
        image = _write_image(tmp_path / "a.png")
        text = tmp_path / "b.md"
        text.write_text("hello")

        result = thumbnails_for_paths([image, str(text)], ["png", "md"])

        assert len(result) == 2
        assert result[0] is not None and result[0].startswith("data:image/webp")
        assert result[1] is None

    def test_falls_back_to_path_suffix_without_file_types(self, tmp_path):
        image = _write_image(tmp_path / "a.jpg")
        text = tmp_path / "b.txt"
        text.write_text("hello")

        result = thumbnails_for_paths([image, str(text)], None)

        assert result[0] is not None
        assert result[1] is None

    def test_failed_thumbnail_becomes_none(self, tmp_path):
        missing = str(tmp_path / "gone.png")

        assert thumbnails_for_paths([missing], ["png"]) == [None]
