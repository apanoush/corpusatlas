from __future__ import annotations

import re
from pathlib import Path


HTML_TAG = re.compile(r"<[^>]+>")


def extract_text(file_path: Path) -> tuple[str, str]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(file_path)
    elif suffix in (".html", ".htm"):
        return extract_html(file_path)
    elif suffix in (".md", ".markdown"):
        return extract_markdown(file_path)
    else:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        return raw, _guess_title(file_path)


def extract_pdf(file_path: Path) -> tuple[str, str]:
    # Imported here: pymupdf is a C extension only needed when a PDF is encountered.
    import fitz

    doc = fitz.open(str(file_path))
    pages: list[str] = []
    title = ""
    for page in doc:
        text = page.get_text("text")
        if text.strip():
            pages.append(text)
    doc.close()

    title = _guess_title(file_path)

    full = "\n".join(pages)
    cleaned = _clean_text(full)
    return cleaned, title


def extract_html(file_path: Path) -> tuple[str, str]:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        text = HTML_TAG.sub(" ", raw)
        return _clean_text(text), _guess_title(file_path)

    soup = BeautifulSoup(
        file_path.read_text(encoding="utf-8", errors="replace"), "lxml"
    )

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else _guess_title(file_path)

    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    return _clean_text(text), title


def extract_markdown(file_path: Path) -> tuple[str, str]:
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    body, frontmatter_title = _strip_frontmatter(raw)
    title = frontmatter_title or _guess_title(file_path)
    return body.strip(), title


def _strip_frontmatter(raw: str) -> tuple[str, str]:
    lines = raw.splitlines()
    if not lines or not lines[0].strip().startswith("---"):
        return raw, ""

    end_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break

    if end_idx is None:
        return raw, ""

    title = ""
    for line in lines[1:end_idx]:
        m = re.match(r"^title:\s*(.+)", line, re.IGNORECASE)
        if m:
            title = m.group(1).strip().strip("\"'")
            break

    body_lines = lines[end_idx + 1 :]
    body = "\n".join(body_lines).strip()

    return body, title


def _clean_text(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{3,}", "  ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text)
    return text.strip()


def _guess_title(file_path: Path) -> str:
    return file_path.stem.replace("_", " ").replace("-", " ")
