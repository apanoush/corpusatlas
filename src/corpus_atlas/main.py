from __future__ import annotations

import json
from importlib.resources import files
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
)
from rich.table import Table

from corpus_atlas.config import (
    Config,
    ConfigError,
    list_profiles,
    load_config,
    resolve_config_path,
    user_config_path,
)
from corpus_atlas.db import Database
from corpus_atlas.retrieval import Hit, rank
from corpus_atlas.source import SourceDocument, SourceError, iter_documents

# The remaining modules (embedder, extractor, topic_modeler, visualize) are imported
# inside the functions that need them. Each pulls in a heavy native dependency (torch,
# pymupdf, hdbscan, umap) that costs seconds to import, and lightweight commands such as
# `info`, `similar` and `extract` should not pay for them.

app = typer.Typer(
    help="Embedding-based exploration of a local corpus: topics, search, and similarity."
)
console = Console()


def _load(config_path: str, profile: str = "") -> Config:
    """Resolve and load the configuration, turning config problems into a clean exit."""
    try:
        path = resolve_config_path(config_path)
        return load_config(path, profile or None)
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


def _collect_documents(config: Config) -> list[SourceDocument]:
    """Discover the profile's documents, turning source problems into a clean exit."""
    try:
        return list(
            iter_documents(
                config, warn=lambda msg: console.print(f"[yellow]{msg}[/yellow]")
            )
        )
    except SourceError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc


def _require_image_deps() -> None:
    """Exit with an install hint when the optional image dependencies are missing.

    Image corpora load BLIP and CLIP through transformers, which needs torchvision. The
    base install deliberately leaves that out, so check before the first model load
    rather than letting an ImportError surface from three layers down.
    """
    if find_spec("torchvision") is not None:
        return
    console.print("[red]Image corpora need the optional image dependencies.[/red]")
    console.print('  pip install "corpusatlas[image]"', markup=False)
    console.print("  in a checkout: uv sync", markup=False)
    raise typer.Exit(1)


def _run_extraction(
    config: Config,
    db: Database,
    documents: list[SourceDocument],
    force: bool = False,
) -> int:
    from corpus_atlas.extractor import _guess_title, extract_text
    from corpus_atlas.preprocess import PreprocessError, build_preprocessor

    image_mode = config.embedding.modality == "image"

    try:
        preprocess = build_preprocessor(config.preprocess)
    except PreprocessError as exc:
        console.print(f"[red]Invalid preprocessing rule: {exc}[/red]")
        raise typer.Exit(1) from exc

    if image_mode:
        _require_image_deps()
        from corpus_atlas.captioner import Captioner

        captioner = Captioner(
            config.captioning.model, device=config.captioning.device
        ).load()

        def extract_document(path: Path) -> tuple[str, str]:
            return captioner.caption(path), _guess_title(path)
    else:

        def extract_document(path: Path) -> tuple[str, str]:
            return extract_text(path)

    new_count = 0
    skipped_count = 0
    dropped_count = 0
    total = len(documents)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Extracting text...", total=total)

        for document in documents:
            file_path = document.path
            progress.update(task, description=f"Extracting: {file_path.name}")
            try:
                raw_text, extracted_title = extract_document(file_path)
            except Exception as e:  # noqa: BLE001 - one bad file must not abort
                console.print(f"[red]Failed to extract {file_path}: {e}[/red]")
                progress.advance(task)
                continue

            title = document.title or extracted_title
            suffix = file_path.suffix.lower().lstrip(".")
            try:
                text = preprocess(raw_text, suffix)
            except PreprocessError as exc:
                console.print(f"[red]Preprocessing failed for {file_path}: {exc}[/red]")
                progress.advance(task)
                continue
            if text is None:
                dropped_count += 1
                progress.advance(task)
                continue

            # An image profile keeps an image even when its caption is empty: the image
            # is the content, the caption is only the text used for keywords and labels.
            if not text.strip() and not image_mode:
                progress.advance(task)
                skipped_count += 1
                continue

            if image_mode:
                content_hash = Database.compute_file_hash(file_path)
            else:
                content_hash = Database.compute_content_hash(text)

            existing = db.get_item(str(file_path))
            if not force and existing and existing["content_hash"] == content_hash:
                # Text is unchanged, but the source may have corrected its metadata.
                if document.metadata or document.title:
                    db.update_item_metadata(str(file_path), title, document.metadata)
                skipped_count += 1
                progress.advance(task)
                continue

            mtime = file_path.stat().st_mtime
            db.upsert_item(
                file_path=str(file_path),
                file_type=suffix,
                content_text=text,
                title=title,
                metadata=document.metadata,
                modified_at=mtime,
            )
            new_count += 1
            progress.advance(task)

    summary = (
        f"[green]Extraction complete: {new_count} new/updated, "
        f"{skipped_count} unchanged[/green]"
    )
    if dropped_count:
        summary += f"[yellow], {dropped_count} dropped by preprocessing[/yellow]"
    console.print(summary)
    return new_count


def _run_embedding(
    config: Config,
    db: Database,
    model_name: str,
    batch_size: int,
    force: bool,
) -> int:
    if config.embedding.modality == "image":
        return _run_image_embedding(config, db, model_name, batch_size, force)

    from corpus_atlas.embedder import Embedder

    embedder = Embedder(model_name, device=config.embedding.device)
    embedder.load()
    console.print(f"[dim]Model dimension: {embedder.dimensions}[/dim]")

    paths, texts, _titles, _ = db.load_all_texts()
    pending_texts: list[str] = []
    pending_paths: list[str] = []
    pending_ids: list[int] = []

    for i, file_path in enumerate(paths):
        content_hash = Database.compute_content_hash(texts[i])
        if not force and not db.item_needs_reembedding(
            file_path, content_hash, model_name
        ):
            continue
        pending_texts.append(texts[i])
        pending_paths.append(file_path)
        item = db.get_item(file_path)
        if item:
            pending_ids.append(item["id"])

    if not pending_texts:
        console.print("[green]All embeddings up to date.[/green]")
        return 0

    console.print(f"Embedding {len(pending_texts)} items with {model_name}...")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding...", total=len(pending_texts))

        for batch_start in range(0, len(pending_texts), batch_size):
            batch_end = min(batch_start + batch_size, len(pending_texts))
            batch_texts = pending_texts[batch_start:batch_end]

            vectors = embedder.embed(
                batch_texts, batch_size=batch_size, show_progress=False
            )

            for j, vec in enumerate(vectors):
                idx = batch_start + j
                item_id = pending_ids[idx]
                db.upsert_embedding(item_id, vec, model_name)
                progress.advance(task)

    console.print(
        f"[green]Embedding complete: {len(pending_texts)} vectors stored.[/green]"
    )
    return len(pending_texts)


def _run_image_embedding(
    config: Config,
    db: Database,
    model_name: str,
    batch_size: int,
    force: bool,
) -> int:
    """Embed the images of an image-modality profile with the CLIP encoder.

    Reads the image files themselves rather than ``content_text`` (which is a caption),
    and decides what to (re-)embed from the presence of an embedding row for the model,
    not from a content hash: the cache is invalidated by the item's ``INSERT OR REPLACE``
    cascading to its embedding row when the file changes.
    """
    _require_image_deps()

    from PIL import Image

    from corpus_atlas.embedder import Embedder

    embedder = Embedder(model_name, device=config.embedding.device)
    embedder.load()
    console.print(f"[dim]Model dimension: {embedder.dimensions}[/dim]")

    pending = db.items_pending_embedding(model_name, force=force)
    if not pending:
        console.print("[green]All embeddings up to date.[/green]")
        return 0

    console.print(f"Embedding {len(pending)} images with {model_name}...")

    stored = 0
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding images...", total=len(pending))

        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start : batch_start + batch_size]
            images = []
            item_ids: list[int] = []
            for item_id, path in batch:
                try:
                    with Image.open(path) as opened:
                        images.append(opened.convert("RGB"))
                    item_ids.append(item_id)
                except Exception as e:  # noqa: BLE001 - one bad image must not abort
                    console.print(f"[red]Failed to open {path}: {e}[/red]")

            if images:
                vectors = embedder.embed_images(
                    images, batch_size=batch_size, show_progress=False
                )
                for item_id, vector in zip(item_ids, vectors, strict=True):
                    db.upsert_embedding(item_id, vector, model_name)
                    stored += 1

            progress.advance(task, len(batch))

    console.print(f"[green]Embedding complete: {stored} vectors stored.[/green]")
    return stored


@app.command()
def init_config(
    path: str = typer.Argument(
        "", help="Where to write the file (default: the platform config path)"
    ),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file"),
) -> None:
    """Write a commented configuration file to start from."""
    target = Path(path).expanduser() if path else user_config_path()
    if target.exists() and not force:
        console.print(
            f"[red]{target} already exists[/red]; pass --force to overwrite it."
        )
        raise typer.Exit(1)

    template = (
        files("corpus_atlas")
        .joinpath("templates/config.toml")
        .read_text(encoding="utf-8")
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template, encoding="utf-8")
    console.print(f"[green]Wrote {target}[/green]")
    console.print("Set [paths].directories, then run: corpusatlas run", markup=False)


@app.command()
def run(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
    model: str = typer.Option("", "--model", "-m", help="Override embedding model"),
    force: bool = typer.Option(
        False, "--force", "-f", help="Force re-extraction and re-embedding of all files"
    ),
    skip_llm: bool = typer.Option(
        False, "--skip-llm", help="Skip LLM topic naming (use keywords only)"
    ),
) -> None:
    """Run the full pipeline: extract → embed → topics → visualize."""
    from corpus_atlas.topic_modeler import _build_stopwords, run_topic_modeling
    from corpus_atlas.visualize import build_visualization

    config = _load(config_path, profile)
    db = Database(config.db_path)

    if model:
        config.embedding.model = model

    documents = _collect_documents(config)
    if not documents:
        console.print("[red]No documents found for this profile's source.[/red]")
        raise typer.Exit(1)

    console.print(f"Found [bold]{len(documents)}[/bold] documents.")

    console.print("\n[bold]Step 1/4: Text Extraction[/bold]")
    _run_extraction(config, db, documents, force=force)

    console.print("\n[bold]Step 2/4: Embedding Computation[/bold]")
    embedded = _run_embedding(
        config, db, config.embedding.model, config.embedding.batch_size, force
    )
    if embedded == 0 and not force:
        paths_file, _ids, vectors, _titles, _types = db.load_all_embeddings(
            model=config.embedding.model
        )
        if not vectors:
            console.print(
                "[red]No embeddings found. Run with --force to recompute.[/red]"
            )
            raise typer.Exit(1)
    else:
        paths_file, _ids, vectors, _titles, _types = db.load_all_embeddings(
            model=config.embedding.model
        )

    docs = []
    for p in paths_file:
        item = db.get_item(p)
        docs.append(item["content_text"] if item else "")

    console.print("\n[bold]Step 3/4: Topic Modeling[/bold]")
    embeddings_matrix = np.vstack(vectors)
    console.print(
        f"Clustering {len(docs)} documents with {embeddings_matrix.shape[1]}-dim embeddings..."
    )

    llm_model_name = "" if skip_llm else config.llm.model_name
    stopwords = _build_stopwords(extra=config.topic_modeling.extra_stopwords)
    topics, topic_labels, _kw = run_topic_modeling(
        embeddings=embeddings_matrix,
        docs=docs,
        min_topic_size=config.topic_modeling.min_topic_size,
        min_samples=config.topic_modeling.min_samples,
        cluster_selection_method=config.topic_modeling.cluster_selection_method,
        stopwords=stopwords,
        llm_model_name=llm_model_name,
        llm_device=config.llm.device,
        llm_cache_dir=config.llm.cache_dir or None,
    )

    num_topics = len(set(topics)) - (1 if -1 in topics else 0)
    console.print(f"[green]Found {num_topics} topics.[/green]")

    for topic_id in sorted(t for t in topic_labels if t != -1):
        console.print(f"  [bold]Topic {topic_id}[/bold]: {topic_labels[topic_id]}")

    console.print("\n[bold]Step 4/4: Visualization[/bold]")
    output_path = build_visualization(
        embeddings=embeddings_matrix,
        topics=np.array(topics),
        topic_labels=topic_labels,
        file_paths=paths_file,
        titles=_titles,
        umap_metric=config.topic_modeling.umap_metric,
        umap_random_state=config.topic_modeling.umap_random_state,
        n_neighbors=config.topic_modeling.n_neighbors,
        min_label_size=config.visualization.min_label_size,
        metadata=[db.metadata_by_path().get(p, {}) for p in paths_file],
        file_types=_types,
        thumbnails=config.visualization.thumbnails,
        thumbnail_size=config.visualization.thumbnail_size,
        output_path=config.visualization.output,
    )
    console.print(f"[bold green]Visualization saved to: {output_path}[/bold green]")

    db.close()


@app.command()
def extract(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
) -> None:
    """Extract text from all files and store in the database."""
    config = _load(config_path, profile)
    db = Database(config.db_path)

    documents = _collect_documents(config)
    if not documents:
        console.print("[red]No documents found for this profile's source.[/red]")
        raise typer.Exit(1)

    console.print(f"Found [bold]{len(documents)}[/bold] documents.")
    _run_extraction(config, db, documents)
    console.print(f"[dim]Database: {config.db_path}[/dim]")
    db.close()


@app.command()
def embed(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
    model: str = typer.Option("", "--model", "-m", help="Override embedding model"),
    force: bool = typer.Option(
        False, "--force", "-f", help="Force re-embedding of all items"
    ),
) -> None:
    """Compute embeddings for all extracted texts."""
    config = _load(config_path, profile)
    db = Database(config.db_path)

    if model:
        config.embedding.model = model

    if db.item_count() == 0:
        console.print("[red]No items in database. Run 'extract' first.[/red]")
        raise typer.Exit(1)

    _run_embedding(
        config, db, config.embedding.model, config.embedding.batch_size, force
    )
    db.close()


@app.command()
def topics(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
    model: str = typer.Option("", "--model", "-m", help="Filter embeddings by model"),
    skip_llm: bool = typer.Option(False, "--skip-llm", help="Skip LLM topic naming"),
    output_json: str | None = typer.Option(
        None, "--output-json", "-o", help="Save topic info as JSON"
    ),
) -> None:
    """Cluster embeddings and print one label per topic."""
    from corpus_atlas.topic_modeler import _build_stopwords, run_topic_modeling

    config = _load(config_path, profile)
    db = Database(config.db_path)

    model_filter = model if model else config.embedding.model
    paths_file, _ids, vectors, _titles, _types = db.load_all_embeddings(
        model=model_filter
    )

    if not vectors:
        console.print("[red]No embeddings found.[/red]")
        raise typer.Exit(1)

    docs = []
    for p in paths_file:
        item = db.get_item(p)
        docs.append(item["content_text"] if item else "")

    embeddings_matrix = np.vstack(vectors)
    console.print(f"Clustering {len(docs)} documents...")

    llm_model_name = "" if skip_llm else config.llm.model_name
    stopwords = _build_stopwords(extra=config.topic_modeling.extra_stopwords)
    topics_out, labels, keywords = run_topic_modeling(
        embeddings=embeddings_matrix,
        docs=docs,
        min_topic_size=config.topic_modeling.min_topic_size,
        min_samples=config.topic_modeling.min_samples,
        cluster_selection_method=config.topic_modeling.cluster_selection_method,
        stopwords=stopwords,
        llm_model_name=llm_model_name,
        llm_device=config.llm.device,
        llm_cache_dir=config.llm.cache_dir or None,
    )

    unique, counts = np.unique(topics_out, return_counts=True)
    topic_sizes = dict(zip(unique, counts))

    num_topics = len(set(topics_out)) - (1 if -1 in topics_out else 0)
    console.print(f"\n[bold green]{num_topics} topics found.[/bold green]\n")

    table = Table(title="Topic Labels")
    table.add_column("ID", style="cyan", justify="right")
    table.add_column("Label", style="green")
    table.add_column("Size", style="yellow", justify="right")
    table.add_column("Keywords", style="dim")

    for tid in sorted(t for t in labels if t != -1):
        label = labels[tid]
        size = int(topic_sizes.get(tid, 0))
        kw_str = ", ".join(keywords.get(tid, []))
        table.add_row(str(tid), label, str(size), kw_str[:80])

    console.print(table)

    if output_json:
        results = []
        for tid in sorted(labels):
            size = int(topic_sizes.get(tid, 0))
            if tid == -1 and size == 0:
                continue
            results.append(
                {
                    "topic_id": tid,
                    "label": labels[tid],
                    "size": size,
                    "keywords": ", ".join(keywords.get(tid, [])),
                }
            )
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)
        console.print(f"[dim]Topic info saved to {output_json}[/dim]")

    db.close()


@app.command()
def words(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
    model: str = typer.Option("", "--model", "-m", help="Filter embeddings by model"),
    topic_id: int = typer.Option(
        -1, "--topic-id", "-t", help="Show words for a specific topic only"
    ),
    top_n: int = typer.Option(
        10, "--top-n", "-n", help="Number of top words to show per topic"
    ),
    skip_llm: bool = typer.Option(False, "--skip-llm", help="Skip LLM topic naming"),
) -> None:
    """Show the most representative words per topic (TF-IDF scores)."""
    from corpus_atlas.topic_modeler import _build_stopwords, run_topic_modeling

    config = _load(config_path, profile)
    db = Database(config.db_path)

    model_filter = model if model else config.embedding.model
    paths_file, _ids, vectors, _titles, _types = db.load_all_embeddings(
        model=model_filter
    )

    if not vectors:
        console.print("[red]No embeddings found.[/red]")
        raise typer.Exit(1)

    docs = []
    for p in paths_file:
        item = db.get_item(p)
        docs.append(item["content_text"] if item else "")

    embeddings_matrix = np.vstack(vectors)
    console.print(f"Clustering {len(docs)} documents...")

    llm_model_name = "" if skip_llm else config.llm.model_name
    stopwords = _build_stopwords(extra=config.topic_modeling.extra_stopwords)
    topics_out, labels, keywords = run_topic_modeling(
        embeddings=embeddings_matrix,
        docs=docs,
        min_topic_size=config.topic_modeling.min_topic_size,
        min_samples=config.topic_modeling.min_samples,
        cluster_selection_method=config.topic_modeling.cluster_selection_method,
        stopwords=stopwords,
        llm_model_name=llm_model_name,
        llm_device=config.llm.device,
        llm_cache_dir=config.llm.cache_dir or None,
    )

    if topic_id >= 0:
        _show_topic_words_detail(labels, keywords, topic_id, top_n)
    else:
        num_topics = len(set(topics_out)) - (1 if -1 in topics_out else 0)
        console.print(f"\n[bold green]{num_topics} topics found.[/bold green]\n")
        _show_all_topics_words(labels, keywords, top_n)

    db.close()


def _show_all_topics_words(
    labels: dict[int, str], keywords: dict[int, list[str]], top_n: int
) -> None:
    for tid in sorted(t for t in labels if t != -1):
        label = labels[tid]
        kws = keywords.get(tid, [])
        word_strs = [f"{w}" for w in kws[:top_n]]
        console.print(f"[bold cyan]Topic {tid}[/bold cyan]  [green]{label}[/green]")
        console.print(f"  [dim]{'  |  '.join(word_strs)}[/dim]")
        console.print()


def _show_topic_words_detail(
    labels: dict[int, str], keywords: dict[int, list[str]], topic_id: int, top_n: int
) -> None:
    kws = keywords.get(topic_id)
    if not kws:
        console.print(f"[red]Topic {topic_id} not found.[/red]")
        return

    label = labels.get(topic_id, f"Topic {topic_id}")
    console.print(
        f"\n[bold cyan]Topic {topic_id}[/bold cyan]  [green]{label}[/green]\n"
    )

    table = Table(title=f"Top-{min(top_n, len(kws))} Words (TF-IDF)")
    table.add_column("Rank", style="dim", justify="right")
    table.add_column("Word", style="bold cyan")

    for position, word in enumerate(kws[:top_n], 1):
        table.add_row(str(position), word)

    console.print(table)


@app.command()
def visualize(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
    model: str = typer.Option("", "--model", "-m", help="Filter embeddings by model"),
    output: str = typer.Option("", "--output", "-o", help="Override output HTML path"),
    skip_llm: bool = typer.Option(False, "--skip-llm", help="Skip LLM topic naming"),
    json_input: str | None = typer.Option(
        None, "--json-input", "-j", help="Load topic labels from a JSON file"
    ),
) -> None:
    """Generate an interactive 2D topic map visualization."""
    from corpus_atlas.topic_modeler import _build_stopwords, run_topic_modeling
    from corpus_atlas.visualize import build_visualization

    config = _load(config_path, profile)
    db = Database(config.db_path)

    output_path = output if output else config.visualization.output
    model_filter = model if model else config.embedding.model
    paths_file, _ids, vectors, _titles, types = db.load_all_embeddings(
        model=model_filter
    )

    if not vectors:
        console.print("[red]No embeddings found for visualization.[/red]")
        raise typer.Exit(1)

    embeddings_matrix = np.vstack(vectors)

    if json_input:
        with open(json_input) as f:
            topic_data = json.load(f)
        topic_labels = {int(item["topic_id"]): item["label"] for item in topic_data}

        console.print("[dim]Computing topic assignments from JSON labels...[/dim]")
        docs = []
        for p in paths_file:
            item = db.get_item(p)
            docs.append(item["content_text"] if item else "")

        llm_model_name = "" if skip_llm else config.llm.model_name
        stopwords = _build_stopwords(extra=config.topic_modeling.extra_stopwords)
        topics_out, labels_from_model, _kw = run_topic_modeling(
            embeddings=embeddings_matrix,
            docs=docs,
            min_topic_size=config.topic_modeling.min_topic_size,
            min_samples=config.topic_modeling.min_samples,
            cluster_selection_method=config.topic_modeling.cluster_selection_method,
            stopwords=stopwords,
            llm_model_name=llm_model_name,
            llm_device=config.llm.device,
            llm_cache_dir=config.llm.cache_dir or None,
        )
        for tid, lbl in labels_from_model.items():
            if tid not in topic_labels:
                topic_labels[tid] = lbl
    else:
        docs = []
        for p in paths_file:
            item = db.get_item(p)
            docs.append(item["content_text"] if item else "")

        llm_model_name = "" if skip_llm else config.llm.model_name
        stopwords = _build_stopwords(extra=config.topic_modeling.extra_stopwords)
        topics_out, topic_labels, _kw = run_topic_modeling(
            embeddings=embeddings_matrix,
            docs=docs,
            min_topic_size=config.topic_modeling.min_topic_size,
            min_samples=config.topic_modeling.min_samples,
            cluster_selection_method=config.topic_modeling.cluster_selection_method,
            stopwords=stopwords,
            llm_model_name=llm_model_name,
            llm_device=config.llm.device,
            llm_cache_dir=config.llm.cache_dir or None,
        )

    result = build_visualization(
        embeddings=embeddings_matrix,
        topics=np.array(topics_out),
        topic_labels=topic_labels,
        file_paths=paths_file,
        titles=_titles,
        umap_metric=config.topic_modeling.umap_metric,
        umap_random_state=config.topic_modeling.umap_random_state,
        n_neighbors=config.topic_modeling.n_neighbors,
        min_label_size=config.visualization.min_label_size,
        metadata=[db.metadata_by_path().get(p, {}) for p in paths_file],
        file_types=types,
        thumbnails=config.visualization.thumbnails,
        thumbnail_size=config.visualization.thumbnail_size,
        output_path=output_path,
    )
    console.print(f"[bold green]Visualization saved to: {result}[/bold green]")
    db.close()


def _load_retrieval_matrix(
    db: Database, model: str
) -> tuple[list[int], list[str], list[str], np.ndarray]:
    """Load the embedding matrix and its aligned metadata, or exit if it is empty."""
    paths, ids, vectors, titles, _types = db.load_all_embeddings(model=model)
    if not vectors:
        console.print(f"[red]No embeddings found for model '{model}'.[/red]")
        raise typer.Exit(1)
    matrix = np.vstack(vectors).astype(np.float32)
    return ids, paths, titles, matrix


def _emit_hits(
    hits: list[Hit],
    heading: str,
    as_json: bool,
    metadata: dict[str, dict] | None = None,
) -> None:
    """Render ranked hits as a Rich table, or as JSON on stdout."""
    if as_json:
        metadata = metadata or {}
        payload = []
        for hit in hits:
            entry: dict[str, object] = {
                "item_id": hit.item_id,
                "path": hit.path,
                "title": hit.title,
                "score": round(hit.score, 4),
            }
            source_metadata = metadata.get(hit.path)
            if source_metadata:
                entry["metadata"] = source_metadata
            payload.append(entry)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if not hits:
        console.print("[yellow]No results.[/yellow]")
        return

    table = Table(title=heading)
    table.add_column("Score", style="cyan", justify="right")
    table.add_column("Title", style="green")
    table.add_column("Path", style="dim")
    for hit in hits:
        table.add_row(f"{hit.score:.3f}", hit.title, hit.path)
    console.print(table)


@app.command()
def search(
    query: str = typer.Argument(..., help="Text to search for"),
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
    model: str = typer.Option("", "--model", "-m", help="Filter embeddings by model"),
    k: int = typer.Option(10, "--top-k", "-k", help="Number of results to return"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON on stdout"),
) -> None:
    """Semantic search: embed QUERY and rank the corpus by cosine similarity."""
    from corpus_atlas.embedder import Embedder

    config = _load(config_path, profile)
    db = Database(config.db_path)
    model_filter = model if model else config.embedding.model

    ids, paths, titles, matrix = _load_retrieval_matrix(db, model_filter)

    # Image profiles embed the corpus with CLIP and the query with the aligned text
    # encoder, so a text query ranks against image vectors (cross-modal search).
    query_model = (
        config.embedding.text_model
        if config.embedding.modality == "image"
        else model_filter
    )
    if config.embedding.modality == "image":
        _require_image_deps()
    embedder = Embedder(query_model, device=config.embedding.device)
    embedder.load()
    query_vector = embedder.embed([query], batch_size=1, show_progress=False)[0]

    hits = rank(query_vector, matrix, ids, paths, titles, k=k)
    _emit_hits(hits, f"Top {len(hits)} for {query!r}", as_json, db.metadata_by_path())
    db.close()


@app.command()
def similar(
    path: str = typer.Argument(..., help="Path of the reference document"),
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
    model: str = typer.Option("", "--model", "-m", help="Filter embeddings by model"),
    k: int = typer.Option(5, "--top-k", "-k", help="Number of results to return"),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON on stdout"),
) -> None:
    """Find the documents most similar to PATH, excluding PATH itself."""
    config = _load(config_path, profile)
    db = Database(config.db_path)
    model_filter = model if model else config.embedding.model

    ids, paths, titles, matrix = _load_retrieval_matrix(db, model_filter)

    target = str(Path(path).expanduser().resolve())
    if target not in paths:
        console.print(f"[red]No embedded document at {target}.[/red]")
        console.print("[dim]Run 'extract' and 'embed' first, or check the path.[/dim]")
        raise typer.Exit(1)

    index = paths.index(target)
    hits = rank(matrix[index], matrix, ids, paths, titles, k=k, exclude_index=index)
    _emit_hits(
        hits,
        f"Most similar to {titles[index] or target}",
        as_json,
        db.metadata_by_path(),
    )
    db.close()


@app.command()
def info(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
) -> None:
    """Show database statistics and configuration."""
    config = _load(config_path, profile)
    db = Database(config.db_path)

    if config.profile:
        console.print(f"[bold]Profile:[/bold] {config.profile}")
    console.print(f"[bold]Database:[/bold] {config.db_path}")
    console.print(f"  Items: {db.item_count()}")
    console.print(f"  Embeddings: {db.embedding_count()}")

    stats = db.model_stats()
    if stats:
        stats_table = Table(title="Embedding Models")
        stats_table.add_column("Model", style="cyan")
        stats_table.add_column("Dimensions", justify="right")
        stats_table.add_column("Count", justify="right")
        for s in stats:
            stats_table.add_row(s["model"], str(s["dimensions"]), str(s["count"]))
        console.print(stats_table)

    config_table = Table(title="Configuration")
    config_table.add_column("Section", style="cyan")
    config_table.add_column("Key", style="green")
    config_table.add_column("Value")

    config_table.add_row("paths", "directories", str(config.paths.directories))
    config_table.add_row("paths", "patterns", str(config.paths.patterns))
    config_table.add_row("paths", "recursive", str(config.paths.recursive))
    config_table.add_row("embedding", "model", config.embedding.model)
    config_table.add_row("embedding", "modality", config.embedding.modality)
    if config.embedding.text_model:
        config_table.add_row("embedding", "text_model", config.embedding.text_model)
    config_table.add_row("embedding", "batch_size", str(config.embedding.batch_size))
    config_table.add_row("embedding", "device", config.embedding.device)
    config_table.add_row(
        "topic_modeling", "min_topic_size", str(config.topic_modeling.min_topic_size)
    )
    config_table.add_row(
        "topic_modeling", "n_neighbors", str(config.topic_modeling.n_neighbors)
    )
    config_table.add_row(
        "topic_modeling", "n_components", str(config.topic_modeling.n_components)
    )
    config_table.add_row("llm", "provider", config.llm.provider)
    config_table.add_row("llm", "model_name", config.llm.model_name)
    config_table.add_row("visualization", "output", config.visualization.output)
    console.print(config_table)

    db.close()


@app.command()
def profiles(
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
) -> None:
    """List the profiles defined in the configuration file."""
    try:
        path = resolve_config_path(config_path)
        names = list_profiles(path)
    except (ConfigError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    if not names:
        console.print("[yellow]No profiles defined.[/yellow]")
        return

    table = Table(title="Profiles")
    table.add_column("Name", style="cyan")
    table.add_column("Directories", style="green")
    table.add_column("Database", style="dim")
    for name in names:
        config = load_config(path, name)
        directories = ", ".join(str(d) for d in config.expanded_directories)
        table.add_row(name, directories, str(config.db_path))
    console.print(table)


@app.command()
def inspect(
    file: str = typer.Argument(..., help="File to extract and preprocess"),
    config_path: str = typer.Option(
        "",
        "--config",
        "-c",
        help="Path to TOML config file (default: auto-discovered)",
    ),
    profile: str = typer.Option(
        "", "--profile", "-p", help="Configuration profile to use"
    ),
) -> None:
    """Show the text one file contributes after extraction and preprocessing."""
    from corpus_atlas.extractor import _guess_title, extract_text
    from corpus_atlas.preprocess import PreprocessError, build_preprocessor

    config = _load(config_path, profile)
    path = Path(file).expanduser().resolve()
    if not path.is_file():
        console.print(f"[red]Not a file: {path}[/red]")
        raise typer.Exit(1)

    if config.embedding.modality == "image":
        _require_image_deps()

    try:
        if config.embedding.modality == "image":
            from corpus_atlas.captioner import Captioner

            captioner = Captioner(
                config.captioning.model, device=config.captioning.device
            )
            captioner.load()
            raw = captioner.caption(path)
            title = _guess_title(path)
        else:
            raw, title = extract_text(path)
    except Exception as exc:
        console.print(f"[red]Extraction failed: {exc}[/red]")
        raise typer.Exit(1) from exc

    try:
        preprocess = build_preprocessor(config.preprocess)
    except PreprocessError as exc:
        console.print(f"[red]Invalid preprocessing rule: {exc}[/red]")
        raise typer.Exit(1) from exc

    processed = preprocess(raw, path.suffix.lower().lstrip("."))
    label = config.profile or "no profile"
    if processed is None:
        console.print(
            f"[bold]{path.name}[/bold] ([dim]{label}[/dim]): "
            "[yellow]dropped by preprocessing[/yellow]"
        )
        return

    console.print(
        f"[bold]{path.name}[/bold]  title={title!r}  "
        f"raw {len(raw)} chars -> processed {len(processed)} chars  "
        f"([dim]{label}[/dim])"
    )
    console.print()
    console.print(processed, markup=False, highlight=False)


def main() -> None:
    app()
