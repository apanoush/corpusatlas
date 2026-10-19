# Example split configuration

Shared defaults live in `config.toml`; each named profile is its own file in `profiles/`.
The filename stem is the profile name.

```bash
uv run corpus-atlas profiles -c examples/config/config.toml
uv run corpus-atlas info -p papers -c examples/config/config.toml
uv run corpus-atlas run -p papers -c examples/config/config.toml
```

Three profiles are included, each showing a different part of the configuration:

| Profile | Corpus | Shows |
|---|---|---|
| `notes` | Markdown notes | a text profile with explicit database and map paths |
| `papers` | PDFs | an external catalogue database as the source, and abstract extraction |
| `art_references` | images | image modality: BLIP captions and CLIP vectors |

Paths use `~/...`, so they are illustrative rather than runnable as-is.

The default `profiles_dir` is the `profiles/` directory next to the configuration file, so
no `profiles_dir` key is needed here. To add a corpus, drop `<name>.toml` in `profiles/`
and select it with `-p <name>`; it inherits everything it does not set from `config.toml`.
See [docs/profiles.md](../../docs/profiles.md).
