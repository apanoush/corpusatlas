# 0003: Configuration discovery and path expansion

Status: accepted

## Context

Every command defaulted to `-c config.toml` in the current directory, so a personal
configuration had to be passed explicitly on every invocation. The project also wanted
`$VAR` references in paths (for example `$papers`), which `Path.expanduser()` does not
handle, while the sibling `biblio` tool already used `$papers` in its config.

A tool needs a platform-appropriate place to look for configuration, which in Rust is the
`directories` crate (`ProjectDirs::from("", "", "app").config_dir()`).

## Decision

1. **Discover the configuration file** in this order, first match winning:
   1. `-c/--config PATH`
   2. `$CORPUS_ATLAS_CONFIG`
   3. `platformdirs.user_config_dir("corpus-atlas") / "config.toml"`
   4. a user-created `config.toml` in the current directory (the repository ships
      `examples/config/config.toml`)
   5. otherwise raise `ConfigError` listing the locations searched
2. **Add `platformdirs`** as a dependency to provide the platform directory.
3. **Expand environment variables and `~`** in `paths.directories`, `paths.db_path`,
   `source.db_path` and `visualization.output` via a small `expand_path()` helper.

## Rationale

- `platformdirs` is the Python counterpart of Rust's `directories`, so the behaviour is
  the same idea with the same XDG semantics on Linux and correct paths elsewhere.
- User configuration winning over a project-local config matches how the tool is used:
  the personal papers profile is the everyday default, and the example under
  `examples/config/config.toml` is selected explicitly with `-c`. This also means a
  checkout cannot silently shadow the personal profile.
- An environment variable gives scripts and tests an unambiguous override without
  touching the filesystem.
- `expand_path()` mirrors `shellexpand`, so `$papers` works the same as in the sibling
  biblio configuration.

## Alternatives considered

- **Standard-library XDG lookup, no dependency.** Works on Linux (the only platform in
  use) in about ten lines, but is wrong on macOS and Windows and reimplements a solved
  problem. Rejected in favour of the maintained library.
- **Environment variable only (`$CORPUS_ATLAS_CONFIG`).** No directory search and no
  precedence question, but requires the variable to be exported everywhere.
- **A project-local config ahead of the user config.** More conventional for project
  tools, but it would shadow the personal profile whenever the command runs inside a
  checkout, which is the common case here. Rejected.
- **No expansion, absolute paths only.** Rejected: `$papers` is how the neighbouring tool
  already refers to this corpus.

## Consequences

- `platformdirs` is now a runtime dependency. It is small and pure Python, so it does not
  affect the CLI startup work.
- Running a bare `corpus-atlas` command inside a checkout uses the personal configuration
  rather than the repo's; use `-c config.toml` when developing the tool.
- `$VAR` expansion depends on the variable being set; an undefined variable is left
  literal and surfaces later as a missing file, rather than being dropped silently.
- Discovery errors name every location tried, so a misconfigured environment is quick to
  diagnose.
