# 0007: Profiles in a directory

Status: accepted

## Context

[0001](0001-profiles-and-preprocessing.md) placed profiles inline under `[profiles.<name>]`
in the single `config.toml`, on the grounds that one file keeps the whole setup reviewable
and lets a profile inherit the shared defaults by deep merge. That worked while a profile
was a short list of overrides.

The personal configuration has since grown. A profile can now carry `[paths]`,
`[source]`, `[preprocess]` with per-extension rule lists, `[embedding]` and
`[visualization]`, and several corpora live in one file. The shared defaults, which are
what actually wants to be read and reviewed, are now a small part of a file dominated by
profile bodies. The user asked to separate the two.

This is a size problem, not a lifecycle one: the profiles do not need separate ownership
or versioning, and the merge semantics of 0001 are still wanted.

## Decision

1. **Allow profile bodies in their own files.** A profile is declared inline under
   `[profiles.<name>]` or as a `<name>.toml` file in the profiles directory. A file holds
   the same section shape as the inline table, without the `[profiles.<name>]` wrapper,
   and the filename stem is the profile name.
2. **Default the directory to `profiles/` next to the configuration file.** Resolved from
   the discovered config's directory, so the normal personal config reads
   `~/.config/corpus-atlas/profiles/` and a `-c examples/config/config.toml` dev config
   reads `examples/config/profiles/`. A new top-level `profiles_dir` key overrides it; a
   relative value resolves against the configuration file's directory.
3. **Combine inline tables and files**, and make a name declared in both an error rather
   than a silent precedence. Files are read sorted, and a filename that is not a simple
   identifier is rejected (reusing `IDENTIFIER_RE`).
4. **Change nothing else.** `_deep_merge` and the derived database and map names of 0001
   are untouched, so a profile behaves identically wherever it is declared.

## Rationale

- Splitting the profile bodies from the defaults shrinks the file the user reads day to
  day to the part they actually share, which is the stated goal.
- Deriving the directory from the configuration file rather than hard-coding the XDG path
  keeps the locality that [0003](0003-config-discovery.md) establishes: whichever config
  wins discovery, its profiles sit beside it. For the everyday personal config this *is*
  `~/.config/corpus-atlas/profiles/`.
- Reusing the existing merge and derivation means the CLI, the `profiles` and `info`
  commands, and the unknown-profile error are unchanged, as is every existing inline
  config.
- Erroring on a duplicate name avoids the worst failure mode of two sources: editing an
  inline table while a same-named file silently wins (or the reverse).

## Alternatives considered

- **Per-profile `include = "path.toml"` inside `[profiles.<name>]`.** The smaller change,
  but it leaves a stub per profile in the main file and adds a special case inside the
  merge. The directory scan reuses the existing pieces and leaves the main file cleanest.
- **Always the XDG directory, ignoring which config was loaded.** Simpler to state, but a
  `-c examples/config/config.toml` dev config and its local profiles would then live in
  different directories, which is the surprise 0001 and 0003 were avoiding. Rejected in
  favour of following the config file.
- **Keep everything in one file.** Rejected: that is the problem being solved.
- **A `profiles/` directory as the only declaration site.** Would break every existing
  inline config, including the example under `examples/config/`, for no benefit. Both are
  kept.

## Consequences

- `config.py` gains `profiles_directory()`, `_read_profile_files()` and
  `_collect_profiles()`; `list_profiles` and `load_config` route through them.
- A profile file that is not valid TOML fails when it is read, like the main file; the
  error names the file.
- Two places can now define a profile, so the duplicate check is the guard; `profiles`
  lists the union, sorted.
- The `profiles/` directory is not created by the tool; a missing directory simply means
  there are no file profiles.
