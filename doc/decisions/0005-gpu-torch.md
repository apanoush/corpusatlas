# 0005: Opt-in GPU build via dependency groups

Status: accepted

## Context

`pyproject.toml` pinned torch to the CPU wheel index (a `[[tool.uv.index]]` plus an
unconditional `[tool.uv.sources]` entry). That keeps the install small and portable, but
CLIP image encoding and BLIP captioning are the slowest parts of an image profile, and a
GPU would cut that time substantially. The question was how to offer a CUDA build without
breaking the "`uv sync` just works" default, including on macOS, where there is no CUDA
build at all.

Three uv mechanisms were considered, and the relevant ones were tested:

1. **Base dependency plus a CUDA extra**, the shape used on the maintainer's own machine.
   This is rejected by uv: `uv lock` fails with `Requirements contain conflicting indexes
   for package torch`. A base requirement and an extra requirement for the same package
   coexist when the extra is enabled, so uv cannot give them different sources. This shape
   is impossible, not merely undocumented.
2. **Two extras (`torch-cpu` / `torch-cuda`)**, uv's documented PyTorch pattern. It
   resolves, but torch then lives only in extras, and uv does not sync extras by default
   and has no default-extras setting, so a plain `uv sync` installs no torch at all.
3. **Environment markers** (`cu126` on Linux, CPU elsewhere). It resolves and needs no
   flags, but it forces CUDA wheels on every Linux user, including CPU-only machines, and
   is a platform guess rather than a choice.

## Decision

Use **dependency groups**, which uv resolves independently and lets one be a default:

- `torch-cpu` is listed in `[tool.uv] default-groups`, so `uv sync` and `uv run` install
  the CPU build on every platform.
- `torch-cuda` installs the CUDA 12.6 build from the `pytorch-cu126` index.
- The two groups are declared as conflicting, and `torch`/`torchvision` are sourced
  per-group via the `group` key in `[tool.uv.sources]`. Verified: bare `uv sync` installs
  `torch 2.13.0+cpu`, and `--group torch-cuda` selects `+cu126`.

The device is then a config choice: `device = "cuda"` (or `"mps"`) in `[embedding]`,
`[captioning]`, and `[llm]`.

## Rationale

- Groups give a working default (`uv sync` works everywhere) and a per-environment GPU
  opt-in, which extras cannot, because extras are not synced by default.
- Sampling both backends into the lockfile means a CPU user never downloads the CUDA and
  `nvidia-*` wheels, and a GPU user never has both torch builds installed.
- Switching CUDA versions is one edit (the index URL and the two source entries), matching
  the "one extra, change it by editing" decision for the backend.
- `topic_modeler._label_with_llm` previously mapped every non-CPU device to CUDA device 0,
  which silently broke `"mps"` and `"cuda:1"`; it now passes the configured device through
  (`cpu` to transformers' `-1`).

## Alternatives considered

- **Base dependency plus a CUDA extra.** Attempted; uv rejects it (above). Rejected.
- **Two extras.** Works but makes the default install broken until `--extra` is passed.
  Rejected as the default mechanism; it remains the documented uv pattern and is what the
  maintainer happens to use locally.
- **Environment markers.** Simplest to use, but downloads CUDA wheels for CPU-only Linux
  users and offers no choice. Rejected.
- **Making CUDA the platform default on Linux and CPU elsewhere.** Same drawback as
  markers, and it decides for the user.
- **`--torch-backend=auto`.** uv can auto-detect the GPU, but only in the `uv pip`
  interface, not `uv sync` in the project interface, so it cannot back a project default.

## Consequences

- Two install commands to document, and `uv sync --no-default-groups` is exact, so a
  consumer has to name the groups they want (`--group dev --group torch-cuda`).
- The CPU and CUDA groups may resolve to slightly different torch versions (the CPU group
  kept 2.13.0; the CUDA group took 2.14.1 on first resolution). This only affects exact
  numeric reproducibility across backends.
- Apple silicon has no CUDA build; it stays on the CPU group and can use `"mps"` for the
  embedding and captioning models.
- Changing the CUDA version means editing `pyproject.toml`, since a named index URL
  cannot be parameterised.
