# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Always use the project venv: `.venv/bin/python` (Python 3.14, with torch, ultralytics 8.4.226, fastapi, opencv installed). `.venv/bin/yolo` is the Ultralytics CLI that `train.py` shells out to.
- The `ultralytics/` git submodule is the pinned Ultralytics fork. `model-blueprint` prepends it to `sys.path` so blueprint builds match the submodule source; other tools import the pip-installed copy in `.venv`.
- No test suite or linter is configured for the toolkit itself (the submodule has its own `tests/`).
- Docs and user-facing messages are written in Chinese.

## What this repo is

A spec-driven toolkit around the Ultralytics fork. Every tool follows the same shape: a markdown spec (`SPEC.md` / `VAL.md` / `EXPORT.md` / `BLUEPRINT.md`) defining a versioned schema, a Python CLI entry point, and an example config under `configs/`. The specs are contracts — change the spec and the tool together.

**The run directory is the central contract.** Training creates it; validation and export read from it and write back into it; the web UIs only display what is on disk (the filesystem is the source of truth — no database).

```
<project>/<id>/
├── tags.json                 # flat traceability tags (git, package versions, hashes)
├── provenance/
│   ├── manifest.json         # authoritative record (schema train/v1)
│   ├── model.yaml / data.yaml / pretrained.json / environment.json / git.json
├── args.yaml                 # ultralytics-resolved hyperparameters
├── results.csv, console.log
├── weights/{best,last}.pt    # fixed location; no tool moves or rewrites these
├── val/                      # written by val/v2
└── export/                   # written by export/v2 (flat: <id>.onnx + <id>_onnx.json)
```

## Tools

| Path | Schema | Entry point | Spec |
|---|---|---|---|
| `tools/training/` | `train/v1` | `train.py` (`run` / `verify` / `report` / `backfill`) | `SPEC.md` |
| `tools/val/` | `val/v2` | `val.py` (`run`), `server.py` (web UI) | `VAL.md` |
| `tools/export/` | `export/v2` | `export.py` (`run`) | `EXPORT.md` |
| `tools/model-blueprint/` | — | `blueprint.py` (`render` / `check` / `serve`) | `BLUEPRINT.md` |
| `tools/data-tools/` | — | `datatools.py`, `server.py` (web UI) | `README.md`, `DATAOPS.md`, `ADVANCED.md` |
| `tools/webui/` | — | `run.py` (FastAPI) + `frontend/` (Vue 3 + Vite) | `README.md` |

Architecture notes that span files:

- **`tools/training` records single runs only.** It deliberately does not manage experiments or ablations — do not add baseline/variable-comparison fields to its manifest. Experiment design lives outside `train/v1`.
- **`tools/val` and `tools/export` reuse each other's provenance helpers** (`provenance.py` in each directory is a near-duplicate: dataset fingerprints, checkpoint fingerprints, env fingerprints). They spawn per-model workers via an internal `_one JOB.json` subcommand so one crash doesn't kill the batch.
- **`tools/webui` reuses `tools/val/server.py` by loading it as a module** (`scanner._load_val_server()` via `importlib`), so run scanning, grouping, and result loading stay in one implementation. Model-YAML features shell out to `model-blueprint/blueprint.py`.
- **Configs resolve paths relative to the config file's directory**, not the cwd. `train.name` must equal `id`; the tool owns `project`/`name`.

## Common commands

```bash
PY=.venv/bin/python

# Training (validate with --dry-run first: builds the model, fingerprints data, prints the command)
$PY tools/training/train.py run tools/training/configs/train.example.yaml --dry-run
$PY tools/training/train.py run <config>.yaml
$PY tools/training/train.py verify /data/runs/<id>     # exit 0 ok, 1 activation, 2 params, 3 data copy, 4 missing
$PY tools/training/train.py report /data/runs -o report.md

# Validation / export (write back into each run)
$PY tools/val/val.py run <config>.yaml
$PY tools/export/export.py run <config>.yaml

# Model blueprint
$PY tools/model-blueprint/blueprint.py check model.yaml
$PY tools/model-blueprint/blueprint.py render model.yaml -o out.html
$PY tools/model-blueprint/blueprint.py serve --port 8765

# Standalone web UIs (val server and data-tools both default to port 8765)
$PY tools/val/server.py --root /data/runs --port 8765
$PY tools/data-tools/server.py --port 8765

# Unified workbench (FastAPI serves frontend/dist when built)
$PY tools/webui/run.py --root /data/runs --port 8780
cd tools/webui/frontend && npm install && npm run dev   # dev server on :5173
cd tools/webui/frontend && npm run build                # produces dist/ for FastAPI to serve
```

## Hard rules (from the specs)

- `model:` must be a YAML with explicit `activation:` and `nc:`; pretrained weights go in `pretrained:` (never `model: *.pt` for custom architectures — the embedded YAML silently resets the activation to SiLU).
- `nc` must equal the dataset class count, or the config sets `allow_nc_remap: true` and the run is flagged as a variant.
- Never overwrite an existing run directory; pick a new `id`.
- `verify` must exit 0 before a run's results are usable; `checks.structure_matches == true` is the acceptance gate.
- Comparability requires matching `data_yaml_sha256`, `split_fingerprint`, `pretrained` hash, `seed`, `imgsz`, `epochs`, `batch`.
- Run naming convention: `<model>__<dataset>__<variable>__<YYYYMMDD-HHMM>` (double underscore separators).
