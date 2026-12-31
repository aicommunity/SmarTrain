> Russian version: [../ru/getting-started/installation.md](../ru/getting-started/installation.md)

# Installation

The document describes the minimal steps to get started with `smartrain` from source.

## Requirements

- Python **3.10–3.13** (tested). Python 3.14 may work, but some dependency wheels (e.g. `click`/`torch`) are still uneven — prefer 3.12/3.13.

## Installation from source

On Windows 10/11 (x64) you can also install SmarTrain via the single-file Lite installer from
[GitHub Releases](https://github.com/aicommunity/SmarTrain/releases/latest) (includes CPython 3.13,
CLI, Learn, and offline HTML/PDF docs). To install from source:

```bash
cd /path/to/SmarTrain
pip install -e .
```

The `smartrain` command is registered via `pyproject.toml`.

## Additional dependencies

| Extra | Install | Purpose |
|-------|---------|---------|
| `dev` | `pip install -e ".[dev]"` | pytest, ruff, mypy |
| `learn-export` | `pip install -e ".[learn-export]"` | ONNX & ONNX Runtime for the Learn export lesson |
| `clearml` | `pip install -e ".[clearml]"` | ClearML experiment tracking |
| `sahi` | `pip install -e ".[sahi]"` | SAHI tiled inference |
| `export` | `pip install -e ".[export]"` or `smartrain deps install` | WeasyPrint PDF engine (optional; pandoc/ODT work from base install) |

Or install multiple extras: `pip install -e ".[dev,export]"`.

For Docker / CUDA 12.8 image: see [docker.md](./docker.md).

## Report export (PDF/ODT)

The **base** install includes `pypandoc-binary` (bundled `pandoc`) plus `fpdf2`/`odfpy` fallbacks — enough for ODT and basic PDF export in `smartrain analyze all` and `smartrain dataset report`.

For the optional **WeasyPrint** PDF engine (often better layout on Linux), install the `export` extra:

```bash
smartrain deps install
smartrain deps doctor
```

Manual equivalent:

```bash
pip install -e ".[export]"
```

If `smartrain deps doctor` reports WeasyPrint issues on Ubuntu/Debian, install system libraries:

```bash
sudo apt-get install -y libcairo2 libpango-1.0-0 libgdk-pixbuf2.0-0 libffi-dev shared-mime-info
```

To use a system `pandoc` instead of the bundled one, set `PANDOC=/full/path/to/pandoc` (see [environment variables](../reference/environment-variables.md)).

Base dependencies `fpdf2` and `odfpy` remain available as fallbacks when pandoc export is skipped or fails.

## Checking

```bash
smartrain --help
smartrain train --help
smartrain deps doctor
```

See also: [CLI: deps](../cli/deps.md).
