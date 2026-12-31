> Russian version: [docs/ru/README.md](https://github.com/aicommunity/SmarTrain/blob/main/docs/ru/README.md)

# Smart Train (`smartrain`)

A CLI toolkit for preparing YOLO datasets, training models, running queues, and analyzing runs.

## Install on Windows

Windows 10 22H2 and Windows 11 (x64) users can install SmarTrain with the single-file Lite installer
from the [latest GitHub release](https://github.com/aicommunity/SmarTrain/releases/latest). It
includes the CLI, a local Learn course, and offline HTML/PDF documentation. Keep an internet
connection during setup; the installer downloads only the selected CPU or supported NVIDIA CUDA
profile and verifies each file by SHA-256.
- The wizard can install its portable CPython 3.13 or create an isolated environment with an
  existing CPython 3.13. CUDA requires a compatible NVIDIA GPU and driver; the installer does not
  install GPU drivers or CUDA Toolkit. AMD and Intel systems can use CPU.
- The Start menu provides SmarTrain console, Learn, and documentation shortcuts. Workspace and
  Learn data are stored under the current user's `Documents\SmarTrain` folder and remain after
  update or uninstall.

The Learn course in this source tree has **24 lessons** and assumes basic Python skills.
In lessons 1–18 you write functions in seven exercises and build a script to train,
validate and run a detector on synthetic data. Lessons 19–21 use 76 real photographs
of bolt heads and nuts. In lessons 22–24 you label your own photos, compare two
experiments on validation data and defend your choice on a separate test series.
The course runs on CPU. The [first-run guide](docs/learn/first-run.md) covers model
preparation and the local annotation tool. An installed release may have an earlier
course. Run `smartrain learn list` to check.

On first use, Learn asks for your name if the course folder has no saved profile. Updates keep existing profiles. Click your name in the header to edit it.

For ONNX export from PyPI, run `python -m pip install "smartrain[learn-export]"`. Lite includes ONNX and the CPU runtime. The Learn server accepts local connections only. Preview credit for verified 0.0.13 work with `smartrain learn upgrade st_05_analyze`. Start an updated attempt with `--apply`.

## Install from PyPI on Linux

The bundled Windows installer is Windows-only. On Linux, install the Python package and start the
same CLI and Learn tools with:

```bash
python3 -m pip install smartrain
smartrain --help
smartrain learn ui
```

## Quick start

Requirements: Python `3.10+`.

```bash
git clone https://github.com/aicommunity/SmarTrain.git
cd SmarTrain
pip install -e .
```

Work from the project root (current directory):

```bash
smartrain deploy
smartrain scan
smartrain merge --dataset ds_a --dataset ds_b --classes "class_a,class_b"
smartrain train --data 2026-01-01_12-00-00-merged --device 0 -y
```

Offline learning course (neural network foundations, YOLO, and SmarTrain CLI):

```bash
smartrain learn doctor
# Prepare pinned base weights once when online:
smartrain learn doctor --prefetch
smartrain learn start ml_01_neural_networks
# answer the introductory quiz in the browser UI, or use --answers answers.json
smartrain learn check --device cpu --answers answers.json
smartrain learn ui
```

See [the Learn first-run guide](docs/learn/first-run.md).

## What's included

- Single entry point: `smartrain` (module `smartrain.cli`).
- Single-workspace model: `raw_data/`, `datasets/`, `runs/`, `analytics/`, `models/`, `inference/`, `tmp/`.
- Pipeline support: `scan -> merge -> train -> analyze`.
- Offline course: `smartrain learn` with 24 lessons, one learning programme, illustrated theory,
  CLI checks, and a local browser helper.
- Additional tools: `queue`, `registry`, `dataset` (`report`, `rename`, `convert`), `model`, `normalize-data-yaml`, `migrate`, `migrate-models`, `clearml-upload`, `plot`, `sahi`, `heatmap`, `orient`, `rotate`, `vis`, `deps`.
- Internal package layout is being cleaned up from a flat root into domain folders:
  - `smartrain/providers/*` for provider CLI/index/state internals
  - `smartrain/core/runtime/*` for runtime environment profiling helpers
  - `smartrain/workflows/*` for scenario-specific internals (`inference`, `testing`, etc.)

## How it works

`smartrain` uses a single workspace root and builds a process around file contracts:

- `scan` synchronizes sources and updates the dataset catalog;
- `fusion` generates the final dataset for training;
- `train` creates a run directory with metrics and metadata;
- `analyze` and `registry` work on artifacts in `runs/`.

Run artifact layout:

- `runs/<dataset>/<run>/models/` stores model artifacts (`.pt/.onnx/.engine/.trt`).
- `runs/<dataset>/<run>/tmp/` stores runtime/temporary service files.
- Each model artifact can have sidecar metadata: `<filename>.meta.json`.
- Multiple artifacts of the same format are supported in one run (for example, several `trt` variants).

## Key commands

| Command | Purpose |
|---|---|
| `smartrain deploy` | Initialize the workspace structure |
| `smartrain scan` | Synchronize sources and update the dataset catalog |
| `smartrain merge` | Build the final training dataset |
| `smartrain train` | Train and validate YOLO models |
| `smartrain inference` | Run inference on folder or dataset split, save JSON report, dual performance profile, and environment artifact |
| `smartrain queue` / `smartrain queue-run` | Manage and run the command queue |
| `smartrain analyze` | Summaries, run comparison, PR curves, and inference benchmarks |
| `smartrain registry` | Catalog run artifacts and promoted models |

## Documentation

Current documentation is organized into sections in `docs/`:

- [Documentation navigation](https://github.com/aicommunity/SmarTrain/blob/main/docs/index.md)
- [Getting started and core workflows](https://github.com/aicommunity/SmarTrain/blob/main/docs/getting-started/quickstart.md)
- [CLI guide](https://github.com/aicommunity/SmarTrain/blob/main/docs/cli/overview.md)
- [Inference JSON/artifact contract](https://github.com/aicommunity/SmarTrain/blob/main/docs/cli/inference.md)
- [API and format reference](https://github.com/aicommunity/SmarTrain/blob/main/docs/reference/api.md)
- [Architecture and diagrams](https://github.com/aicommunity/SmarTrain/blob/main/docs/development/architecture.md)

## Testing

```bash
pip install -e ".[dev]"
pytest
```

## Important details

- Interactive mode starts only when a command is launched with zero arguments (TTY required).
- Interactive dataset commands: `fusion`, `augment`, `balance`, `stats`, `roi`, `orient`, `inference`, `prune`; plus `train`.
- Dataset cleanup command: `prune` (`prune empty` for empty pairs, `prune dedup` for duplicate images by content, `prune classes` for unused classes, `prune size` for labels smaller than `NxM` with default `20x20`; by default this mode removes images with no labels left unless `--no-drop-empty-images` is set).
- If any arguments are provided but required ones are missing, commands return a clear "incomplete arguments" error instead of interactive prompts.
- Command help now includes practical `Examples` / `Quick examples` blocks for common workflows.
- `smartrain balance` presets:
  - `--preset weights-safe` for conservative balancing
  - `--preset rfs-aggressive` for stronger tail upsampling
  - `--preset hybrid-default` as a general default
  - `--preset hybrid-aug-tail-budget` for constrained-growth hybrid-aug with tail-first budgeting and head trim
- `smartrain balance` eval splits: `--eval-coverage` is on by default (keeps `val`/`test` non-empty when possible and improves class coverage there); use `--no-eval-coverage` to disable. The interactive wizard asks for this option.
- External provider inference capability gaps for non-detection tasks are explicit in report contract:
  - `summary.capability_gap_images` shows how many images fell back to degraded payload
  - classification degraded payload: `images[].task_outputs.classification = {}`
  - segmentation degraded payload: `images[].task_outputs.segments = []`
- For `hash --validate`: `0` for a match, `1` for a mismatch, `2` for an error.
- By default, the workspace queue uses `queue.txt` and `tmp/status.txt`.
- Device selection in `train`, `test`, and `inference`:
  - `--device 0` / `--device cuda:0` to use GPU 0
  - `--device cpu` to force CPU
  - Interactive mode accepts number, token (`cpu`, `0`, `cuda:0`) or GPU name
  - If `--device` is omitted, default is `GPU 0` when CUDA is available, otherwise `cpu`
- `train resume` recovery behavior:
  - failed resume attempts are persisted in `training_metadata.json` (`resume_attempts`)
  - if `train/weights/last.pt` is still present after failure, run remains resumable for the next retry
  - run discovery for `resume`/`analyze`/`registry` includes runs with core train artifacts even when metadata is missing
- PyTorch CUDA policy:
  - default target is CUDA 12.8 wheels (`cu128`)
  - if current environment already has `torch` with CUDA `13.x`, `smartrain` keeps it and does not downgrade
  - to apply policy in the current environment: `smartrain deps sync-torch`
- Report PDF/ODT export:
  - base install includes bundled pandoc (`pypandoc-binary`) and `fpdf2`/`odfpy` fallbacks
  - `smartrain deps install` or `pip install -e ".[export]"` for optional WeasyPrint PDF engine
  - check readiness: `smartrain deps doctor`

Completion setup:
  - automatic best-effort setup runs on first `smartrain` launch after install;
  - manual fallback:
    - `smartrain --install-completion`
    - `smartrain --show-completion`

## Common workflows

Scanning with an explicit source list:

```bash
smartrain scan --datasets-list /path/to/workspace/raw_data/datasets_list.txt
```

Check dataset hash:

```bash
smartrain hash --dataset my_dataset
smartrain hash /path/to/dataset --validate a1b2c3d4
```

Starting a queue without opening a GUI terminal:

```bash
smartrain queue run --no-gui
```

Quick run overview:

```bash
smartrain analyze scan
smartrain analyze export-table -o runs_summary.csv
```

Train and inference with explicit device:

```bash
smartrain train --data my_dataset --model yolo11n.pt --device 0
smartrain test --run ./runs/my_dataset/my_run --formats onnx,engine --device cpu
smartrain inference --model-name my_model --data-mode folder --source-dir ./images --device cpu
smartrain inference --weights ./runs/my_run/models/my_run.engine --data-mode folder --source-dir ./images --perf-warmup-images 10
```

## Running long jobs over SSH (tmux)

For long training runs on a remote server, use `tmux` so the job survives SSH disconnects.

Install `tmux` once (Ubuntu/Debian example):

```bash
sudo apt-get update
sudo apt-get install -y tmux
```

Minimal workflow:

```bash
tmux new -s smartrain-train
smartrain train --data my_dataset --model yolo11n.pt --device 0
```

- Detach without stopping the training: `Ctrl+B`, then `D`
- Re-attach after reconnecting: `tmux attach -t smartrain-train`
- Stop training gracefully from attached session: `Ctrl+C`
- Close an unused session: `tmux kill-session -t smartrain-train`

You can also use helper scripts from `scripts/`:

```bash
./scripts/tmux_train_start.sh --session smartrain-train -- smartrain train --data my_dataset --model yolo11n.pt --device 0
./scripts/tmux_train_attach.sh --session smartrain-train
./scripts/tmux_train_stop.sh --session smartrain-train
```

Optional: keep a file log while preserving live console output:

```bash
./scripts/tmux_train_start.sh --session smartrain-train -- bash -lc 'smartrain train --data my_dataset --model yolo11n.pt --device 0 2>&1 | tee -a runs/train.log'
```

### Operations quick recipes

Check active tmux sessions:

```bash
tmux ls
```

See whether training process is still alive in session:

```bash
tmux list-panes -t smartrain-train -F '#{pane_current_command} #{pane_pid}'
```

Recover live console output after reconnect:

```bash
tmux attach -t smartrain-train
```

If already attached elsewhere, force re-attach:

```bash
tmux attach -d -t smartrain-train
```

Graceful stop and cleanup:

```bash
./scripts/tmux_train_stop.sh --session smartrain-train
tmux kill-session -t smartrain-train
```

### FAQ (tmux over SSH)

**Session exists, but no new output appears. What to check first?**
- Re-attach with force detach: `tmux attach -d -t smartrain-train`
- Check current pane command: `tmux list-panes -t smartrain-train -F '#{pane_current_command} #{pane_pid}'`
- If your training wrote logs via `tee`, inspect the log file (for example `runs/train.log`).

**I accidentally closed SSH. Did training stop?**
- Usually no, if it was started inside `tmux`.
- Reconnect and run: `tmux ls`, then `tmux attach -t smartrain-train`.

**Ctrl+C does not stop the run from my current shell.**
- Ensure you are attached to the right `tmux` session/window first.
- Or send interrupt explicitly: `./scripts/tmux_train_stop.sh --session smartrain-train`.

**How to quickly find the latest training logs?**
- Example pattern:
  - `ls -lt runs | head`
  - `tail -n 200 runs/train.log` (if you used `tee -a runs/train.log`)

**How to clean up stale tmux sessions?**
- List sessions: `tmux ls`
- Remove one: `tmux kill-session -t <session>`
- Remove all server sessions (careful): `tmux kill-server`

## Developers

- [@palexab](https://github.com/palexab)
- [@greisersem](https://github.com/greisersem)

### Learning at your own pace

Open the theory of any lesson. The first four require six correct answers each. When you
change an answer, Learn keeps the other choices and their feedback; each failed question
lists a direct link back to it. Optional self-checks show your latest theory score in the
lesson list separately from practical mastery and offer explanations on request without
affecting credit.

In lessons 5–17, click a credited exercise on the **Practice** tab to inspect its prompt and
result, solve it again from the starter, or experiment on your accepted solution in an
isolated replay copy without changing credit. In **Files**, preview saved output or reveal
its exact location. Use **Disk space and cleanup** to review and remove selected result
copies, unused experiment weights, or replay copies; projects, achievements and model
caches stay in place.


Keep the same workspace and active attempts. Lesson 21 uses the model from lesson 20.
Lessons 23 and 24 use the data and experiment selected in the preceding lessons.
A previous 18-lesson completion is recorded separately from completion of all 24 lessons.
