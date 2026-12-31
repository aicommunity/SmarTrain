# Release Notes

## 0.0.17

Feature and quality release for the 24-lesson Learn programme and SmarTrain CLI.
Adds isolated non-credit practice replays for lessons 5–17 (with Windows
`MAX_PATH`-safe layout and storage cleanup), separates optional theory
self-check scores from practical mastery, improves multi-error check
diagnostics and clean first-run `learn doctor --json` output, enforces zero
Ruff/Mypy errors across the package (including `backends`), adds
`smartrain --version`, and synchronizes wheel third-party notices. Lessons and
saved progress from 0.0.15/0.0.16 remain valid without rechecking. See the
[upgrade instructions and release details](releases/0.0.17.md).

## 0.0.16

Maintenance release for the 24-lesson Learn programme. Temporary copies of the
learner's photographs are removed after training, unused weights can be deleted
from the storage panel, and a draft that failed to save is sent again. Lessons,
checks and progress records are unchanged. See the
[upgrade instructions and release details](releases/0.0.16.md).

## 0.0.15

Learn now includes 24 lessons and 57 checks. Six new lessons cover real
fastener images, evaluation and a required project using the learner's own
photographs. The previous 18-lesson programme retains its own completion
record. See the [upgrade instructions and release details](releases/0.0.15.md).

## 0.0.6

### Removed: canonical read legacy fallback environment flags

The following environment variables are **removed** from runtime. Setting them has no effect and does not emit warnings:

- `SMARTTRAIN_CANONICAL_READ` — ignored; unified/canonical read is always on.
- `SMARTTRAIN_ALLOW_LEGACY_READ_FALLBACK` — ignored; legacy read fallback is gone.

Use `smartrain update` / migration tooling for on-disk legacy layouts. See [`docs/refactor/legacy-compat-inventory.md`](refactor/legacy-compat-inventory.md).

## 0.0.3

### Run/model contract package (`run_model_contract`)

- Python import path: `smartrain/run_model_contract/` (`domain/`, `io/`, `gateway.py`). Replaces `smartrain/unified/` and `smartrain.orchestrators.unified_gateway`.
- On-disk snapshots unchanged: `.smartrain/unified/` (read fallback for legacy `.smartrain/canonical/`).
- Environment: `SMARTTRAIN_UNIFIED_WRITE`, `SMARTTRAIN_UNIFIED_DUAL_WRITE_MODE` (legacy `SMARTTRAIN_CANONICAL_*` write aliases accepted with deprecation warning).
- CLI: `smartrain migrate unified` (hidden alias: `migrate canonical`).
- Run layout helpers renamed: `preferred_run_model_path`, `materialize_preferred_run_model`, `normalize_ultralytics_run_layout`.
