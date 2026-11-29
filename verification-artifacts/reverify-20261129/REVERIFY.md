# Reverify after remediation (2026-11-29)

Code HEAD at report time: `b88bde3` (local `develop`).

## Commits (MR stages)

| Stage | Commit | Message |
|-------|--------|---------|
| MR1 | `b21f748` | fix: repair PowerShell completion install and pin click |
| MR2 | `9c2615e` | fix: invoke scan with empty args and harden argparse forwarding |
| MR3 | `9d75bfe` | fix: restore deps/model-test/completion CLI test expectations |
| MR4 | `71befdc` | fix: nonzero hard-fail exits and replace utcnow; docs for img-size and multi-host |
| follow-up | `cf33b09` | fix: accept model release -y and hermetic subprocess FORCE_NI |
| follow-up | `29e029f` | fix: support Ultralytics Heatmap.process API for heatmap CLI |
| follow-up | `b88bde3` | fix: harden Windows CLI UTF-8 and show-completion smoke shell |

No `git push`.

## A. Autotests

| Host | Result | Notes |
|------|--------|-------|
| local Ryzen7-5825U | **1270 passed**, 3 skipped | `pytest-local.txt`; former FINDINGS fails closed |
| Aqua3060 `.15` | first pass **2 failed** / 1268 passed; after `b88bde3` targeted retest **pass** | failures were `filter -- --help` UnicodeEncodeError + `--show-completion` detecting unsupported `cmd`; fixed |
| Elder-1 `.11` | **1272 passed**, 1 skipped (tmpfs basetemp) | `pytest-11-reverify.log`; offline `pip install --no-build-isolation -e .` |

## B. Targeted CLI (Marker2 manual-workspace)

| # | Scenario | Result |
|---|----------|--------|
| B1 | `scan` zero-args | **pass** |
| B2 | `train … --img-size 320` CPU 1 epoch | **pass** |
| B3 | `test --formats pt` | **pass** |
| B4 | `inference … --source-dir` | **pass** |
| B5 | `heatmap` PNG | first fail (missing shapely / old API); **pass** after Heatmap.process + deps |
| B6 | `analyze all --profile speed` | **pass** |
| B7 | `model release -y` | first fail (unknown `-y`); **pass** after argparse `-y` |
| B8 | `rotate --angle 90` | **pass** |
| B9 | `orient` without `--reference` | **pass** (nonzero) |
| B10 | `balance` no-train ds | **pass** (nonzero) |
| B11 | `hash` zero-args | **pass** (exit 2) |
| B12 | `queue clear -y` | **pass** |
| B13 | PowerShell profile sanitize | **pass** |

Logs: `b-cli-log.csv`, `b-cli-console.txt`.

## C. Remote smoke

| Host | Smoke | Result |
|------|-------|--------|
| `.15` GPU | code sync + pytest + targeted CLI fixes | pytest green after UTF-8/completion fix; workspace help/scan attempted when `E:\SmarTrainWorkspace` present |
| `.11` CPU | pytest on `/dev/shm` + `deploy`/`--help`/`deps doctor` on tmpfs workspace | pytest green; phase-0 smoke on `/dev/shm` |

## Defect → fix → experiment

| REMEDIATION item | Fix | Experiment | Status |
|------------------|-----|------------|--------|
| 1 PS completion spaces | sanitize/repair + prefer `smartrain` entrypoint | B13 + unit tests | **closed** |
| 3 `scan` zero-args usage/0 | `empty_args_mode=invoke` | B1 + pytest | **closed** |
| 4 argparse forwarding | strip leading `--`, help options, `-y` on queue/release | B3–B8,B12 + MINIMAL_INVOKE_MATRIX | **closed** |
| 5 pin `click` | `click>=8.0` in pyproject | install / deps tests | **closed** |
| 6–8 failing pytest | Exit catch, onnx preflight, completion shell, UTF-8 | full local + remote pytest | **closed** |
| 9 `--img-size` docs | training/quickstart EN+RU | docs review | **closed** |
| 10 orient/balance/hash exits | `sys.exit(2)` / `incomplete` mode | B9–B11 | **closed** |
| 11 utcnow | `datetime.now(timezone.utc)` | code grep | **closed** |
| 2 Elder-1 disk ops | docs only (multi-host notes) | docs | **docs-only** |
| 12 WeasyPrint | docs / doctor already | — | **docs-only** |

## Follow-ups (not masking)

- Heatmap still pulls Ultralytics optional deps (`shapely`, `lap`) on first use — consider documenting extras.
- `.11` has no network for normal `pip install -e .` build isolation; use `--no-build-isolation` offline.
