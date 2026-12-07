# ADR: подсистема `smartrain learn`

## Статус

Accepted — 2026-12-07

## Контекст

SmarTrain — workspace-first CLI для YOLO. Нужен офлайн-курс: основы Ultralytics API и конвейер SmarTrain. Образец педагогической оболочки — VirtualComputer (`catalog.toml`, practice/transfer, progress, checks, локальный UI).

## Решение

1. Курс внутри пакета `smartrain` (`services/learn`, `workflows/learn`, `courses/`, `learn_ui/`).
2. Учебный корень (`SmarTrain-Learn` / `SMART_TRAIN_LEARN_ROOT`) отделён от боевого workspace.
3. Маршруты `operator` / `engineer` — один каталог юнитов, разные intro.
4. Device policy: CLI `--device` > `SMART_TRAIN_LEARN_DEVICE` > авто (GPU0 или cpu).
5. Проверки декларативны в `checks.toml`; CLI и UI вызывают один `check_task`.
6. Слои: `services/learn` не импортирует `workflows`.

## Последствия

- Package-data включает `courses/**` и `learn_ui/**`.
- Тяжёлые train-checks помечены `learn_slow` / `learn_gpu`.
- Курс обязан проходиться полностью на CPU; GPU — best-effort suite.
