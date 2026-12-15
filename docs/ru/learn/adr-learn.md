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
7. Каждая тема имеет общую теорию и route-specific разделы; курс использует локальные иллюстрации и ограниченный безопасный Markdown-рендерер.
8. Прогресс v2 хранится по маршрутам. При миграции v1 подтверждённые уроки привязываются по `verified_files`; неподтверждённое общее состояние сохраняется в последнем выбранном маршруте.

## Последствия

- Package-data включает `courses/**`, `courses/illustrations/*.svg` и `learn_ui/**`.
- Тяжёлые train-checks помечены `learn_slow` / `learn_gpu`.
- Курс обязан проходиться полностью на CPU; GPU — best-effort suite.
- Переключение маршрутов меняет lesson view и сохраняет несохранённый код в исходном маршруте до смены состояния.

## Learn API 0.0.11

В локальном сеансе клиент передаёт `X-ST-Token`. Проверки Host и Origin действуют для всех
изменений. `POST /api/jobs` принимает обязательный тест целиком. `POST /api/self-check`
сохраняет ответы отдельно от прогресса. При ошибке диагностика содержит `hint`.
`POST /api/self-check/review` принимает `id`, `track`, `submission_id` и `question_id`.
Разбор доступен для ошибки последней самопроверки этой версии и попытки.

`POST /api/project/open` сверяет ожидаемый `attempt_id`. `POST /api/results/open`
принимает `id`, `track`, `attempt_id`, `job_id`. Для `POST /api/results/reveal` добавьте
относительный `path` из `GET /api/results/{job_id}/files`. Для CSV запрос `file?path=…`
возвращает `records` с заголовком и до 200 записей в пределах 512 КиБ.

`GET /api/storage?offset=0` возвращает до 50 результатов. `POST /api/storage/cleanup` с
`job_ids` и `dry_run=true` выдаёт `fingerprint`. Для удаления передайте тот же набор ID,
отпечаток и `dry_run=false`. При конфликте 409 сформируйте новый план. Поля `files` и
`remaining` показывают фактический итог операции.
