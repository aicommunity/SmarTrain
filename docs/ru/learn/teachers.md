# Памятка преподавателю

## Маршруты

- **operator** — быстрее, акцент на CLI SmarTrain.
- **engineer** — глубже, акцент на Ultralytics Python API.

Один каталог блоков; меняются intro и подача.

## Сценарий 90–120 минут

1. `learn doctor` + `ult_01_dataset` (15 мин)
2. `ult_02_train` на CPU или GPU (25 мин)
3. `st_01_workspace` + `st_02_scan` (20 мин)
4. `st_04_train_cli` или разбор связи с Ultralytics (25 мин)
5. По желанию UI: `learn ui` (15 мин)

## Проверки

Practice → transfer. Подсказки не штрафуют. CUDA-only checks пропускаются без fail, если GPU нет.

## Пилот

Включите локальную статистику в UI при необходимости (activity journal). Код и абсолютные пути не собираются автоматически в обезличенном экспорте activity.
