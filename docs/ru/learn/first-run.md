# Первый запуск курса SmarTrain Learn

## Установка

```bash
pip install -e ".[dev]"
```

## Проверка окружения

```bash
smartrain learn doctor --json
```

Смотрите `device.cuda_available` и `catalog_problems`.

## Старт

```bash
smartrain learn list
smartrain learn start ult_01_dataset
smartrain learn check --device cpu
```

Учебный корень по умолчанию: `./SmarTrain-Learn` (или `SMART_TRAIN_LEARN_ROOT`).

## UI

```bash
smartrain learn ui --port 8765
```

На Linux по SSH:

```bash
SMART_TRAIN_LEARN_NO_BROWSER=1 smartrain learn ui --no-browser --port 8765
# с вашей машины: ssh -L 8765:127.0.0.1:8765 user@host
```

## Device

- `SMART_TRAIN_LEARN_DEVICE=cpu` или `0`
- `smartrain learn check --device cpu`
