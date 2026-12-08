# Первый запуск курса SmarTrain Learn

## Windows

Установите Full или Lite из [последнего выпуска SmarTrain](https://github.com/aicommunity/SmarTrain/releases/latest), затем откройте «Пуск → SmarTrain → SmarTrain — Обучение». Установщик уже включает Python, курс и локальный сервис; отдельная установка Python для Learn не нужна. Учебные проекты и прогресс сохраняются в `Документы\SmarTrain\Learn` текущего пользователя.

## Установка

```bash
pip install -e ".[dev]"
```

## Проверка окружения

```bash
smartrain learn doctor --json
```

Смотрите `device.cuda_available`, `optional_dependencies.onnx.available` и `catalog_problems`. Для практического экспорта ONNX установите дополнительную группу: `pip install -e ".[learn-export]"`.

## Старт

```bash
smartrain learn list
smartrain learn start ml_01_neural_networks
smartrain learn check --device cpu  # покажет вопросы и пример answers.json
smartrain learn check --device cpu --answers answers.json
```

Первые три урока — квизы без Python. Для CLI сохраните ответы в JSON как пары `question_id → option_id`; без `--answers` команда покажет вопросы и пример файла. После основ нейросетей, задач компьютерного зрения и Ultralytics курс переходит к практическим урокам.

Для первого практического цикла откройте интерфейс:

```bash
smartrain learn ui --port 8765
```

В уроке датасета выберите `dataset/data.yaml`, исправьте неверные `path` и `val`, сохраните файл и запустите `fix.py`. Успешный запуск валидирует конфигурацию; затем выполните проверку. Текущая попытка и её результаты остаются в учебном каталоге.

Учебный корень по умолчанию: `./SmarTrain-Learn` (или `SMART_TRAIN_LEARN_ROOT`).

## UI

```bash
smartrain learn ui --port 8765
```

В шапке страницы выберите **Оператор** для изучения рабочего процесса через CLI или **Инженер** для разбора Python и Ultralytics. Открытый урок сохраняется при переключении, а подсказки и прогресс маршрутов независимы. В уроке можно читать общую теорию и маршрутный пример со схемой, даже когда компьютер не подключён к интернету.

На Linux по SSH:

```bash
SMART_TRAIN_LEARN_NO_BROWSER=1 smartrain learn ui --no-browser --port 8765
# с вашей машины: ssh -L 8765:127.0.0.1:8765 user@host
```

## Device

- `SMART_TRAIN_LEARN_DEVICE=cpu` или `0`
- `smartrain learn check --device cpu`

В учебных train-упражнениях используются маленькая модель и короткие бюджеты, чтобы показать ход работы. Эти упражнения проверяют процесс и артефакты, а не пригодность модели для реальной задачи.
