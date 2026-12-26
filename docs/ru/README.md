> English version: [../../README.md](../../README.md)

# Smart Train (`smartrain`)

CLI-набор для подготовки YOLO-датасетов, обучения моделей, исполнения очередей и анализа прогонов.

## Установка на Windows

Для Windows 10 22H2 и Windows 11 x64 доступен однофайловый Lite-установщик в
[последнем выпуске GitHub](https://github.com/aicommunity/SmarTrain/releases/latest). Он включает CLI,
локальный курс Learn и документацию в HTML/PDF. Во время установки нужен интернет: установщик
загружает только выбранный профиль CPU или поддерживаемый NVIDIA CUDA и проверяет каждый файл по SHA-256.
- Можно установить переносимый CPython 3.13 либо создать изолированное окружение с уже установленным CPython 3.13. CUDA требует совместимой видеокарты NVIDIA и драйвера; установщик не ставит видеодрайвер или CUDA Toolkit. На AMD и Intel доступен CPU.
- В меню «Пуск» создаются ярлыки SmarTrain, обучения и документации. Рабочая папка и Learn хранятся в `Документы\SmarTrain` текущего пользователя и сохраняются при обновлении и удалении программы.

В исходном проекте Learn **24 урока**. Потребуются базовые знания Python.
В уроках 1–18 вы напишете функции в семи заданиях и программу обучения, оценки и запуска
детектора на синтетических данных. Уроки 19–21 проходят на 76 фотографиях болтовых
соединений. В уроках 22–24 вы разметите свои снимки, сравните два опыта на валидации
и защитите решение на отдельной контрольной серии. Подойдёт компьютер с CPU.
В установленном выпуске может быть более ранняя программа. Проверьте её командой
`smartrain learn list`.

Если в учебной папке нет профиля, при входе Learn попросит указать имя. С сохранённым профилем курс откроется сразу, в том числе после обновления. Чтобы изменить данные, нажмите на своё имя в верхней панели.

Для экспорта ONNX в установке из PyPI выполните `python -m pip install "smartrain[learn-export]"`. В Lite обе библиотеки уже установлены. Learn работает локально. При обновлении урока анализа с версии 0.0.9 воспользуйтесь кнопкой обновления скрипта с резервной копией. Затем нажмите «Запустить» один раз для подготовки пары. Проверки сравнивают те же запуски.

Для обновления с 0.0.13 посмотрите доступные этапы командой `smartrain learn upgrade st_05_analyze`. Параметр `--apply` создаёт обновлённую попытку. Подробнее в [инструкции первого запуска Learn](learn/first-run.md).

## Установка из PyPI в Linux

Комплектный установщик предназначен только для Windows. В Linux используйте Python-пакет:

```bash
python3 -m pip install smartrain
smartrain --help
smartrain learn ui
```

## Быстрый старт

Требования: Python `3.10+`.

```bash
git clone https://github.com/aicommunity/SmarTrain.git
cd smart-train
pip install -e .
```

Основной сценарий работы — из текущего каталога проекта:

```bash
smartrain deploy
smartrain scan
smartrain merge --dataset ds_a --dataset ds_b --classes "class_a,class_b"
smartrain train --data 2026-01-01_12-00-00-merged -y
```

## Что внутри

- Единая точка входа: `smartrain` (модуль `smartrain.cli`).
- Модель единого рабочего каталога: `raw_data/`, `datasets/`, `runs/`, `analytics/`, `models/`, `inference/`, `tmp/`.
- Поддержка конвейера: `scan -> merge -> train -> analyze`.
- Офлайн-курс Learn: 24 урока, единая программа, теория с иллюстрациями, локальный браузерный редактор и проверки.
- Отдельные инструменты: `queue`, `registry`, `dataset` (`report`, `rename`, `convert`), `model`, `normalize-data-yaml`, `migrate`, `migrate-models`, `clearml-upload`, `plot`, `sahi`, `heatmap`, `orient`, `rotate`, `vis`, `deps`.

## Принцип работы

`smartrain` использует единый корень workspace и строит процесс вокруг файловых контрактов:

- `scan` синхронизирует источники и обновляет каталог датасетов;
- `fusion` формирует итоговый датасет под обучение;
- `train` создаёт run-каталог с метриками и метаданными;
- `analyze` и `registry` работают по артефактам в `runs/`.

## Ключевые команды

| Команда | Назначение |
|---|---|
| `smartrain deploy` | Инициализация структуры workspace |
| `smartrain scan` | Синхронизация источников и обновление каталога датасетов |
| `smartrain merge` | Сборка итогового датасета для обучения |
| `smartrain train` | Обучение/валидация модели YOLO |
| `smartrain inference` | Инференс по папке или сплиту датасета с сохранением JSON-отчёта |
| `smartrain queue` / `smartrain queue-run` | Управление и запуск очереди команд |
| `smartrain analyze` | Сводки, сравнение запусков, PR-кривые, бенчмарк инференса |
| `smartrain registry` | Каталогизация артефактов запусков и промо моделей |

## Документация

Актуальная документация организована по разделам в `docs/`:

- [Навигация по документации](index.md)
- [Старт и базовые сценарии](getting-started/quickstart.md)
- [CLI-руководство](cli/overview.md)
- [Справочник форматов и API](reference/api.md)
- [Архитектура и диаграммы](development/architecture.md)

## Тестирование

```bash
pip install -e ".[dev]"
pytest
```

## Важные детали

- Интерактивный режим включается только если команда запущена вообще без аргументов (нужен TTY).
- Интерактивные команды по датасетам: `fusion`, `augment`, `balance`, `stats`, `roi`, `orient`, `inference`, `prune`, а также `train`.
- Очистка датасетов: `prune` (`prune empty` для пустых пар, `prune dedup` для дублей, `prune classes` для неиспользуемых классов, `prune size` для меток меньше `NxM` с дефолтом `20x20`; по умолчанию этот режим удаляет кадры без оставшейся разметки, для отключения используйте `--no-drop-empty-images`).
- Если аргументы переданы частично и обязательных не хватает, команда выводит понятную ошибку о неполных аргументах и не уходит в prompt-режим.
- В справке команд есть практические блоки `Examples` / `Quick examples` для типовых сценариев.
- Пресеты `smartrain balance`:
  - `--preset weights-safe` для консервативной балансировки
  - `--preset rfs-aggressive` для более агрессивного усиления tail-классов
  - `--preset hybrid-default` как универсальный дефолт
  - `--preset hybrid-aug-tail-budget` для hybrid-aug с ограничением роста, tail-first бюджетом и прореживанием head
- Подвыборки после `balance`: по умолчанию включено `--eval-coverage` (по возможности не оставлять пустыми `val`/`test` и улучшать покрытие классов в eval); отключить — `--no-eval-coverage`. В интерактивном режиме этот пункт задаётся отдельным вопросом.
- Для `hash --validate`: `0` при совпадении, `1` при несовпадении, `2` при ошибке.
- По умолчанию очередь workspace использует `queue.txt` и `tmp/status.txt`.
- Расширения зависимостей:
  - `pip install -e ".[dev]"` для разработки и тестов
  - `pip install -e ".[clearml]"` для ClearML
  - `pip install -e ".[sahi]"` для SAHI
  - базовая установка включает bundled pandoc (`pypandoc-binary`) и fallback `fpdf2`/`odfpy`
  - `smartrain deps install` или `pip install -e ".[export]"` для опционального WeasyPrint PDF-движка
  - проверка: `smartrain deps doctor`

Автодополнение:
  - best-effort автонастройка выполняется при первом запуске `smartrain` после установки;
  - ручной fallback:
    - `smartrain --install-completion`
    - `smartrain --show-completion`

## Частые сценарии

Сканирование с явным списком источников:

```bash
smartrain scan --datasets-list /path/to/workspace/raw_data/datasets_list.txt
```

Проверка хеша датасета:

```bash
smartrain hash --dataset my_dataset
smartrain hash /path/to/dataset --validate a1b2c3d4
```

Запуск очереди без открытия GUI-терминала:

```bash
smartrain queue run --no-gui
```

Быстрый просмотр запусков:

```bash
smartrain analyze scan
smartrain analyze export-table -o runs_summary.csv
```

## Длительные запуски по SSH (tmux)

Для долгого обучения на удаленном сервере используйте `tmux`, чтобы процесс не прерывался при обрыве SSH-соединения.

Установите `tmux` один раз (пример для Ubuntu/Debian):

```bash
sudo apt-get update
sudo apt-get install -y tmux
```

Минимальный сценарий:

```bash
tmux new -s smartrain-train
smartrain train --data my_dataset --model yolo11n.pt --device 0
```

- Отсоединиться от сессии без остановки обучения: `Ctrl+B`, затем `D`
- Подключиться снова после переподключения по SSH: `tmux attach -t smartrain-train`
- Остановить обучение в активной сессии: `Ctrl+C`
- Удалить ненужную сессию: `tmux kill-session -t smartrain-train`

Также можно использовать вспомогательные скрипты из `scripts/`:

```bash
./scripts/tmux_train_start.sh --session smartrain-train -- smartrain train --data my_dataset --model yolo11n.pt --device 0
./scripts/tmux_train_attach.sh --session smartrain-train
./scripts/tmux_train_stop.sh --session smartrain-train
```

Опционально: лог в файл с сохранением live-вывода в консоли:

```bash
./scripts/tmux_train_start.sh --session smartrain-train -- bash -lc 'smartrain train --data my_dataset --model yolo11n.pt --device 0 2>&1 | tee -a runs/train.log'
```

### Операционные рецепты

Проверить активные tmux-сессии:

```bash
tmux ls
```

Проверить, что процесс обучения в сессии еще жив:

```bash
tmux list-panes -t smartrain-train -F '#{pane_current_command} #{pane_pid}'
```

Вернуть live-вывод после переподключения:

```bash
tmux attach -t smartrain-train
```

Если сессия уже attach в другом месте, принудительно переподключиться:

```bash
tmux attach -d -t smartrain-train
```

Корректная остановка и очистка:

```bash
./scripts/tmux_train_stop.sh --session smartrain-train
tmux kill-session -t smartrain-train
```

### FAQ (tmux по SSH)

**Сессия есть, но нового вывода не видно. Что проверить в первую очередь?**
- Переподключиться с принудительным detach: `tmux attach -d -t smartrain-train`
- Проверить текущую команду в pane: `tmux list-panes -t smartrain-train -F '#{pane_current_command} #{pane_pid}'`
- Если запускали обучение с `tee`, посмотреть лог (например, `runs/train.log`).

**SSH оборвался. Обучение остановилось?**
- Обычно нет, если запуск был внутри `tmux`.
- Подключитесь снова и выполните: `tmux ls`, затем `tmux attach -t smartrain-train`.

**Ctrl+C не останавливает запуск из текущей оболочки.**
- Сначала убедитесь, что вы attach к нужной `tmux`-сессии/окну.
- Либо отправьте прерывание явно: `./scripts/tmux_train_stop.sh --session smartrain-train`.

**Как быстро найти логи последнего запуска?**
- Пример:
  - `ls -lt runs | head`
  - `tail -n 200 runs/train.log` (если использовали `tee -a runs/train.log`)

**Как почистить старые tmux-сессии?**
- Список сессий: `tmux ls`
- Удалить одну: `tmux kill-session -t <session>`
- Удалить все сессии tmux-сервера (осторожно): `tmux kill-server`

## Как работать в Learn

Теорию можно открывать в любом порядке. Для зачёта каждого из четырёх вводных уроков
нужно ответить верно на все шесть вопросов. Если вы ошиблись, прочитайте подсказку,
исправьте нужный ответ и проверьте ещё раз. Остальные ответы сохранятся. В практических
уроках самопроверка показывает счёт и не влияет на освоение. Кнопка «Показать разбор»
объясняет выбранную ошибку после самопроверки.

Во вкладке «Файлы» можно найти результат по части пути, посмотреть текст, изображение,
таблицу или сведения о модели. Клавиша Escape закрывает окно просмотра. Кнопка «Показать
в Проводнике» выделяет файл в сохранённой копии. Вкладка «Метрики» предназначена для
сравнения числовых результатов.

В разделе «Место на диске и очистка» выберите ненужные копии результатов, проверьте список и подтвердите удаление. Исходники и достижения сохранятся.


Работайте в одной учебной папке и сохраняйте активные попытки. В уроке 21 нужны
веса из урока 20, в уроках 23 и 24 — набор и выбор из предыдущих занятий.
Завершение прежней программы из 18 уроков учитывается отдельно от прохождения
всех 24. См. [карту курса](learn/curriculum.md) и [инструкцию по разметке](learn/annotation.md).
