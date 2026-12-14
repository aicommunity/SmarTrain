# Windows-инсталлер SmarTrain

Установщик размещает локальную систему SmarTrain для Windows x64: CLI, рабочее пространство,
Learn в браузере и локальную документацию. Он собирается поверх перенесённой C# WinForms-основы
VirtualComputer; исходный MIT notice находится в корневом `THIRD_PARTY_NOTICES.md`.

## Структура

```text
installer/
  payload.toml       закреплённые версии внешних артефактов и источники
  locks/             lock-файлы CPython 3.13 x64 CPU/CUDA
  build/             сборка wheel, комплекта Full/Lite, документов и Setup.exe
  windows/           Setup, Launcher и общие Windows-компоненты
  tests/             тесты build tooling и Windows-интеграции
  .cache/            локальный кэш загрузок и промежуточные файлы (не коммитить)
  dist/              выпускаемые установщики и части Full-комплекта (не коммитить)
```

Установщик не зависит от пакета VirtualComputer. `launcher.exe` предоставляет команды `console`,
`learn`, `docs`, `doctor` и `uninstall`. Данные пользователя живут отдельно от runtime программы
в `Документы\SmarTrain\Workspace` и `Документы\SmarTrain\Learn` и сохраняются при удалении.

## Сборка

Требуются Windows x64, CPython 3.13 x64, Git, Visual Studio 2022 Build Tools с MSBuild и .NET
Framework 4.7.2 targeting pack. Зависимости и браузерные инструменты для построения PDF ставятся
только на компьютере сборки.

```powershell
python -m pip install -r installer/build/requirements.txt
python installer/build/build.py --dry-run
python installer/build/build.py
```

`--refresh-lock` предназначен только для явного обновления закреплённых зависимостей. Обычная
сборка не меняет lock-файлы. `--skip-fetch` разрешён только при наличии всех проверенных файлов
в кэше. Выпуск не публикуется автоматически.

## Контракт поставки

- `SmarTrainSetup-<version>-x64-full.exe` вместе с внешними частями офлайн устанавливает выбранный
  профиль CPU или CUDA.
- `SmarTrainSetup-<version>-x64-lite.exe` получает только файлы выбранного профиля и переиспользует
  SHA-256-кэш либо комплект Full.
- Каждая внешняя часть Full не превышает 512 МиБ; манифест содержит размеры и SHA-256 частей и
  восстановленных файлов.
- Профили используют только готовые CPython 3.13 x64 wheels и отдельное venv, если выбран существующий
  совместимый Python.
- GPU-проверка выполняется отдельно от Python; NVIDIA CUDA не включает установку драйвера или CUDA Toolkit.
- Изменения runtime готовятся в новой версии, проверяются и только затем становятся активной версией.
- Workspace, модели, Learn, прогресс и результаты не удаляются обновлением или удалением программы.

## Проверки

```powershell
python -m pytest installer/tests -q
python -m pytest tests/test_learn_launcher_ready.py -q
```

После сборки Full/Lite проверьте сборку локальной части для Lite в Windows PowerShell 5.1
(скрипт временно перемещает только выбранные SHA-адресованные файлы installer cache и восстанавливает
исходные байты):

```powershell
powershell.exe -NoProfile -File installer/tests/local_bundle_smoke.ps1 `
  -SetupPath installer/windows/Setup/bin/Release/SmarTrainSetup.exe `
  -FullBundleDirectory installer/dist `
  -ScratchDirectory installer/.cache/validation

powershell.exe -NoProfile -File installer/tests/action_policy_smoke.ps1 `
  -SetupPath installer/windows/Setup/bin/Release/SmarTrainSetup.exe `
  -ScratchDirectory verification-artifacts/windows-installer

$releaseVersion = python installer/build/version.py
$fullSetup = "installer/dist/SmarTrainSetup-$releaseVersion-x64-full.exe"

powershell.exe -NoProfile -File installer/tests/repair_lifecycle_smoke.ps1 `
  -SetupPath $fullSetup `
  -FullBundleDirectory installer/dist `
  -ScratchDirectory S:\ `
  -BasePython "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"

powershell.exe -NoProfile -File installer/tests/full_offline_smoke.ps1 `
  -SetupPath $fullSetup `
  -FullBundleDirectory installer/dist `
  -ScratchDirectory S:\
```

Для `repair_lifecycle_smoke.ps1` используйте короткий ScratchDirectory. Например, на машине сборки
`S:\` может быть временно сопоставлен с `.cache\validation`; длинный путь внутри checkout при
выключенной настройке Windows Long Paths будет отклонён до установки.
`full_offline_smoke.ps1` устанавливает собственный переносимый Python из Full-комплекта, запускает
CLI и Learn, затем проверяет сохранность пользовательских файлов при удалении.

Собранный Setup запускайте через `installer/tests/run_setup_smoke.ps1` с JSON-массивом аргументов.
Для установленного runtime `installer/tests/installed_learn_smoke.py` проверяет строку readiness,
HTTP-страницу Learn и авторизованное завершение сервера.

Полный набор пользовательских проверок Windows/CUDA и ручной визуальный просмотр документации
фиксируются отдельно в `verification-artifacts/windows-installer/`. Непроведённый smoke не отмечается
как успешный.

GitHub Actions workflow `windows-installer` запускает installer unit tests и Learn HTTP smoke на
чистой Windows, собирает C# launcher/Setup и проверяет, что repair без установленной системы
завершается до изменения файлов. `installer/tests/fixtures/ci-payload.json` служит только для
компиляции и этого guardrail-теста; он не является payload для выпуска.

### VC Redistributable в Lite

Lite включает закреплённый `vc_redist.x64.exe` из `payload.toml` внутрь EXE.
Для этого prerequisite сеть и папка Full не нужны; извлечённые байты проверяются
по размеру и SHA-256. Неподходящий одноимённый EXE рядом с установщиком не подменяет
встроенный файл. Python и ML-пакеты по-прежнему получают через проверенный кэш/сеть.

До получения файлов проверяется установленный **x64** VC Runtime в обоих представлениях
реестра. Версия 14.44.35211.0 или новее сохраняется без переустановки и UAC;
при отсутствии/старой версии используется комплектный EXE с обычным запросом UAC.
Установка Visual Studio сама по себе не заменяет проверку версии Runtime.

Диалог источника позволяет выбрать папку либо файл; подробная причина отказа
прокручивается, а выбранный файл всё равно проверяется по закреплённому SHA-256.
Проверка готового Lite без установки или сети:

```powershell
powershell.exe -NoProfile -File installer/tests/vcredist_smoke.ps1 `
  -SetupPath <Lite.exe> -ScratchDirectory verification-artifacts/vcredist-fix
```
