# Матрица совместимости Learn

| Дата | Host | OS | Device | Результат |
|------|------|----|--------|-----------|
| 2026-12-08 | local | Windows 10 | CPU (torch 2.8.0+cpu) | После переработки курса и интерфейса: `tests/test_learn_*.py` + `test_cli_subprocess.py` + `installer/tests/test_build_scripts.py` (без `learn_slow`): 273 passed, 1 skipped (отключённый ранее тест CLI); расширенный browser smoke: 1 passed; каталог: 18 уроков, пороги качества включены, `validate_catalog_integrity()` без замечаний |
| 2026-12-08 | local | Windows 10 | CPU (torch 2.8.0+cpu) | `pytest -m learn`: 47 passed; browser smoke: 1 passed; CPU-матрица: 14/14 практических уроков и 27/27 проверок; установленный wheel загружает 17 уроков и 33 проверки |
| 2026-12-08 | local WSL | Ubuntu 24.04 | CPU | Workspace smoke: оба этапа вводного квиза, смена маршрута и чтение/сохранение файла прошли; pytest/torch отсутствуют, TCP loopback недоступен |
| 2026-12-07 | local | Windows 10 | GPU | SKIPPED_NO_CUDA (CPU-only torch build) |
| 2026-12-07 | user@10.245.1.12 | Ubuntu 22.04 Linux | CPU | предыдущий smoke до текущих изменений: doctor ok; pytest learn 14 passed; ult_01/st_01 check ok; UI → 200 |
| 2026-12-07 | user@10.245.1.12 | Ubuntu 22.04 Linux | GPU 0 (torch 2.14.1+cu130) | предыдущий smoke до текущих изменений: ult_02_train check ok (`best.pt`) |

Полный Linux smoke именно этой версии не завершён: SSH сообщил `Network is unreachable` при синхронизации. Предыдущий Linux прогон не подтверждает текущий рефакторинг.

CPU-проверка экспорта ONNX использовала `onnx 1.21.0` из отдельного verification-пути. В глобальном Windows-окружении ONNX не установлен; для урока экспорта пользователь устанавливает необязательную группу `learn-export`.

Артефакты:

- `verification-artifacts/learn-smoke-local/`
- `verification-artifacts/learn-smoke-linux/`
