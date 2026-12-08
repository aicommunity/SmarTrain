# Эталонный checkpoint курса

`checkpoint/smartrain-learn-reference.pt` — демонстрационный checkpoint, дообученный из закреплённой Ultralytics `yolo11n.pt` версии `ultralytics-assets-v8.3.0`.

Модель обучалась на синтетическом наборе касок и жилетов: генератор версии 2, seed `20261209`, 240 изображений train, 12 val и 12 независимых test, вход 128 px, 50 эпох. Среда и точные параметры записаны в `reference-manifest.json`; ход обучения — в `training.log` и `training/reference/results.csv`. Манифест набора содержит хеши всех изображений и меток.

Независимая оценка на test: mAP50 `0.995`; AP50 `helmet` `0.995`, `vest` `0.995`. Это подтверждает воспроизводимость учебного примера на этом синтетическом наборе, но не предсказывает качество на реальных камерах.

Примеры предсказаний лежат в `examples/`. Полный отчёт — `test-report.json`. Исходный checkpoint и эта модель подпадают под лицензию Ultralytics AGPL-3.0; текст включён в `notices/AGPL-3.0-Ultralytics.txt`. См. также корневой `THIRD_PARTY_NOTICES.md`.
