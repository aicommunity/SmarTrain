> Russian version: [../ru/learn/first-run.md](../ru/learn/first-run.md)

# SmarTrain Learn — first run

```bash
pip install -e ".[dev]"
smartrain learn doctor --json
smartrain learn start ml_01_neural_networks
# save quiz answers in answers.json as question_id: option_id
smartrain learn check --device cpu  # prints questions and an answers.json example
smartrain learn check --device cpu --answers answers.json
smartrain learn ui --port 8765
```

The first three lessons are quizzes and require no Python. Without `--answers`, the CLI prints the questions and an example JSON shape. The course then moves through the Ultralytics dataset, training, validation, prediction, and export lessons.

`doctor` reports CUDA availability and optional dependencies. Install the `learn-export` extra before the export lesson if `optional_dependencies.onnx.available` is false: `pip install -e ".[learn-export]"`.

For a first practical cycle, open the UI, select `dataset/data.yaml` in `ult_01_dataset`, fix its `path` and `val` entries, save, and run the `fix.py` validator. Then check the exercise. Attempts and their results are kept in the learning workspace.
