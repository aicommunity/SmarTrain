# SmarTrain Learn — first run

[Русская инструкция](../ru/learn/first-run.md)

## Choose an installation

The Windows Lite installer includes Python and a local Learn shortcut on the Start menu.
Use `smartrain learn list` to check your edition. This source tree contains 24 lessons.
Earlier releases may contain 18. To work from this checkout, use an isolated Python
environment and run the following from the repository root.

```bash
python -m pip install -e ".[learn-export]"
smartrain learn list
smartrain learn doctor --json
```

Check `catalog_problems`, `paths`, `device.cuda_available` and the `onnx` and
`onnxruntime` entries in `optional_dependencies`. The course can run on CPU.
The export lesson needs both ONNX packages. The first four quizzes require no
programming. Later exercises assume basic Python functions, loops and dictionaries.

The short synthetic CPU exercises use the bundled `learn.pt`. For the YOLO demo,
the extended experiment, CUDA and training on real photos (including CPU lessons
20 and 23), prepare the pinned `yolo11n.pt` while online if it is missing.
Windows installations may already include it.

```bash
smartrain learn doctor --prefetch
smartrain learn ui --port 8765
```

Keep the same Learn folder for every command. With a pip install the default is
`./SmarTrain-Learn`. To change it, set `SMART_TRAIN_LEARN_ROOT` or pass `--root`.
The Windows shortcut uses the current user's `Documents\SmarTrain\Learn` folder.
Each learner needs a separate folder. Changing the profile name keeps the same
work. Resetting progress keeps the profile, projects, results and weights.

### Returning to an existing course

Stop Learn and back up the entire workspace, including `.smartrain-learn`, before
upgrading. A previous 18-lesson completion has a separate record. With complete
0.0.14 evidence, recheck the dataset exercise in lesson 5 and the synthetic project
report in lesson 18, then complete lessons 19–24. Missing or changed evidence may
require additional checks. For 0.0.13, preview credit for each eligible coding
exercise with a command such as `smartrain learn upgrade st_05_analyze`. Use
`--apply` to create the updated attempt. See the [upgrade notes](../ru/learn/compatibility.md).

## Start with a quiz and a dataset

The local UI asks for a name if there is no profile. Choose a lesson, open
**Практика** (Practice) and answer all six questions. All six must be correct;
each failed answer links directly to its question. Optional self-checks in
practical lessons show the latest theory score separately from practical mastery
and explain mistakes on request without affecting credit. In lessons 5–17, click
any credited stage on **Практика** to review it or practice in an isolated replay
copy (from the starter or from your accepted solution) without altering main
credit. Replay copies, unused experiment weights, and old result copies can be
reviewed and removed in **Место на диске и очистка** (Disk space and cleanup).
For the CLI workflow, stop the UI or use a separate session in the same folder.

```bash
smartrain learn start ml_01_neural_networks
smartrain learn check --device cpu
# Save question_id to option_id mappings in answers.json using the printed example.
smartrain learn check --device cpu --answers answers.json
```

The editor keeps a recovery draft separate from the file in the attempt.
Press Ctrl+S to write the actual file before switching to CLI or an external editor.
If the file changed on disk, keep the disk copy or save the draft in a new attempt.
Choosing the disk copy discards the draft. Copy any text you still need first.

In `ult_01_dataset`, correct `path` and `val` in `dataset/data.yaml`. Save, run
`fix.py`, then check the exercise. In the next task, convert the pixel box for the
missing vest to a YOLO row and append it to `dataset/test/labels/test_8.txt`.
In lesson 18 you write a training and analysis script for the synthetic dataset.

## Move to real photographs

Open **Практика** and use **Запустить** (Run) to produce `report.json`. Inspect
the tables and photos. Enter your own answers in `answer.json` and use
**Проверить задание** (Check) to earn credit. This file differs from the quiz
answers file. For example, the CLI sequence for lesson 19 is

```bash
smartrain learn start real_01_audit
# In the printed project folder, correct the TXT labels and task.json. Save them.
smartrain learn run real_01_audit --device cpu
# Review report.json and fill in answer.json.
smartrain learn check --device cpu
```

- **19–21.** The course includes 76 NPU-BOLT photographs from eight shooting
  days (48 train, 12 val, 16 test). Open `annotate.html` in the attempt folder
  directly in your browser. Select `samples/missing.jpg`, enter the zero-based
  class number and click opposite corners of the visible object. Copy the YOLO
  rows into the matching TXT or download and replace it. Keep an empty TXT for
  an empty photo. Keep each day in one split. Lesson 20 trains a detector using
  the clean packaged labels. Lesson 21 requires the credited attempt from 20.
  Compare two confidence thresholds on val, then commit your choice before test.
- **22.** Photograph your own objects in separate sessions. In `task.json`
  state the intended use, class order, decision rule and costs of each error.
  Put JPEG or PNG files in `source/train/images` and matching YOLO text files
  in `source/train/labels`. Repeat for `val` and `test`. Use pairs such as
  `shift1__001.jpg` and `shift1__001.txt`. Keep a session in one split and
  cover every class in train and val. Inspect similar pairs in `passport.json`.
- **23–24.** Use the accepted dataset. Run A with the original blank `trial.json`,
  then record the hypothesis and change one of `conf`, `imgsz` or `epochs`.
  Compare B minus A on val. A threshold change reuses weights. Choose on val and
  pass lesson 23. Put a fresh, unlabelled photo outside the dataset in `new/` of
  lesson 24. Use `control` for the separate labelled test and `new` only to
  inspect predictions. A new decision after seeing test needs a fresh test series.
  Write your interpretation, check the facts, then use `review.md` for self-review.
  A successful check saves `defense.json`.

Keep the credited attempts active in the same workspace. After changing inputs
repeat the dependent runs and checks. The grader verifies files and calculations.
You assess the independence of your photos and the reasoning behind your decision.
The [course map](../ru/learn/curriculum.md), [annotation instructions](../ru/learn/annotation.md)
and [CPU pilot measurements](../ru/learn/real-pilot.md) are in Russian.
