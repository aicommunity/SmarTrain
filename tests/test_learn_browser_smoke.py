from __future__ import annotations

import json
import re
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.job_metrics import collect_metric_summaries, compare_metric_summaries
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn_ui


def lesson_ready(page, timeout: int = 30000) -> None:
    """Wait for the page's own readiness signal: lesson actions stay disabled until it is false (E11)."""
    from playwright.sync_api import expect

    expect(page.locator("#lesson")).to_have_attribute("aria-busy", "false", timeout=timeout)


def test_browser_quiz_dataset_run_check_hints_and_conflict(tmp_path) -> None:
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    PlaywrightError = playwright_api.Error
    expect = playwright_api.expect
    sync_playwright = playwright_api.sync_playwright
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.save_learner_profile({"name": "Ученик"})
    service = LearningService(workspace)
    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors: list[str] = []
    try:
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                pytest.skip(f"Playwright browser is not installed: {exc}")
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(10000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"http://127.0.0.1:{server.server_address[1]}/", wait_until="networkidle")

            # A fresh learner sees the course overview first; starting opens the first unit by URL.
            expect(page.locator("#welcome")).to_be_visible()
            expect(page.locator("#welcome-blocks .welcome-block")).to_have_count(5)
            expect(page.locator("#lesson")).to_be_hidden()
            page.locator("#btn-welcome-start").click()
            expect(page.locator("#welcome")).to_be_hidden()
            expect(page.locator("#unit-title")).to_have_text("Как нейросеть видит изображение")
            assert page.url.endswith("#/unit/ml_01_neural_networks")
            expect(page.locator('[data-id="ml_01_neural_networks"]')).to_have_class(re.compile("recommended"))

            page.locator('[data-id="ml_01_neural_networks"]').click()
            lesson_ready(page)
            expect(page.locator("#quiz fieldset.quiz-question")).to_have_count(6)
            expect(page.locator("#quiz .quiz-stimulus-table")).to_have_count(3)
            assert page.locator("#quiz .quiz-stimulus img").evaluate_all(
                "images => images.every(image => image.complete && image.naturalWidth > 0)"
            )
            expect(page.locator("#markdown h2", has_text="Изображение — это таблица чисел")).to_have_count(1)
            expect(page.locator("#lesson-toc")).to_contain_text("Как свёртка находит край")
            expect(page.locator("#markdown aside.callout").first).to_be_visible()
            expect(page.locator("#markdown table").first).to_be_visible()
            expect(page.locator("#markdown details.more")).to_have_count(1)
            expect(page.locator("#markdown .term").first).to_be_visible()
            expect(page.locator("#unit-meta")).to_have_text("Основы · ≈ 25 мин.")
            expect(page.locator('[data-id="ml_01_neural_networks"] .meta')).not_to_contain_text("ml_01")
            expect(page.locator("#next-unit")).to_be_hidden()
            page.locator("#part-practice").click()
            expect(page.locator(".quiz-progress")).to_contain_text("Все 6 вопросов")
            page.locator('input[name="tensor_batch"][value="a"]').check()
            page.locator("#btn-check-quiz").click()
            expect(page.locator("#quiz .quiz-outcome.incomplete")).to_contain_text("Осталось ответить на 5")
            expect(page.locator("#quiz fieldset.is-missing")).to_have_count(5)
            page.locator('input[name="normalization"][value="a"]').check()
            page.locator('input[name="conv_edge"][value="a"]').check()
            page.locator('input[name="small_detail"][value="a"]').check()
            page.locator('input[name="inference"][value="a"]').check()
            page.locator('input[name="confidence"][value="b"]').check()
            page.locator("#btn-check-quiz").click()
            expect(page.locator("#job-state")).to_contain_text("Проверка пройдена", timeout=10000)
            expect(page.locator("#phase-badge")).to_have_text("Навык подтверждён", timeout=10000)
            expect(page.locator("#quiz .quiz-outcome")).to_contain_text("6 из 6 верно", timeout=10000)
            expect(page.locator("#quiz .quiz-feedback.correct")).to_have_count(6)
            expect(page.locator("#next-unit")).to_contain_text("Следующий урок: Как нейросеть обучается")
            expect(page.locator("#result-output")).to_be_hidden()
            expect(page.locator("#stdin-form")).to_be_hidden()
            assert not page.locator(".track-picker").count()
            assert page.locator('input[name="track"]').count() == 0
            page.set_viewport_size({"width": 390, "height": 844})
            expect(page.locator("#quiz .quiz-stimulus-table-wrap").first).to_be_visible()
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
            page.set_viewport_size({"width": 1440, "height": 1000})

            page.locator('[data-id="ult_01_dataset"]').click()
            lesson_ready(page)
            page.locator("#part-practice").click()
            expect(page.locator("#workbench")).to_be_visible()
            expect(page.locator("#file-select")).to_have_value("dataset/data.yaml")
            source = page.locator("#editor").input_value()
            corrected = source.replace("REPLACE_ME", ".").replace("broken/images", "val/images")
            page.locator("#editor").fill(corrected)
            with page.expect_response(lambda response: response.url.endswith("/api/jobs") and response.request.method == "POST") as run_response:
                page.locator("#btn-run").click()
            assert run_response.value.status == 202, run_response.value.text()
            expect(page.locator("#log")).to_contain_text("DATASET_OK", timeout=10000)
            expect(page.locator("#log-summary")).to_contain_text("DATASET_OK")
            expect(page.locator("#run-preview")).to_contain_text("python fix.py")
            expect(page.locator("#assignment li").first).to_be_visible()
            page.locator("#btn-check").click()
            expect(page.locator("#job-state")).to_contain_text("Проверка пройдена", timeout=10000)
            expect(page.locator("#phase-badge")).to_have_text("Новый вариант", timeout=10000)
            page.locator('[data-result-tab="files"]').click()
            expect(page.locator("#file-list")).to_contain_text("dataset/data.yaml", timeout=10000)
            page.locator("#file-tools input").fill("dataset/train/images")
            page.locator("#file-list button").first.click()
            expect(page.locator("#artifact-content img")).to_be_visible(timeout=10000)
            page.keyboard.press("Escape")
            expect(page.locator("#tab-files")).to_have_attribute("aria-selected", "true")

            # Result tabs follow the tablist pattern: arrows move selection and focus.
            page.locator("#tab-images").focus()
            page.keyboard.press("ArrowRight")
            expect(page.locator("#tab-metrics")).to_have_attribute("aria-selected", "true")
            expect(page.locator("#result-metrics")).to_be_visible()
            page.keyboard.press("Home")
            expect(page.locator("#tab-output")).to_have_attribute("aria-selected", "true")

            # Transfer selects its label file; choose YAML explicitly for this diagnostic.
            page.locator("#file-select").select_option("dataset/data.yaml")
            expect(page.locator("#editor")).to_have_value(re.compile("val: val/images"))
            # A broken YAML file gets a plain-language diagnosis above the raw log.
            good_yaml = page.locator("#editor").input_value()
            page.locator("#editor").fill(good_yaml.replace("val: val/images", "val: : [broken"))
            page.locator("#btn-run").click()
            expect(page.locator("#job-diagnosis")).to_contain_text("YAML", timeout=10000)
            page.locator("#editor").fill(good_yaml)
            page.locator("#btn-save").click()
            expect(page.locator("#save-state")).to_have_text("Сохранено")

            page.locator('[data-id="ml_01_neural_networks"]').click()
            lesson_ready(page)
            page.locator("#part-practice").click()
            page.locator("#hints-card summary").click()
            page.locator("#btn-hint").click()
            expect(page.locator("#hint-count")).to_have_text("1 / 3")
            page.reload(wait_until="networkidle")
            page.locator('[data-id="ml_01_neural_networks"]').click()
            lesson_ready(page)
            page.locator("#hints-card summary").click()
            expect(page.locator("#hint-count")).to_have_text("1 / 3")
            assert page.url.endswith("#/unit/ml_01_neural_networks")
            page.locator('[data-id="ml_02_vision_tasks"]').click()
            lesson_ready(page)
            expect(page.locator("#unit-title")).to_have_text("Три задачи компьютерного зрения")
            page.go_back()
            lesson_ready(page)
            expect(page.locator("#unit-title")).to_have_text("Как нейросеть видит изображение")

            page.locator('[data-id="ult_01_dataset"]').click()
            lesson_ready(page)
            page.locator("#part-practice").click()
            expect(page.locator("#workbench")).to_be_visible(timeout=10000)
            page.locator("#file-select").select_option("dataset/data.yaml")
            expect(page.locator("#editor")).to_have_value(re.compile("val: val/images"))
            page.locator("#editor").fill(page.locator("#editor").input_value() + "\n# browser draft")
            expect(page.locator("#save-state")).to_have_text("Есть изменения")
            disk_path = workspace.project_dir("ult_01_dataset", "operator") / "dataset" / "data.yaml"
            disk_path.write_text(disk_path.read_text(encoding="utf-8") + "# external edit\n", encoding="utf-8")
            with page.expect_response("**/api/code/save") as save_response:
                page.locator("#btn-save").click()
            assert save_response.value.status == 409, save_response.value.text()
            expect(page.locator("#conflict-panel")).to_be_visible()
            with page.expect_response("**/api/new-attempt") as branch_response:
                page.locator("#btn-branch-draft").click()
            assert branch_response.value.status == 200, branch_response.value.text()
            lesson_ready(page)
            expect(page.locator("#editor")).to_have_value(re.compile("browser draft"))
            expect(page.locator("#feedback")).to_contain_text("Черновик сохранён", timeout=10000)
            page.locator("#editor").focus()
            page.keyboard.press("Control+End")
            page.keyboard.press("Tab")
            expect(page.locator("#editor")).to_have_value(re.compile(r"    $"))
            page.keyboard.press("Control+s")
            expect(page.locator("#save-state")).to_have_text("Сохранено")

            for width in (390, 960, 1440):
                page.set_viewport_size({"width": width, "height": 900})
                page.wait_for_timeout(100)
                document_width = page.locator("html").evaluate("element => element.scrollWidth")
                assert document_width <= width + 1
            assert not errors, "browser errors: " + "; ".join(errors)
            artifact_dir = Path(__file__).resolve().parents[1] / "verification-artifacts" / "learn-browser-smoke"
            artifact_dir.mkdir(parents=True, exist_ok=True)
            screenshot_path = artifact_dir / "learner-workbench.png"
            page.screenshot(path=str(screenshot_path), full_page=True)
            (artifact_dir / "summary.json").write_text(json.dumps({
                "status": "passed",
                "scenarios": ["welcome", "unit url and history", "quiz", "dataset edit/run/check", "log summary",
                              "result tablist keys", "yaml diagnosis", "hints reload", "save conflict branch",
                              "keyboard", "responsive widths"],
                "viewport_widths": [390, 960, 1440],
                "page_errors": errors,
                "screenshot": screenshot_path.name,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


def test_browser_yolo_info_demo_shows_report_without_changing_lesson_progress(tmp_path, monkeypatch) -> None:
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    PlaywrightError = playwright_api.Error
    expect = playwright_api.expect
    sync_playwright = playwright_api.sync_playwright
    workspace = LearningWorkspace(tmp_path / "learn")
    before = workspace.status()
    workspace.save_learner_profile({"name": "Ученик"})
    service = LearningService(workspace)
    monkeypatch.setattr(workspace, "available_demos", lambda _unit: [{
        "id": "yolo_info", "title": "Посмотреть сведения о готовой модели", "ready": True,
        "model": "yolo11n.pt", "message": "Закреплённая модель готова к локальной демонстрации.",
    }])
    from smartrain.services.learn.demo_worker import RESULT_MARKER

    report = {
        "schema_version": 1, "demo_id": "yolo_info", "model": "yolo11n.pt", "task": "detect",
        "class_count": 80, "names": {str(index): f"class_{index}" for index in range(80)},
        "class_names_sample": ["person", "bicycle", "car"], "helmet_in_classes": False,
        "source_checkpoint": "yolo11n.pt", "layers": 23, "parameters": 2_624_000,
        "source": {"version": "ultralytics-assets-v8.3.0", "license": "AGPL-3.0"},
    }
    service.run_session.start_argv = lambda *_args, **_kwargs: None
    service.run_session.status = lambda: {
        "running": False, "outcome": "success", "exit_code": 0,
        "log": RESULT_MARKER + json.dumps(report), "log_truncated": False,
    }
    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors: list[str] = []
    try:
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                pytest.skip(f"Playwright browser is not installed: {exc}")
            page = browser.new_page(viewport={"width": 1200, "height": 900})
            page.set_default_timeout(10000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"http://127.0.0.1:{server.server_address[1]}/", wait_until="networkidle")
            page.locator("#btn-welcome-start").click()
            page.locator('[data-id="yolo_01_overview"]').click()
            lesson_ready(page)
            page.locator("#part-practice").click()
            expect(page.locator('[data-demo-action="yolo_info"]')).to_be_enabled()
            phase_before = page.locator("#phase-badge").inner_text()
            page.locator('[data-demo-action="yolo_info"]').click()
            expect(page.locator("#job-state")).to_contain_text("Демонстрация завершена", timeout=10000)
            expect(page.locator("#job-summary")).to_contain_text("Сведения о модели сохранены.")
            expect(page.locator("#job-diagnosis")).to_contain_text("Классов")
            expect(page.locator("#job-diagnosis")).to_contain_text("80")
            expect(page.locator("#phase-badge")).to_have_text(phase_before)
            expect(page.locator("#file-list")).to_contain_text("demo_report.json")
            assert workspace.status()["completed"] == before["completed"]
            assert not errors, errors
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_browser_can_view_and_activate_registered_attempts(tmp_path) -> None:
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    PlaywrightError = playwright_api.Error
    expect = playwright_api.expect
    sync_playwright = playwright_api.sync_playwright
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.save_learner_profile({"name": "Ученик"})
    service = LearningService(workspace)
    original_path = workspace.create_project("st_02_scan", "operator")
    original_attempt = workspace.load_progress()["active_attempts"]["operator:st_02_scan"]

    # Persist a completed result exactly as the job manager does so the browser
    # must restore it from the server-side job history.
    job_id = "browser-history-attempt-test"
    result_path = workspace.state_dir / "results" / job_id / "project"
    result_path.mkdir(parents=True)
    (result_path / "summary.txt").write_text("Исторический журнал проверки попытки.\n", encoding="utf-8")
    unit = workspace.get_unit("st_02_scan")
    service.jobs._jobs[job_id] = {
        "job_id": job_id, "kind": "run", "unit_id": "st_02_scan", "track": "operator",
        "attempt_id": original_attempt, "phase": "practice", "project_path": str(original_path),
        "input_fingerprint": workspace._source_fingerprint(original_path, unit),
        "command": ["python", "setup_and_scan.py"], "device": "cpu", "task_id": None,
        "state": "passed", "created_at": 10.0, "started_at": 10.0, "finished_at": 11.0,
        "exit_code": 0, "log": "HISTORICAL RUN OUTPUT", "log_truncated": False,
        "detail": "Запуск завершён, код 0", "result": {"exit_code": 0, "outcome": "success",
                                                        "result_path": str(result_path)},
    }
    service.jobs._write(service.jobs._jobs[job_id])
    workspace.new_attempt("st_02_scan", "operator")
    active_attempt = workspace.load_progress()["active_attempts"]["operator:st_02_scan"]
    assert active_attempt != original_attempt

    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors: list[str] = []
    try:
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                pytest.skip(f"Playwright browser is not installed: {exc}")
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(10000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("dialog", lambda dialog: dialog.accept())
            page.goto(f"http://127.0.0.1:{server.server_address[1]}/#/unit/st_02_scan", wait_until="networkidle")
            expect(page.locator("#unit-title")).to_be_visible()
            page.locator("#part-practice").click()
            page.locator("#more-actions summary").click()
            expect(page.locator(".attempt-entry")).to_have_count(2)

            first = page.locator(".attempt-entry").filter(has_text="1.")
            first.get_by_role("button", name="Посмотреть результат").click()
            expect(page.locator("#job-display-context")).to_contain_text("Индексация датасетов: scan")
            expect(page.locator("#job-display-context")).to_contain_text("попытка 1")
            expect(page.locator("#job-technical")).not_to_have_attribute("open", "")
            page.locator("#job-technical summary").click()
            expect(page.locator("#job-context")).to_contain_text(job_id)
            expect(page.locator("#log")).to_contain_text("HISTORICAL RUN OUTPUT")
            assert workspace.load_progress()["active_attempts"]["operator:st_02_scan"] == active_attempt

            first.get_by_role("button", name="Сделать текущей").click()
            expect(page.locator("#feedback")).to_contain_text(original_attempt)
            assert workspace.load_progress()["active_attempts"]["operator:st_02_scan"] == original_attempt
            assert page.locator("#project-path").get_attribute("data-full") == str(original_path)
            expect(page.locator(".attempt-entry.current")).to_have_count(1)
            assert not errors, "browser errors: " + "; ".join(errors)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


def test_browser_renders_persisted_server_metric_comparison(tmp_path) -> None:
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    PlaywrightError = playwright_api.Error
    expect = playwright_api.expect
    sync_playwright = playwright_api.sync_playwright
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.save_learner_profile({"name": "Ученик"})
    service = LearningService(workspace)
    project = workspace.create_project("ult_02_train", "operator")
    attempt_id = workspace.load_progress()["active_attempts"]["operator:ult_02_train"]
    old_result = workspace.state_dir / "results" / "old-metric-job" / "project"
    new_result = workspace.state_dir / "results" / "new-metric-job" / "project"
    csv_relative = Path("runs/detect/learn_train/results.csv")
    csv_texts = [
        "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,0.2,0.3,0.4,0.2\n",
        "epoch,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
        "1,0.4,0.5,0.6,0.4\n",
    ]
    for result, text in zip((old_result, new_result), csv_texts, strict=True):
        run = result / csv_relative.parent
        run.mkdir(parents=True)
        (run / "results.csv").write_text(text, encoding="utf-8")
        (run / "args.yaml").write_text("imgsz: 64\nepochs: 1\n", encoding="utf-8")
    common = {"kind": "run", "unit_id": "ult_02_train", "track": "operator",
              "attempt_id": attempt_id, "phase": "practice", "project_path": str(project),
              "data_fingerprint": "fixture-data", "unit_version": workspace.get_unit("ult_02_train")["version"],
              "command": ["python", "train.py"], "device": "cpu", "state": "passed", "exit_code": 0,
              "log": "TRAIN_OK", "log_truncated": False, "detail": "done"}
    old = {**common, "job_id": "old-metric-job", "created_at": 10.0,
           "result": {"exit_code": 0, "result_path": str(old_result)}}
    old["metric_summaries"] = collect_metric_summaries(old_result, workspace.state_dir / "results")
    current = {**common, "job_id": "new-metric-job", "created_at": 20.0,
               "result": {"exit_code": 0, "result_path": str(new_result)}}
    current["metric_summaries"] = collect_metric_summaries(new_result, workspace.state_dir / "results")
    current["metrics_comparison"] = compare_metric_summaries(current, [old, current])
    service.jobs._jobs[old["job_id"]] = old
    service.jobs._write(old)
    service.jobs._jobs[current["job_id"]] = current
    service.jobs._write(current)

    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                pytest.skip(f"Playwright browser is not installed: {exc}")
            page = browser.new_page()
            page.set_default_timeout(10000)
            page.goto(f"http://127.0.0.1:{server.server_address[1]}/#/unit/ult_02_train", wait_until="networkidle")
            page.locator("#part-practice").click()
            page.locator("#tab-metrics").click()
            expect(page.locator("#metric-summary")).to_contain_text("imgsz=64")
            expect(page.locator("#metric-summary")).to_contain_text("+0.200 к прошлому сопоставимому запуску")
            expect(page.locator("#metric-summary")).to_contain_text("val · results.csv:last")
            keys = page.evaluate("Object.keys(localStorage)")
            assert not any(key.startswith("smartrain-learn-metrics:") for key in keys)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()


def test_browser_can_explicitly_compare_metrics_across_attempts(tmp_path) -> None:
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    PlaywrightError = playwright_api.Error
    expect = playwright_api.expect
    sync_playwright = playwright_api.sync_playwright
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.save_learner_profile({"name": "Ученик"})
    service = LearningService(workspace)
    first_project = workspace.create_project("ult_02_train", "operator")
    first_attempt = workspace.load_progress()["active_attempts"]["operator:ult_02_train"]
    second_attempt = workspace.new_attempt("ult_02_train", "operator")["attempt_id"]
    second_project = workspace.project_dir("ult_02_train", "operator")
    unit = workspace.get_unit("ult_02_train")
    for project in (first_project, second_project):
        image = project / "dataset" / "train" / "images" / "frame.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(b"same declared dataset input")
    fingerprint = workspace._data_fingerprint(first_project, unit)
    result_paths = [
        workspace.state_dir / "results" / "browser-cross-attempt-old" / "project",
        workspace.state_dir / "results" / "browser-cross-attempt-current" / "project",
    ]
    values = (0.4, 0.6)
    jobs = []
    for index, (attempt_id, project, result_path, value) in enumerate(
        zip((first_attempt, second_attempt), (first_project, second_project), result_paths, values, strict=True),
        start=1,
    ):
        run = result_path / "runs" / "detect" / "learn_train"
        run.mkdir(parents=True)
        (run / "results.csv").write_text(
            "epoch,metrics/mAP50(B)\n1," + str(value) + "\n", encoding="utf-8",
        )
        (run / "args.yaml").write_text("imgsz: 64\nepochs: 1\n", encoding="utf-8")
        job_id = f"browser-cross-attempt-{index}"
        job = {
            "job_id": job_id, "kind": "run", "unit_id": "ult_02_train", "track": "operator",
            "attempt_id": attempt_id, "phase": "practice", "project_path": str(project),
            "input_fingerprint": fingerprint, "data_fingerprint": fingerprint,
            "unit_version": unit["version"], "command": ["python", "train.py"], "device": "cpu",
            "state": "passed", "created_at": float(index * 10), "started_at": float(index * 10),
            "finished_at": float(index * 10 + 1), "exit_code": 0, "log": "TRAIN_OK",
            "log_truncated": False, "detail": "done",
            "result": {"exit_code": 0, "outcome": "success", "result_path": str(result_path)},
        }
        job["metric_summaries"] = collect_metric_summaries(result_path, workspace.state_dir / "results")
        service.jobs._jobs[job_id] = job
        service.jobs._write(job)
        jobs.append(job)

    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    errors: list[str] = []
    try:
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                pytest.skip(f"Playwright browser is not installed: {exc}")
            page = browser.new_page()
            page.set_default_timeout(10000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(f"http://127.0.0.1:{server.server_address[1]}/#/unit/ult_02_train", wait_until="networkidle")
            page.locator("#part-practice").click()
            page.locator("#tab-metrics").click()
            comparison = page.locator(".cross-attempt-comparison")
            expect(comparison).to_be_visible()
            button = comparison.get_by_role("button", name="Сравнить результаты")
            expect(button).to_be_disabled()
            select = comparison.get_by_label("Выберите результат другой попытки")
            expect(select.locator("option")).to_have_count(2)
            expect(select).to_contain_text("Попытка 1")
            select.select_option(jobs[0]["job_id"])
            expect(button).to_be_enabled()
            button.click()
            output = comparison.locator(".cross-attempt-output")
            expect(output).to_contain_text("совпадают")
            expect(output).to_contain_text("mAP50")
            expect(output).to_contain_text("+0.200")
            assert not errors, "browser errors: " + "; ".join(errors)
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_browser_late_code_response_cannot_replace_the_selected_lesson(tmp_path) -> None:
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    PlaywrightError = playwright_api.Error
    expect = playwright_api.expect
    sync_playwright = playwright_api.sync_playwright
    workspace = LearningWorkspace(tmp_path / "learn")
    workspace.save_learner_profile({"name": "Ученик"})
    service = LearningService(workspace)
    delayed_code = threading.Event()
    release_code = threading.Event()
    base_handler = service.handler()

    class DelayedHandler(base_handler):
        def do_GET(self) -> None:
            if self.path.startswith("/api/code?") and "id=ult_01_dataset" in self.path:
                delayed_code.set()
                release_code.wait(timeout=3)
            super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), DelayedHandler)
    server.expected_host = "127.0.0.1"
    server.origin = "http://127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                pytest.skip(f"Playwright browser is not installed: {exc}")
            page = browser.new_page(viewport={"width": 1200, "height": 900})
            page.set_default_timeout(10000)

            page.goto(f"http://127.0.0.1:{server.server_address[1]}/", wait_until="networkidle")
            page.locator("#btn-welcome-start").click()
            expect(page.locator("#unit-title")).to_have_text("Как нейросеть видит изображение")
            page.locator('[data-id="ult_01_dataset"]').click()
            assert delayed_code.wait(timeout=3), "dataset code request did not start"
            page.locator('[data-id="ult_02_train"]').click()
            expect(page.locator("#unit-title")).to_have_text("Первое обучение Ultralytics")
            expect(page.locator("#file-select")).to_have_value("solution.py")
            expect(page.locator("#editor")).to_have_value(re.compile("def train_model"))
            release_code.set()
            expect(page.locator("#editor")).not_to_have_value(re.compile("REPLACE_ME"))
            expect(page.locator("#file-select")).to_have_value("solution.py")
            expect(page.locator("#editor-highlights .target-line")).to_have_count(1)
            browser.close()
    finally:
        release_code.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
