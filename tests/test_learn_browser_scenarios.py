"""Browser scenarios beyond the main smoke path (E7): theme, a stopped service, metric charts, transfer."""
from __future__ import annotations

import contextlib
import re
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest

from smartrain.services.learn.http_service import LearnHTTPServer, LearningService
from smartrain.services.learn.job_metrics import collect_metric_summaries
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn_ui


@contextlib.contextmanager
def serve(service: LearningService, *, onboarded=True) -> Iterator[LearnHTTPServer]:
    if onboarded and not service.workspace.learner_profile():
        service.workspace.save_learner_profile({"name": "Ученик"})
    server = LearnHTTPServer(("127.0.0.1", 0), service.handler())
    server.expected_host = "127.0.0.1"  # type: ignore[attr-defined]
    server.origin = "http://127.0.0.1"  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        with contextlib.suppress(Exception):
            server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@contextlib.contextmanager
def browser_page(viewport: dict[str, int] | None = None, *, classic=False):
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True, ignore_default_args=["--hide-scrollbars"] if classic else [])
        except playwright_api.Error as exc:
            pytest.skip(f"Playwright browser is not installed: {exc}")
        try:
            page = browser.new_page(viewport=viewport or {"width": 1280, "height": 900})
            page.set_default_timeout(30000)
            yield page, playwright_api.expect
        finally:
            browser.close()


def url(server: LearnHTTPServer, path: str = "/") -> str:
    return f"http://127.0.0.1:{server.server_address[1]}{path}"


def test_applied_review_is_bound_to_attempt_and_works_on_small_screen(tmp_path, monkeypatch):
    import runpy

    from smartrain.services.learn.applied_worker import run

    ws = LearningWorkspace(tmp_path)
    uid = "own_01_data"
    folder = ws.create_project(uid)
    fixtures = runpy.run_path(str(Path(__file__).with_name("learn_applied_solutions.py")))
    fixtures["source"](folder)
    with monkeypatch.context() as m:
        m.chdir(folder)
        run(ws, "operator", uid, "cpu")
    with serve(LearningService(ws)) as server, browser_page({"width": 390, "height": 850}) as (page, expect):
        page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
        page.locator("#part-practice").click()
        panel = page.locator(".applied-report")
        expect(panel).to_contain_text("Проверьте паспорт")
        panel.get_by_role("button", name="Перечень снимков").click()
        expect(panel).to_contain_text("1–12 из 12")
        panel.get_by_role("button", name="Снимок val").click()
        expect(panel.locator("img")).to_have_count(2)
        page.wait_for_function("[...document.querySelectorAll('.applied-report img')].every(i => i.naturalWidth > 0)")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
        page.goto(url(server, "/#/unit/own_03_defend"))
        page.reload(wait_until="networkidle")
        page.locator("#part-practice").click()
        expect(panel).to_contain_text("Сначала завершите")
        expect(panel.locator("a")).to_have_attribute("href", "#/unit/own_02_compare")
        expect(page.locator("#lesson-next")).to_be_disabled()


def lesson_ready(page, expect, timeout: int = 30000) -> None:
    expect(page.locator("#lesson")).to_have_attribute("aria-busy", "false", timeout=timeout)


def test_draft_recovery_on_another_port_and_explicit_disk_choice(tmp_path):
    root = tmp_path / "learn"
    ws = LearningWorkspace(root)
    route = "/#/unit/real_02_train"
    with browser_page() as (page, expect), serve(LearningService(ws)) as first:
        page.goto(url(first, route), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        page.locator("#file-select").select_option("answer.json")
        editor = page.locator("#editor")
        expect(editor).to_have_value(re.compile("class_objects"))
        path = ws.project_dir("real_02_train", "operator") / "answer.json"
        original = path.read_bytes()
        draft = '{"observation":"виден блик на гайке"}'
        editor.fill(draft)
        expect(page.locator("#draft-status")).to_contain_text("Черновик сохранён")
        assert path.read_bytes() == original
        # A fresh service on a different port has neither JS state nor the previous origin's storage.
        with serve(LearningService(LearningWorkspace(root))) as second:
            page.goto(url(second, route), wait_until="networkidle")
            lesson_ready(page, expect)
            expect(page.locator("#file-select")).to_have_value("answer.json")
            expect(editor).to_be_visible()
            expect(editor).to_have_value(draft)
            expect(page.locator("#draft-status")).to_contain_text("восстановлен")
            assert path.read_bytes() == original
            external = '{"observation":"новая версия с диска"}'
            path.write_text(external, encoding="utf-8")
            page.reload(wait_until="networkidle")
            lesson_ready(page, expect)
            expect(page.locator("#conflict-panel")).to_be_visible()
            expect(editor).to_have_value(draft)
            assert path.read_text(encoding="utf-8") == external
            page.locator("#btn-load-disk").click()
            expect(editor).to_have_value(external)
            expect(page.locator("#draft-panel")).to_be_hidden()
            assert not list((ws.state_dir / "drafts").glob("*.json"))
            # Start another draft, reload, and commit explicitly.
            editor.fill(draft)
            expect(page.locator("#draft-status")).to_contain_text("Черновик сохранён")
            page.reload(wait_until="networkidle")
            lesson_ready(page, expect)
            expect(editor).to_have_value(draft)
            page.locator("#btn-save").click()
            expect(page.locator("#save-state")).to_have_text("Сохранено")
            assert path.read_text(encoding="utf-8") == draft
            assert not list((ws.state_dir / "drafts").glob("*.json"))


def test_predict_optional_forecast_uses_matching_frames_and_learner_only(tmp_path):
    import json

    def run(conf, scores):
        return {"conf": conf, "imgsz": 64, "output_dir": "comparison", "frames": [{
            "name": "a.jpg", "sha256": "a" * 64, "box_count": len(scores),
            "boxes": [{"confidence": score} for score in scores]}]}

    report = {"baseline": run(.25, [.81]), "selected": run(.01, [.81, .12]), "reference": run(.01, [.99] * 5)}
    with serve(LearningService(LearningWorkspace(tmp_path))) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/ult_04_predict"), wait_until="networkidle")
        lesson_ready(page, expect)
        forecast = page.locator("[data-forecast]")
        expect(forecast).to_be_visible()
        forecast.get_by_label("Больше", exact=True).check()
        page.route("**/api/results/forecast-job/file?*", lambda r: r.fulfill(json={"text": json.dumps(report)}))
        page.evaluate("""async () => {
            const lesson = window.LearnLesson;
            const forecast = lesson.currentForecast(document.querySelector("#markdown"));
            const {createResultFiles} = await import("/results.js");
            lesson.recordForecast("forecast-job", forecast);
            document.querySelector('[name="prediction-forecast"][value="-1"]').click();
            createResultFiles({token: ""}).renderList({
                job_id: "forecast-job", attempt_id: forecast.attempt,
                files: [{path:"comparison/prediction_report.json", kind:"text", size:200}]
            });
        }""")
        view = page.locator(".prediction-view")
        expect(view).to_contain_text("Прогноз совпал")
        expect(view).to_contain_text("было 1, при 0,01 стало 2")
        expect(view).to_contain_text("0,12")
        assert page.evaluate("""async report => {
            const {predictionRows} = await import("/metrics.js");
            const {predictionComparison} = await import("/results.js");
            const original = window.LearnLesson.forecastReview("forecast-job", "other-attempt", 1);
            report.baseline.frames[0].sha256 = "wrong";
            return !original && predictionComparison(predictionRows(report)) === null;
        }""", report)
        forecast.get_by_role("button", name="Снять выбор").click()
        assert page.evaluate("window.LearnLesson.currentForecast(document.querySelector('#markdown'))") is None
        page.locator('#markdown a[href="#/unit/ult_03_val"]').click()
        expect(page).to_have_url(re.compile("ult_03_val$"))


def relative_luminance(css_color: str) -> float:
    channels = [int(part) / 255 for part in css_color[css_color.index("(") + 1:css_color.index(")")].split(",")[:3]]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_dark_theme_is_applied_readable_and_remembered(tmp_path) -> None:
    service = LearningService(LearningWorkspace(tmp_path / "learn"))
    with serve(service) as server, browser_page(classic=True) as (page, expect):
        page.goto(url(server, "/#/unit/ult_01_dataset"), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#btn-theme").click()
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        expect(page.locator("#btn-theme")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#btn-theme")).to_have_text("Светлая тема")

        page.reload(wait_until="networkidle")
        lesson_ready(page, expect)
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        # Override the browser's light OS preference, including native widgets and nested scrollbars.
        for selector in ("html", "#program", "#editor", "#log", "#artifact-dialog", "#storage-dialog"):
            scheme, colors = page.locator(selector).evaluate(
                "e => [getComputedStyle(e).colorScheme, getComputedStyle(e).scrollbarColor]"
            )
            assert scheme == "dark"
            assert colors != "auto"
            assert relative_luminance(colors[colors.rindex("rgb"):]) < 0.1
        _capture(page, "dark-scrollbars")
        page.emulate_media(color_scheme="dark")
        page.locator("#btn-theme").click()
        assert page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "light"
        page.locator("#btn-theme").click()
        background = page.evaluate("getComputedStyle(document.body).backgroundColor")
        text = page.evaluate("getComputedStyle(document.querySelector('#unit-title')).color")
        dark, light = sorted((relative_luminance(background), relative_luminance(text)))
        assert relative_luminance(background) < 0.2, background
        assert (light + 0.05) / (dark + 0.05) >= 4.5, (background, text)


def test_parts_keep_scroll_draft_and_result_tab(tmp_path):
    with serve(LearningService(LearningWorkspace(tmp_path / "learn"))) as server, browser_page(
        {"width": 1366, "height": 768}, classic=True
    ) as (page, expect):
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url(server, "/#/unit/ult_02_train"), wait_until="networkidle")
        lesson_ready(page, expect)
        theory, practice = page.locator("#part-theory"), page.locator("#part-practice")
        expect(page.locator("#practice")).to_be_hidden()
        expect(page.locator("#lesson-top")).to_have_text("Урок 6 из 24")
        page.locator("#contents").click()
        expect(page.locator("#program")).to_be_hidden()
        page.locator("#contents").click()
        expect(page.locator("#program")).to_be_visible()

        page.evaluate("window.scrollTo(0, 1200)")
        expect(theory).to_be_in_viewport()
        reading = page.evaluate("scrollY")
        theory.press("ArrowRight")
        expect(practice).to_be_focused()
        expect(page.locator("#theory")).to_be_hidden()
        assert page.locator("#practice").evaluate("e => getComputedStyle(e).overflowY") == "visible"
        page.locator("#jump-work").click()
        editor = page.locator("#editor")
        expect(editor).to_be_focused()
        draft = editor.input_value() + "\n# own draft"
        editor.fill(draft)
        page.locator("#jump-results").click()
        page.locator("#tab-files").click()
        working = page.evaluate("scrollY")
        assert working > 300
        theory.click()
        assert abs(page.evaluate("scrollY") - reading) < 3
        practice.click()
        assert abs(page.evaluate("scrollY") - working) < 3
        expect(page.locator("#tab-files")).to_have_attribute("aria-selected", "true")
        expect(editor).to_have_value(draft)
        expect(page.locator("#save-state")).to_have_text("Есть изменения")

        theory.click()
        link = page.locator("[data-lesson-action=metrics]").first
        link.click()
        expect(page.locator("#tab-metrics")).to_be_focused()
        expect(page.locator("#result-metrics")).to_be_visible()
        theory.click()
        expect(link).to_be_focused()
        expect(link).to_be_in_viewport()
        page.locator("#to-practice").click()
        page.locator("#lesson-next").click()
        expect(page.locator("#unit-title")).to_have_text("Валидация и метрики")
        lesson_ready(page, expect)
        expect(theory).to_have_attribute("aria-pressed", "true")
        page.go_back()
        expect(page.locator("#unit-title")).to_have_text("Первое обучение Ultralytics")
        lesson_ready(page, expect)
        expect(editor).to_be_visible()
        expect(editor).to_have_value(draft)

        # A conflicting external edit must be actionable even if we navigated from the text.
        editor.fill(draft + " changed")
        theory.click()
        path = Path(page.locator("#project-path").get_attribute("data-full")) / "solution.py"
        assert path.is_relative_to(tmp_path)
        path.write_text(draft + " external", encoding="utf-8")
        page.locator("#lesson-prev").click()
        expect(page.locator("#conflict-panel")).to_be_in_viewport()
        expect(editor).to_have_value(draft + " changed")
        assert path.read_text(encoding="utf-8") == draft + " external"
        assert not errors


def test_compact_program_and_quiz_switching(tmp_path):
    with serve(LearningService(LearningWorkspace(tmp_path / "learn"))) as server, browser_page(
        {"width": 390, "height": 844}, classic=True
    ) as (page, expect):
        page.goto(url(server), wait_until="networkidle")
        page.locator("#welcome-contents").click()
        expect(page.locator("#contents-dialog")).to_be_visible()
        page.locator('[data-id="ml_01_neural_networks"]').click()
        expect(page.locator("#contents-dialog")).to_be_hidden()
        expect(page.locator("#lesson-prev")).to_be_disabled()
        page.locator("[data-lesson-action=quiz]").click()
        answer = page.locator("#quiz input").first
        answer.check()
        page.locator("#part-theory").click()
        expect(answer).to_be_hidden()
        page.locator("#part-practice").click()
        expect(answer).to_be_checked()
        page.locator("#contents").click()
        page.keyboard.press("Escape")
        expect(page.locator("#contents")).to_be_focused()
        page.locator("#contents").click()
        page.locator('[data-id="project_capstone"]').click()
        expect(page.locator("#lesson-top")).to_have_text("Урок 18 из 24")
        expect(page.locator("#lesson-next")).to_be_enabled()
        page.locator("#lesson-prev").click()
        expect(page.locator("#lesson-top")).to_have_text("Урок 17 из 24")
        for width in (320, 390, 768, 900, 901, 960, 1280, 1920):
            page.set_viewport_size({"width": width, "height": 768})
            for part in ("practice", "theory"):
                page.locator("#part-" + part).click()
                expect(page.locator("#" + part)).to_be_visible()
                assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth"), (width, part)
                expect(page.locator("#part-" + part)).to_be_in_viewport()


def test_a_stopped_service_is_reported_and_keeps_the_page_blocked(tmp_path) -> None:
    service = LearningService(LearningWorkspace(tmp_path / "learn"))
    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/ult_01_dataset"), wait_until="networkidle")
        lesson_ready(page, expect)
        server.shutdown()
        server.server_close()

        dialog = page.locator("#service-offline")
        expect(dialog).to_be_visible(timeout=30000)
        expect(page.locator("#offline-title")).to_have_text("Учебный помощник остановлен")
        expect(page.locator("#offline-message")).to_contain_text("сохранённые файлы и прогресс не пострадали")
        page.keyboard.press("Escape")
        expect(dialog).to_be_visible()
        page.locator("#btn-offline-retry").click()
        expect(dialog).to_be_visible()


def test_metric_charts_draw_lines_for_a_multi_epoch_run(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    project = workspace.create_project("ult_02_train", "operator")
    attempt_id = workspace.load_progress()["active_attempts"]["operator:ult_02_train"]
    result = workspace.state_dir / "results" / "chart-job" / "project"
    run = result / "runs" / "detect" / "learn_train"
    run.mkdir(parents=True)
    header = "epoch,train/box_loss,val/box_loss,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B)\n"
    rows = ["1,2.1,2.4,0.2,0.3,0.30,0.12\n", "2,1.8,2.1,0.4,0.4,0.45,0.20\n",
            "3,1.6,1.9,0.5,0.5,0.55,0.26\n", "4,1.5,1.8,0.6,0.6,0.62,0.31\n"]
    (run / "results.csv").write_text(header + "".join(rows), encoding="utf-8")
    (run / "args.yaml").write_text("imgsz: 64\nepochs: 4\n", encoding="utf-8")
    job = {"job_id": "chart-job", "kind": "run", "unit_id": "ult_02_train", "track": "operator",
           "attempt_id": attempt_id, "phase": "practice", "project_path": str(project),
           "unit_version": workspace.get_unit("ult_02_train")["version"], "command": ["python", "train.py"],
           "device": "cpu", "state": "passed", "exit_code": 0, "created_at": 10.0, "log": "TRAIN_OK",
           "log_truncated": False, "detail": "done", "result": {"exit_code": 0, "result_path": str(result)}}
    job["metric_summaries"] = collect_metric_summaries(result, workspace.state_dir / "results")
    service.jobs._jobs[job["job_id"]] = job
    service.jobs._write(job)

    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/ult_02_train"), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        page.locator("#tab-metrics").click()
        charts = page.locator("#metric-summary .metric-chart")
        expect(charts).to_have_count(2)
        expect(charts.nth(0)).to_have_attribute("aria-label", "Потери: box_loss")
        expect(charts.nth(1)).to_have_attribute("aria-label", "Качество на val")
        expect(page.locator("#metric-summary .metric-chart polyline")).to_have_count(4)
        expect(page.locator("#metric-summary .metric-chart circle")).to_have_count(16)
        expect(page.locator("#metric-summary")).not_to_contain_text("Эпох слишком мало")


@pytest.mark.learn_slow
def test_transfer_with_a_changed_parameter_is_confirmed_in_the_browser(tmp_path) -> None:
    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    unit = workspace.get_unit("lab_01_prep")
    (workspace.create_project("lab_01_prep", "operator") / "solution.py").write_text(
        _pilot_solution("lab_01_prep"), encoding="utf-8")
    practice = workspace.run_check(unit["task"], device="cpu", track="operator", unit_id="lab_01_prep")
    assert practice["ok"], practice.get("detail")

    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/lab_01_prep"), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        expect(page.locator("#phase-badge")).to_have_text("Новый вариант")
        expect(page.locator("#file-select")).to_have_value("prep.py")
        editor = page.locator("#editor")
        source = editor.input_value()
        assert 'STRATEGY = "copy"' in source
        # The unchanged practice solution must not pass the transfer.
        page.locator("#btn-check").click()
        expect(page.locator("#phase-badge")).to_have_text("Новый вариант")
        expect(page.locator("#btn-check")).to_be_enabled(timeout=180000)
        expect(page.locator("#job-summary")).to_contain_text("copy", timeout=30000)

        editor.fill(source.replace('STRATEGY = "copy"', 'STRATEGY = "oversample"'))
        page.locator("#btn-check").click()
        expect(page.locator("#phase-badge")).to_have_text("Навык подтверждён", timeout=180000)
    assert workspace.unit_view("lab_01_prep", "operator")["mastered"] is True
    assert Path(workspace.project_dir("lab_01_prep", "operator"), "prep.py").read_text(encoding="utf-8").count(
        'STRATEGY = "oversample"') == 1


def _capture(page, name):
    import os
    if proof := os.getenv("LEARN_PROOF"):
        page.screenshot(path=str(Path(proof) / (name + ".png")))


def test_quiz_retry_and_optional_review(tmp_path):
    w = LearningWorkspace(tmp_path / "learn")
    service = LearningService(w)
    errors = []
    with serve(service) as server, browser_page() as (page, expect):
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        for uid, wrong, button, panel, prefix, count in [
            ("ml_01_neural_networks", "confidence", "btn-check-quiz", "#quiz", "", 6),
            ("lab_02_knobs", "imgsz_cost", "btn-self-check", "#self-check", "self-", 5),
        ]:
            page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
            lesson_ready(page, expect)
            if panel == "#quiz":
                page.locator("#part-practice").click()
            unit = w.get_unit(uid)
            questions = w.checks[unit.get("self_check") or unit["task"]]["questions"]
            container = page.locator(panel)
            expect(container.locator("fieldset")).to_have_count(count)
            choices = {q["id"]: q["correct"] for q in questions}
            order = container.locator("input").evaluate_all("els => els.map(el=>el.value)")
            for qid, correct in choices.items():
                answer = ("b" if prefix else "a") if qid == wrong else correct
                page.locator(f'input[name="{prefix}{qid}"][value="{answer}"]').check()
            page.locator("#" + button).click()
            expect(container).to_contain_text(f"{count-1} из {count} верно", timeout=20000)
            incorrect = container.locator(".quiz-feedback.incorrect")
            expect(incorrect).to_have_count(1)
            incorrect.scroll_into_view_if_needed()
            _capture(page, uid + "-hint")
            if prefix:
                expect(incorrect).not_to_contain_text("вчетверо")
                incorrect.locator("button").click()
                expect(incorrect).to_contain_text("вчетверо")
                _capture(page, "self-review")
            else:
                expect(incorrect.locator("button")).to_have_count(0)
            page.locator(f'input[name="{prefix}{wrong}"][value="{choices[wrong]}"]').check()
            expect(incorrect).to_have_count(0)
            expect(container).not_to_contain_text(f"{count-1} из {count} верно", timeout=20000)
            expect(container.locator(".quiz-feedback.correct")).to_have_count(count-1)
            page.reload(wait_until="networkidle")
            lesson_ready(page, expect)
            expect(container).to_contain_text("Ответ изменён")
            expect(incorrect).to_have_count(0)
            assert order == container.locator("input").evaluate_all("els => els.map(el=>el.value)")
            page.locator("#" + button).click()
            expect(container).to_contain_text(f"{count} из {count} верно", timeout=20000)
            page.reload(wait_until="networkidle")
            lesson_ready(page, expect)
            expect(container).to_contain_text(f"{count} из {count} верно", timeout=20000)
            expect(container.locator(".quiz-feedback.correct")).to_have_count(count)
            assert "Ваш ответ:" not in container.inner_text()
            assert w.unit_view(uid, "operator")["mastered"] == (not prefix)
        assert not errors


def test_file_preview_and_confirmed_cleanup(tmp_path):
    import os
    import shutil

    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    uid = "st_05_analyze"
    project = workspace.create_project(uid, "operator")
    sources = {p: p.read_bytes() for p in project.rglob("*") if p.is_file()}
    progress = workspace.load_progress()
    attempt = progress["active_attempts"]["operator:" + uid]
    roots = []
    for i in range(3):
        jid = f"result-{i}"
        root = workspace.state_dir / "results" / jid / "p"
        roots.append(root)
        root.mkdir(parents=True)
        (root / "args.yaml").write_text("imgsz: 64")
        job = dict(job_id=jid, kind="run", state="passed", phase="practice", track="operator",
                   created_at=100+i, unit_id=uid, attempt_id=attempt, log="OK", project_path=str(project),
                   result={"result_path": str(root)}, unit_version=workspace.get_unit(uid)["version"])
        service.jobs._write(job)
    progress["verified_files"]["operator:" + uid] = {"result_id": "result-0"}
    workspace.save_progress(progress)
    analytics = root / "analytics"
    analytics.mkdir()
    for name in ("comparison_runs.json", "runs_summary.csv"):
        if real := os.getenv("LEARN_ANALYTICS"):
            shutil.copyfile(Path(real) / name, analytics / name)
        else:
            (analytics / name).write_text('{"run":1}' if name.endswith("json") else "id,map\n001,0.5")
    for filename, text in [("best.pt", "x"), ("model.onnx", "y"), ("bad.json", "oops"),
                           ("training_metadata.json", '{"run":1}'), ("sample.svg", "<svg/>")]:
        (root / filename).write_text(text)
    labels = root / ("Длинное имя папки " * 3).strip()
    labels.mkdir()
    for i in range(25):
        (labels / f"test_{i}.txt").write_text("label")
    errors = []
    with serve(service) as server, browser_page() as (page, expect):
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        page.locator("#tab-files").click()
        dialog = page.locator("#artifact-dialog")
        for width, name, selector in [(1440, "test_15.txt", "ol"), (960, "comparison_runs.json", "ol"),
                                      (390, "runs_summary.csv", "table"), (390, "training_metadata.json", "ol"),
                                      (390, "args.yaml", "ol"), (960, "best.pt", "p"),
                                      (960, "model.onnx", "p"), (1440, "sample.svg", "p"),
                                      (1440, "bad.json", "ol")]:
            page.set_viewport_size({"width": width, "height": 840})
            if name in ("runs_summary.csv", "best.pt"):
                page.locator("#btn-theme").click()
            page.locator("#file-tools input").fill(name)
            opener = page.locator("#file-list button").first
            opener.scroll_into_view_if_needed()
            opener.focus()
            y = page.evaluate("window.scrollY")
            opener.press("Enter")
            expect(dialog.locator("#artifact-content " + selector).first).to_be_visible()
            expect(dialog.locator("#artifact-title")).to_have_text(name)
            overflow = page.evaluate("""() => [...document.querySelectorAll('body *')].filter(el =>
                el.getBoundingClientRect().right > document.documentElement.clientWidth + 1)
                .slice(0,12).map(el=>[el.id||el.className||el.tagName,el.getBoundingClientRect().right])""")
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth"), (width, overflow)
            _capture(page, "file-" + name)
            page.keyboard.press("Escape")
            expect(opener).to_be_focused()
            expect(page.locator("#tab-files")).to_have_attribute("aria-selected", "true")
            assert abs(page.evaluate("window.scrollY") - y) < 3
        page.locator("#btn-storage").click()
        target = page.locator("#storage-content")
        preview = target.get_by_text("Проверить, что будет удалено")
        expect(preview).to_be_disabled()
        boxes = target.locator("input")
        expect(boxes.last).to_be_disabled()
        boxes.first.check()
        boxes.nth(1).check()
        preview.click()
        expect(target).to_contain_text("Удалить 2 результата")
        _capture(page, "cleanup-plan")
        target.get_by_text("Назад").click()
        boxes.first.uncheck()
        preview.click()
        target.get_by_text("Удалить 1 результат").click()
        expect(page.locator("#storage-notice")).to_contain_text("Удалено 1 результат")
        assert roots[0].exists() and roots[2].exists() and not roots[1].exists()
        page.keyboard.press("Escape")
        weights = workspace.state_dir / "exp" / ("a" * 12) / "fit/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"x" * 2048)
        page.locator("#btn-storage").click()
        target.get_by_text("Неиспользуемые веса опытов").click()
        expect(target).to_contain_text("модель придётся обучить снова")
        _capture(page, "cleanup-weights")
        assert weights.is_file()
        target.get_by_role("button", name="Удалить неиспользуемые веса").click()
        expect(page.locator("#storage-notice")).to_contain_text("Освобождено")
        expect(target.get_by_text("Неиспользуемые веса опытов")).to_have_count(0)
        assert not weights.exists() and roots[0].exists() and roots[2].exists()
        assert workspace.load_progress()["verified_files"] == progress["verified_files"]
        assert sources and all(path.read_bytes() == data for path, data in sources.items())
        assert not errors


def test_finish_capstone_first_then_open_registry(tmp_path):
    w = LearningWorkspace(tmp_path / "course")
    service = LearningService(w)
    uid = "project_capstone"
    unit = w.get_unit(uid)
    folder = w.create_project(uid)
    p = w.load_progress()
    state = p["tracks"]["operator"]
    key = "operator:" + uid
    state["mastered"].append(uid)
    state["completed"].append(uid)
    p["verified_files"][key] = {
        "attempt_id": p["active_attempts"][key], "unit_version": unit["version"],
        "task_id": unit["task"], "check_version": w.checks[unit["task"]].get("version", 1),
        "input_fingerprint": w._source_fingerprint(folder, unit), "phase": "practice",
    }
    p["requirements"][p["active_attempts"][key]] = {"project": {
        "version": w.checks[unit["task"]]["version"], "unit_version": unit["version"],
        "job_id": "project-fixture", "source_attempt": p["active_attempts"][key],
        "fingerprint": w._source_fingerprint(folder, unit), "source": "current"}}
    w.save_progress(p)
    uid = "st_06_test_registry"
    project = w.create_project(uid)
    root = w.state_dir / "results" / "registry" / "p"
    root.mkdir(parents=True)
    (root / "training_metadata.json").write_text('{"training_info":{"hyperparameters":{"image_size":64}}}')
    (root / "sample.pt").write_bytes(b"fixture")
    service.jobs._write(dict(job_id="registry", kind="run", state="passed", phase="practice", track="operator",
                             unit_id=uid, created_at=100, log="OK", project_path=str(project),
                             attempt_id=w.load_progress()["active_attempts"]["operator:" + uid],
                             result={"result_path": str(root)}, unit_version=w.get_unit(uid)["version"]))
    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/project_capstone"), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        expect(page.locator("#next-unit")).to_contain_text("Аудит и разметка болтовых соединений")
        expect(page.locator("#progress-count")).to_contain_text("1 / 24")
        page.locator('[data-id="st_06_test_registry"]').click()
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        page.locator("#tab-files").click()
        page.locator("#file-tools input").fill("training_metadata")
        page.locator("#file-list button").first.click()
        expect(page.locator("#artifact-content")).to_contain_text("image_size")
        _capture(page, "registry-metadata")


def test_multi_error_links_and_reset(tmp_path):
    w = LearningWorkspace(tmp_path / "learn")
    service = LearningService(w)
    uid = "ml_01b_training"
    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        questions = w.checks[w.get_unit(uid)["task"]]["questions"]
        for index, q in enumerate(questions):
            answer = q["correct"]
            if index in (0, 2, 4, 5):
                answer = next(o["id"] for o in q["options"] if o["id"] != answer)
            page.locator(f'input[name="{q["id"]}"][value="{answer}"]').check()
        page.locator("#btn-check-quiz").click()
        links = page.locator(".quiz-outcome button")
        expect(links).to_have_count(4, timeout=30000)
        rows = page.locator(".quiz-outcome .quiz-link-row")
        expect(rows).to_have_count(4)
        assert links.all_text_contents() == ["Вопрос 1", "Вопрос 3", "Вопрос 5", "Вопрос 6"]
        for index, number in enumerate((1, 3, 5, 6)):
            row = rows.nth(index)
            expect(row.locator("button")).to_have_accessible_name(f"Перейти к вопросу {number}")
            feedback = page.locator("#quiz fieldset").nth(number - 1).locator(".quiz-feedback.incorrect")
            hint = feedback.evaluate("e => e.firstChild.textContent.trim()")
            assert hint
            expect(row.locator("span")).to_have_text(hint)
        links.nth(1).click()
        expect(page.locator("#quiz fieldset").nth(2).locator(":checked")).to_be_focused()
        page.once("dialog", lambda dialog: dialog.dismiss())
        page.locator("#btn-reset-progress").click()
        expect(links).to_have_count(4)
        page.once("dialog", lambda dialog: dialog.accept())
        page.locator("#btn-reset-progress").click()
        expect(page.locator("#welcome")).to_be_visible(timeout=15000)
        assert not w.load_progress()["quiz_history"]


def test_analyze_metrics_show_selected_pair_and_explain_zero_tie(tmp_path):
    import json

    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    uid = "st_05_analyze"
    project = workspace.create_project(uid, "operator")
    attempt = workspace.load_progress()["active_attempts"]["operator:" + uid]
    index = {"imgsz_64": "runs/learn_demo/b", "imgsz_96": "runs/learn_demo/a"}
    (project / "analytics").mkdir(exist_ok=True)
    (project / "analytics/comparison_runs.json").write_text(json.dumps(index))
    for name, loss in (("a", "4.19018"), ("b", "4.88839"), ("old", "1.12345")):
        folder = project / "runs/learn_demo" / name / "train-ultralytics"
        folder.mkdir(parents=True)
        (folder / "results.csv").write_text(
            "epoch,time,metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),val/box_loss\n"
            f"1,3.19264,0,0,0,0,{loss}\n"
        )
    result = service.jobs._snapshot_artifacts("pair", project, uid)
    service.jobs._write(dict(job_id="pair", kind="run", state="passed", phase="practice", track="operator",
                             created_at=100, unit_id=uid, attempt_id=attempt, log="OK", project_path=str(project),
                             result={"result_path": result}, unit_version=workspace.get_unit(uid)["version"],
                             metrics_comparison={"status": "unavailable", "reason": "Нет метрик в завершённом задании."}))
    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        page.locator("#tab-metrics").click()
        summary = page.locator("#metric-summary")
        expect(summary.locator("tr").first.locator("th")).to_have_text(["Метрика", "imgsz=64", "imgsz=96"])
        expect(summary).to_contain_text("Лучшая mAP50-95 на val")
        expect(summary.locator("tr").filter(has_text="Потери").locator("td")).to_have_text(
            ["Потери рамок на val", "4.888", "4.190"])
        expect(summary).to_contain_text("Можно выбрать любой")
        expect(summary).not_to_contain_text("Нет метрик")
        expect(summary.locator("td.best, .metric-card, .metric-chart")).to_have_count(0)
        expect(summary).to_contain_text("0 в поле metric_value")
        page.locator("#tab-metrics").evaluate("el => el.scrollIntoView({block: 'center'})")
        _capture(page, "analyze-zero")


def test_storage_long_list_keeps_actions_in_view(tmp_path):
    workspace = LearningWorkspace(tmp_path / "learn")
    service = LearningService(workspace)
    uid = "st_05_analyze"
    project = workspace.create_project(uid, "operator")
    with serve(service) as server, browser_page({"width": 960, "height": 640}) as (page, expect):
        page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
        lesson_ready(page, expect)
        dialog = page.locator("#storage-dialog")
        page.locator("#btn-storage").click()
        expect(dialog).to_contain_text("Сохранённых результатов с файлами пока нет")
        _capture(page, "storage-empty")
        page.keyboard.press("Escape")
        for i in range(52):
            jid = f"result-{i}"
            root = workspace.state_dir / "results" / jid / "p"
            root.mkdir(parents=True)
            (root / "args.yaml").write_text("imgsz: 64")
            service.jobs._write(dict(job_id=jid, kind="run", state="passed", phase="practice", track="operator",
                                     created_at=100+i, unit_id=uid, log="OK", project_path=str(project),
                                     result={"result_path": str(root)}, unit_version=workspace.get_unit(uid)["version"]))
            if i == 0:
                progress = workspace.load_progress()
                progress["verified_files"]["operator:" + uid] = {"result_id": jid}
                workspace.save_progress(progress)
                page.locator("#btn-storage").click()
                expect(dialog).to_contain_text("Все результаты на этой странице защищены")
                expect(dialog.locator("input")).to_be_disabled()
                expect(dialog).to_contain_text("Подтверждает освоение урока")
                page.keyboard.press("Escape")
        page.locator("#btn-storage").click()
        boxes = dialog.locator("input")
        expect(boxes).to_have_count(50)
        boxes.last.check()
        preview = dialog.get_by_text("Проверить, что будет удалено")
        expect(preview).to_be_enabled()
        _capture(page, "storage-list")
        for width, height in [(960, 640), (390, 720)]:
            page.set_viewport_size({"width": width, "height": height})
            boxes.last.scroll_into_view_if_needed()
            expect(preview).to_be_in_viewport(timeout=1000)
            expect(page.locator("#storage-close")).to_be_in_viewport()
        dialog.get_by_text("Следующие 50").click()
        expect(boxes).to_have_count(2)
        boxes.first.check()
        preview.click()
        expect(dialog.get_by_text("Удалить 2 результата")).to_be_in_viewport()
        dialog.get_by_text("Назад").click()
        expect(boxes.first).to_be_checked()


def test_lesson_guides_tables_and_scrolled_editor(tmp_path):
    w = LearningWorkspace(tmp_path / "learn")
    with serve(LearningService(w)) as server, browser_page({"width": 1366, "height": 768}, classic=True) as (page, expect):
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url(server, "/#/unit/ml_01_neural_networks"), wait_until="networkidle")
        lesson_ready(page, expect)
        widget = page.locator(".conv-widget")
        widget.get_by_text("Следующий шаг").click()
        expect(widget.locator(".conv-result")).to_contain_text("680")
        widget.scroll_into_view_if_needed()
        _capture(page, "conv")
        widget.get_by_text("Сначала").click()
        expect(widget.locator(".conv-result")).to_contain_text("Шаг 1")
        page.locator("[data-lesson-action=quiz]").click()
        expect(page.locator("fieldset input").first).to_be_focused()
        page.goto(url(server, "/#/unit/yolo_01_overview"), wait_until="networkidle")
        expect(page.locator("#markdown tr").filter(has_text="yolo11n.pt").first).to_contain_text("весов")
        page.goto(url(server, "/#/unit/ult_02_train"), wait_until="networkidle")
        lesson_ready(page, expect)
        term = page.locator("#markdown td .term").first
        term.scroll_into_view_if_needed()
        term.focus()
        expect(term.locator(".term-tip")).to_be_visible()
        tip = term.locator(".term-tip").bounding_box()
        assert tip and tip["x"] >= 0 and tip["x"] + tip["width"] < 1366
        _capture(page, "table-help")
        page.keyboard.press("Escape")
        expect(term.locator(".term-tip")).to_be_hidden()
        page.locator("[data-lesson-action=editor]").click()
        editor = page.locator("#editor")
        expect(editor).to_be_focused()
        text = editor.input_value() + "\n# " + "x" * 170 + "\n" + "\n".join(f"# row {i}" for i in range(90))
        editor.fill(text)
        for width in (1366, 1280, 1279, 960, 390):
            page.set_viewport_size({"width": width, "height": 768})
            editor.evaluate("e => {e.scrollTop=e.scrollHeight; e.scrollLeft=35}")
            page.evaluate("() => new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))")
            assert page.evaluate("""() => {
              const e=document.querySelector('#editor'), h=document.querySelector('#editor-highlights');
              const last=h.lastChild.getBoundingClientRect(), number=document.querySelector('#line-numbers').lastChild.getBoundingClientRect();
              const style=getComputedStyle(e);
              const expected=e.getBoundingClientRect().top + parseFloat(style.paddingTop) +
                    (h.children.length-1)*parseFloat(style.lineHeight) - e.scrollTop;
              return Math.abs(last.top-number.top)<1 && Math.abs(last.top-expected)<1 &&
                Math.abs(last.left-e.getBoundingClientRect().left-parseFloat(style.paddingLeft)+e.scrollLeft)<1 &&
                document.documentElement.scrollWidth <= innerWidth;
            }""")
        with page.expect_response("**/api/code/save"):
            assert editor.evaluate("""e => !e.dispatchEvent(new KeyboardEvent('keydown',
              {key:'ы',code:'KeyS',ctrlKey:true,cancelable:true,bubbles:true}))""")
        assert w.read_code("ult_02_train", "operator")["content"].strip().endswith("# row 89")
        assert not errors


def _pilot_solution(unit):
    import runpy
    return runpy.run_path(str(Path(__file__).with_name("learn_pilot_solutions.py")))["SOLUTIONS"][unit]


def test_programming_from_predict_and_project(tmp_path):
    w = LearningWorkspace(tmp_path / "course")
    uid = "ult_04_predict"
    with serve(LearningService(w)) as server, browser_page() as (page, expect):
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        expect(page.locator("#file-select")).to_have_value("solution.py")
        editor = page.locator("#editor")
        solution = _pilot_solution(uid)
        editor.fill("def broken(:")
        page.locator("#btn-probe").click()
        page.get_by_role("button", name="К строке 1", exact=True).click(timeout=15000)
        expect(editor).to_be_focused()
        assert editor.evaluate("e => e.selectionStart === 0 && e.selectionEnd === e.value.length")
        editor.fill(solution)
        expect(page.locator("#job-summary")).to_contain_text("Код изменён")
        for source, msg, name in [(solution.replace("sum(not ids for ids in frames.values())", "9"),
                                   "Кадры без рамок", "predict-error"), (solution, "Функции проверены", "predict-ok")]:
            editor.fill(source)
            page.locator("#btn-probe").click()
            expect(page.locator("#job-summary")).to_contain_text(msg, timeout=30000)
            _capture(page, name)
        page.reload(wait_until="networkidle")
        expect(editor).to_have_value(solution)
        assert not w.unit_view(uid)["mastered"]
        page.locator('[data-id="project_capstone"]').click()
        expect(page.locator("#file-select")).to_have_value("train_capstone.py")
        page.locator("#part-practice").click()
        expect(page.locator("#btn-run")).to_contain_text("Обучить")
        expect(page.locator("#btn-analyze")).to_be_hidden()
        assert "import" not in editor.input_value()
        _capture(page, "project-start")
        assert not errors


def test_preview_upgrade_and_solve_code(tmp_path):
    import runpy
    legacy = runpy.run_path(str(Path(__file__).with_name("test_learn_upgrade.py")))
    w = LearningWorkspace(tmp_path / "course")
    uid = legacy["UNIT"]
    attempt, _ = legacy["old_attempt"](w)
    for phase in ["practice", "transfer"]:
        legacy["old_check"](w, attempt, phase)
    with serve(LearningService(w)) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/" + uid), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#part-practice").click()
        page.on("dialog", lambda dialog: dialog.accept())
        page.locator("#btn-upgrade").click()
        expect(page.locator("#file-select")).to_have_value("solution.py")
        expect(page.locator("#btn-run")).to_be_hidden()
        page.locator("#editor").fill(_pilot_solution(uid))
        page.locator("#btn-check").click()
        expect(page.locator("#phase-badge")).to_have_text("Навык подтверждён", timeout=30000)
        _capture(page, "upgraded")
        assert w.unit_view(uid)["mastered"]


@pytest.mark.parametrize("width", [390, 1280])
def test_navigation_retains_header_and_returns_to_reading(tmp_path, width):
    with serve(LearningService(LearningWorkspace(tmp_path / "learn"))) as server, browser_page(
        {"width": width, "height": 840}, classic=True
    ) as (page, expect):
        page.goto(url(server, "/#/unit/ult_02_train"), wait_until="networkidle")
        lesson_ready(page, expect)
        nav = page.locator("#lesson-nav")
        header = page.locator(".topbar")
        initial = nav.bounding_box()["y"]
        assert initial > 0
        page.locator("#part-practice").click()
        assert nav.bounding_box()["y"] == pytest.approx(initial, abs=1)
        page.evaluate("window.scrollTo(0, 900)")
        y = page.evaluate("window.scrollY")
        page.locator("#part-theory").click()
        assert nav.bounding_box()["y"] == pytest.approx(0, abs=1)
        expect(header).not_to_be_in_viewport()
        expect(page.locator("#unit-title")).to_be_in_viewport()
        page.locator("#part-practice").click()
        assert page.evaluate("window.scrollY") == pytest.approx(y, abs=1)
        page.evaluate("""() => {
            window.headerSamples = [];
            const measure = () => {
                if (!window.headerSamples) return;
                window.headerSamples.push(document.querySelector(".topbar").getBoundingClientRect().bottom);
                requestAnimationFrame(measure);
            };
            measure();
        }""")
        page.locator("#lesson-next").click()
        expect(page.locator("#unit-title")).to_have_text("Валидация и метрики")
        lesson_ready(page, expect)
        expect(page.locator("#unit-title")).to_be_in_viewport()
        assert nav.bounding_box()["y"] == pytest.approx(0, abs=1)
        page.go_back()
        expect(page.locator("#unit-title")).to_have_text("Первое обучение Ultralytics")
        lesson_ready(page, expect)
        expect(page.locator("#practice")).to_be_visible()
        assert page.evaluate("Math.max(...window.headerSamples)") <= 0
        page.evaluate("window.headerSamples = null; window.scrollTo(0, 0)")
        page.locator("#lesson-prev").click()
        # The first visit also creates the dataset. Its lesson number is
        # committed with the navigation controls at the end of the open.
        lesson_ready(page, expect)
        expect(page.locator("#lesson-top")).to_have_text("Урок 5 из 24")
        assert nav.bounding_box()["y"] == pytest.approx(initial, abs=1)


@pytest.mark.parametrize("width, direct", [(390, False), (1280, True)])
def test_first_profile_blocks_lesson_then_survives_reload_and_edits(tmp_path, width, direct):
    ws = LearningWorkspace(tmp_path / "learn")
    uid = "ult_02_train"
    if direct:
        ws.create_project(uid)
    with serve(LearningService(ws), onboarded=False) as server, browser_page(
        {"width": width, "height": 780}, classic=True
    ) as (page, expect):
        page.goto(url(server, "/#/unit/" + uid if direct else "/"), wait_until="networkidle")
        dialog, name = page.locator("#profile-dialog"), page.locator("#learner-name")
        expect(dialog).to_be_visible()
        expect(name).to_be_focused()
        expect(page.locator("#units")).to_be_empty()
        page.keyboard.press("Escape")
        expect(dialog).to_be_visible()
        name.fill("   ")
        page.locator("#profile-save").click()
        expect(page.locator("#profile-error")).to_be_visible()
        name.fill("Ирина")
        page.locator("#learner-email").fill("invalid")
        page.locator("#profile-save").click()
        expect(dialog).to_be_visible()
        page.locator("#learner-email").fill("")
        page.locator("#profile-save").click()
        lesson_ready(page, expect)
        if not direct:
            page.locator("#btn-welcome-start").click()
        else:
            expect(page.locator("#unit-title")).to_have_text("Первое обучение Ultralytics")
        button = page.locator("#learner")
        expect(button).to_have_text("Ирина")
        before = page.locator("#lesson-nav").bounding_box()["y"]
        button.click()
        name.fill("Отмена")
        page.keyboard.press("Escape")
        expect(button).to_be_focused()
        button.click()
        expect(name).to_have_value("Ирина")
        name.fill("Имя" * 25)
        page.locator("#learner-email").fill("learner@example.org")
        page.locator("#profile-save").click()
        expect(button).to_have_text("Имя" * 25)
        assert page.locator("#lesson-nav").bounding_box()["y"] == pytest.approx(before, abs=1)
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.reload(wait_until="networkidle")
        lesson_ready(page, expect)
        expect(dialog).to_be_hidden()
        expect(button).to_have_text("Имя" * 25)
        assert ws.learner_profile()["email"] == "learner@example.org"


@pytest.mark.parametrize("with_profile", [False, True])
@pytest.mark.parametrize("started", [False, True])
def test_introduction_after_restart_depends_only_on_saved_profile(tmp_path, started, with_profile):
    root = tmp_path / "learn"
    previous = LearningWorkspace(root)
    if started:
        previous.create_project("ml_01b_training")
    if with_profile:
        previous.save_learner_profile({"name": "Ирина"})

    # Reopen the data directory as an updated service, with a new browser session.
    ws = LearningWorkspace(root)
    with serve(LearningService(ws), onboarded=False) as server, browser_page() as (page, expect):
        page.add_init_script("""
            window.introductions = 0;
            const show = HTMLDialogElement.prototype.showModal;
            HTMLDialogElement.prototype.showModal = function () {
                if (this.id === 'profile-dialog') window.introductions++;
                return show.call(this);
            };
        """)
        page.goto(url(server, "/#/unit/ml_01b_training"), wait_until="networkidle")
        dialog = page.locator("#profile-dialog")
        if not with_profile:
            expect(dialog).to_be_visible()
            page.locator("#learner-name").fill("Ирина")
            page.locator("#profile-save").click()
        lesson_ready(page, expect)
        expect(dialog).to_be_hidden()
        expect(page.locator("#learner")).to_have_text("Ирина")
        assert page.evaluate("window.introductions") == (0 if with_profile else 1)
        page.reload(wait_until="networkidle")
        lesson_ready(page, expect)
        assert page.evaluate("window.introductions") == 0


def test_st1_replay_returns_to_uncommitted_transfer(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]))
    ws = LearningWorkspace(tmp_path)
    ident = "st_01_workspace"
    path = ws.create_project(ident, "operator") / "README.md"
    original = path.read_bytes()
    with serve(LearningService(ws)) as server, browser_page({"width": 390, "height": 850}) as (page, expect):
        page.goto(url(server, "/#/unit/" + ident), wait_until="networkidle")
        page.locator("#part-practice").click()
        stages = page.locator("#practice-stages")
        expect(stages).to_contain_text("после задания 1")
        page.locator("#btn-check").click()
        passed = stages.get_by_role("button", name="Задание 1 · зачтено")
        expect(passed).to_be_enabled(timeout=60000)
        editor = page.locator("#editor")
        main = editor.input_value().replace("REPLACE_ME", "raw_data", 1)
        editor.fill(main)
        editor.evaluate("e => e.setSelectionRange(10, 15)")
        passed.click()
        dlg = page.locator("#stage-dialog")
        expect(dlg).to_be_visible()
        dlg.get_by_text("Повторить в копии").click()
        expect(dlg.get_by_text("Поэкспериментировать", exact=True)).to_be_enabled()
        dlg.get_by_text("Решить заново", exact=True).click()
        expect(stages).to_contain_text("без изменения зачёта")
        expect(editor).to_be_editable()
        expect(editor).not_to_have_value(main)
        editor.fill("Копия")
        stages.get_by_text("К черновику").click()
        expect(editor).to_have_value(main)
        expect(passed).to_be_enabled()
        expect(editor).to_be_editable()
        expect(editor).to_be_focused()
        assert editor.evaluate("e => [e.selectionStart, e.selectionEnd]") == [10, 15]
        assert path.read_bytes() == original
        page.reload(wait_until="networkidle")
        page.locator("#part-practice").click()
        expect(editor).to_have_value(main)
        passed.click()
        dlg.get_by_text("Продолжить повтор").click()
        expect(editor).to_have_value("Копия")
        page.locator("#btn-check").click()
        expect(page.locator("#job-state")).to_contain_text("Проверка пройдена", timeout=60000)
        expect(stages).to_contain_text("Задание 1")
        stages.get_by_text("К черновику").click()
        expect(editor).to_have_value(main)
        assert path.read_bytes() == original
        assert set(ws.unit_view(ident, "operator")["requirements"]["earned"]) == {"practice"}
        page.locator("#btn-save").click()
        expect(editor).to_be_editable()
        expect(page.locator("#btn-save")).to_be_disabled()
        passed.click()
        expect(dlg).to_be_visible()
        expect(dlg.get_by_text("Продолжить повтор")).to_be_enabled()


@pytest.mark.parametrize("width", (360, 768, 1366))
def test_self_check_rows_and_separate_marks_on_return(tmp_path, width):
    ws = LearningWorkspace(tmp_path)
    ident = "st_01_workspace"
    quiz = ws.checks[ws.units[ident]["self_check"]]
    with serve(LearningService(ws)) as server, browser_page({"width": width, "height": 880}) as (page, expect):
        page.goto(url(server, "/#/unit/" + ident), wait_until="networkidle")
        tests = page.locator("#self-check-questions fieldset")
        for index, question in enumerate(quiz["questions"]):
            answer = next(option["id"] for option in question["options"] if option["id"] != question["correct"])
            tests.nth(index).locator('input[value="' + answer + '"]').check()
        page.locator("#btn-self-check").click()
        rows = page.locator("#self-check-result .quiz-link-row")
        expect(rows).to_have_count(len(quiz["questions"]))
        assert rows.evaluate_all("""rows => rows.every((r,i) => !i ||
               r.getBoundingClientRect().top >= rows[i-1].getBoundingClientRect().bottom)""")
        rows.nth(1).locator("button").click()
        expect(tests.nth(1).locator("input:checked")).to_be_focused()
        expect(tests.locator("input:checked")).to_have_count(len(quiz["questions"]))
        meta = page.locator('#units [data-id="st_01_workspace"] .meta')
        expect(meta).to_contain_text("Теория — 0 из 5")
        expect(meta).to_contain_text("Практика — не завершена")
        page.locator("#to-practice").click()
        expect(page.locator("#theory")).to_be_hidden()
        expect(page.locator("#assignment")).to_be_visible()
        assert "REPLACE_ME" in page.locator("#assignment").inner_text()
        assert "REPLACE_ME" not in page.locator("#markdown").inner_text()
        page.locator("#jump-work").click()
        expect(page.locator("#editor")).to_be_focused()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#part-theory").click()
        expect(rows).to_have_count(len(quiz["questions"]))
        assert not ws.unit_view(ident, "operator")["mastered"]
