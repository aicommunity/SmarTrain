"""Browser scenarios beyond the main smoke path (E7): theme, a stopped service, metric charts, transfer."""
from __future__ import annotations

import contextlib
import threading
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.job_metrics import collect_metric_summaries
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn_ui


@contextlib.contextmanager
def serve(service: LearningService) -> Iterator[ThreadingHTTPServer]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), service.handler())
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
def browser_page(viewport: dict[str, int] | None = None):
    playwright_api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(headless=True)
        except playwright_api.Error as exc:
            pytest.skip(f"Playwright browser is not installed: {exc}")
        try:
            page = browser.new_page(viewport=viewport or {"width": 1280, "height": 900})
            page.set_default_timeout(10000)
            yield page, playwright_api.expect
        finally:
            browser.close()


def url(server: ThreadingHTTPServer, path: str = "/") -> str:
    return f"http://127.0.0.1:{server.server_address[1]}{path}"


def lesson_ready(page, expect, timeout: int = 30000) -> None:
    expect(page.locator("#lesson")).to_have_attribute("aria-busy", "false", timeout=timeout)


def relative_luminance(css_color: str) -> float:
    channels = [int(part) / 255 for part in css_color[css_color.index("(") + 1:css_color.index(")")].split(",")[:3]]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def test_dark_theme_is_applied_readable_and_remembered(tmp_path) -> None:
    service = LearningService(LearningWorkspace(tmp_path / "learn"))
    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/ult_01_dataset"), wait_until="networkidle")
        lesson_ready(page, expect)
        page.locator("#btn-theme").click()
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        expect(page.locator("#btn-theme")).to_have_attribute("aria-pressed", "true")
        expect(page.locator("#btn-theme")).to_have_text("Светлая тема")

        page.reload(wait_until="networkidle")
        lesson_ready(page, expect)
        expect(page.locator("html")).to_have_attribute("data-theme", "dark")
        background = page.evaluate("getComputedStyle(document.body).backgroundColor")
        text = page.evaluate("getComputedStyle(document.querySelector('#unit-title')).color")
        dark, light = sorted((relative_luminance(background), relative_luminance(text)))
        assert relative_luminance(background) < 0.2, background
        assert (light + 0.05) / (dark + 0.05) >= 4.5, (background, text)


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
    workspace.create_project("lab_01_prep", "operator")
    practice = workspace.run_check(unit["task"], device="cpu", track="operator", unit_id="lab_01_prep")
    assert practice["ok"], practice.get("detail")

    with serve(service) as server, browser_page() as (page, expect):
        page.goto(url(server, "/#/unit/lab_01_prep"), wait_until="networkidle")
        lesson_ready(page, expect)
        expect(page.locator("#phase-badge")).to_have_text("Новый вариант")
        expect(page.locator("#file-select")).to_have_value("prep.py")
        editor = page.locator("#editor")
        source = editor.input_value()
        assert 'STRATEGY = "copy"' in source
        # The unchanged practice solution must not pass the transfer.
        page.locator("#btn-check").click()
        expect(page.locator("#phase-badge")).to_have_text("Новый вариант")
        expect(page.locator("#btn-check")).to_be_enabled(timeout=180000)
        expect(page.locator("#feedback")).not_to_be_empty()

        editor.fill(source.replace('STRATEGY = "copy"', 'STRATEGY = "oversample"'))
        page.locator("#btn-check").click()
        expect(page.locator("#phase-badge")).to_have_text("Навык подтверждён", timeout=180000)
    assert workspace.unit_view("lab_01_prep", "operator")["mastered"] is True
    assert Path(workspace.project_dir("lab_01_prep", "operator"), "prep.py").read_text(encoding="utf-8").count(
        'STRATEGY = "oversample"') == 1
