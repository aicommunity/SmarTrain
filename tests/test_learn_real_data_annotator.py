"""Use the standalone file against copies from the actual photographic lesson."""

import json

import pytest

from smartrain.services.learn import applied_data

pytestmark = pytest.mark.learn_ui


@pytest.mark.parametrize("engine", ["chromium", "firefox"])
def test_offline_annotation_through_lesson(tmp_path, engine):
    api = pytest.importorskip("playwright.sync_api")
    applied_data.prepare(tmp_path, "real_01_audit")
    errors, network = [], []
    with api.sync_playwright() as pw:
        try:
            browser = getattr(pw, engine).launch(headless=True)
        except api.Error as exc:
            pytest.skip(f"Install the Playwright browser {engine}: {exc}")
        print(engine, browser.version)
        page = browser.new_page(viewport={"width": 1366, "height": 850})
        page.context.set_offline(True)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("request", lambda r: network.append(r.url) if r.url.startswith(("http:", "https:")) else None)
        page.goto((tmp_path / "annotate.html").as_uri())
        expect = api.expect
        canvas = page.locator("#canvas")
        status = page.locator("#status")
        labels = page.locator("#labels")

        def open_photo(stem):
            page.locator("#photo").set_input_files(tmp_path / "samples" / f"{stem}.jpg")
            expect(page.locator("#filename")).to_contain_text(f"{stem}.jpg")
            expect(canvas).to_be_visible()
            expect(page.locator("#save")).to_be_disabled()

        def save(stem):
            with page.expect_download() as downloaded:
                page.locator("#save").click()
            assert downloaded.value.suggested_filename == stem + ".txt"
            downloaded.value.save_as(tmp_path / f"{stem}.txt")

        open_photo("missing")
        initial = canvas.bounding_box()
        page.locator("#zoom").click()
        assert canvas.bounding_box()["width"] > initial["width"]
        page.locator("#zoom").click()
        page.locator("#classId").fill("0")
        rect = canvas.bounding_box()

        def mark(x, y):
            canvas.click(position={"x": x * rect["width"], "y": y * rect["height"]})

        # Mark the head by its visible corners, deliberately in reverse order.
        mark(0.66, 0.37)
        expect(labels).to_be_disabled()
        canvas.press("Escape")
        expect(labels).to_be_enabled()
        mark(0.66, 0.37)
        mark(0.32, 0.14)
        assert labels.input_value().split()[0] == "0"
        page.locator("#copy").click()
        expect(status).to_contain_text("копир")
        page.get_by_role("button", name="Удалить рамку 1").click()
        expect(page.locator("#save")).to_be_disabled()
        page.locator("#undo").click()
        save("missing")
        open_photo("duplicate")
        labels.fill((tmp_path / "duplicate.txt").read_text())
        page.locator("#apply").click()
        expect(status).to_contain_text("одинаковые")
        page.get_by_role("button", name="Удалить рамку 2").click()
        save("duplicate")
        open_photo("format")
        malformed = (tmp_path / "format.txt").read_text()
        for invalid in [malformed, "1 0.4 0.4 0 0.3", "0 0 0 0.5 0.5", "1 NaN 0.4 0.2 0.2"]:
            labels.fill(invalid)
            page.locator("#apply").click()
            expect(status).to_contain_text("Строка 1")
            expect(page.locator("#save")).to_be_disabled()
        labels.fill(malformed.replace(",", " ", 1))
        page.locator("#apply").click()
        save("format")
        page.set_viewport_size({"width": 390, "height": 760})
        open_photo("empty")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        page.locator("#empty").click()
        save("empty")
        assert (tmp_path / "empty.txt").read_bytes() == b""
        assert not errors and not network
        browser.close()

    task = json.loads((tmp_path / "task.json").read_text())
    task["split"] = applied_data.exercises()[2]
    applied_data.save(tmp_path / "task.json", task)
    assert len(applied_data.audit(tmp_path)) == 4
