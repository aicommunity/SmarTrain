"""Both lesson 19 actions must keep the explanation visible after filtering and reopening."""
from __future__ import annotations

import json

import pytest
from test_learn_browser_scenarios import browser_page, lesson_ready, serve, url

from smartrain.services.learn.applied import AUDIT
from smartrain.services.learn.applied_data import exercises
from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn_ui


@pytest.mark.parametrize("kind", ["run", "check"])
def test_real_audit_feedback_history_and_safe_source_link(tmp_path, kind):
    ws = LearningWorkspace(tmp_path)
    errors = []
    with browser_page({"width": 390, "height": 844}) as (page, expect):
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        summary, feedback = page.locator("#job-summary"), page.locator("#job-diagnosis")
        editor = page.locator("#editor")
        with serve(LearningService(ws)) as server:
            page.goto(url(server, "/#/unit/" + AUDIT), wait_until="networkidle")
            lesson_ready(page, expect)
            page.locator("#part-practice").click()
            page.locator("#btn-" + kind).click()
            expect(summary).to_contain_text("split", timeout=25000)
            page.locator("#log-important").check()
            expect(feedback).to_contain_text("по дате")
            expect(feedback).to_contain_text("missing.txt")
            expect(feedback).to_contain_text("format.txt")
            expect(feedback).to_contain_text("duplicate.txt")
            expect(page.locator("#log")).to_contain_text("split")
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1")
            feedback.get_by_role("button", name="К полю split").click()
            expect(editor).to_be_focused()
            assert '"split"' in editor.evaluate("e => e.value.slice(e.selectionStart, e.selectionEnd)")
            task = json.loads(editor.input_value())
            task["split"] = exercises()[2]
            editor.fill(json.dumps(task, ensure_ascii=False, indent=2))
            feedback.get_by_role("button", name="К полю split").click()
            expect(feedback).to_contain_text("сохранённый контекст")
            assert json.loads(editor.input_value()) == task
            page.locator("#btn-" + kind).click()
            expect(summary).to_contain_text("missing.txt", timeout=25000)
            expect(feedback).not_to_contain_text("К полю split")
            expect(feedback).to_contain_text("duplicate.txt")
            page.goto("about:blank")

        reopened = LearningWorkspace(tmp_path)
        with serve(LearningService(reopened)) as server:
            page.goto(url(server, "/#/unit/" + AUDIT), wait_until="networkidle")
            lesson_ready(page, expect)
            page.locator("#part-practice").click()
            expect(summary).to_contain_text("missing.txt")
            expect(feedback).to_contain_text("duplicate.txt")
            path = reopened.project_dir(AUDIT) / "duplicate.txt"
            path.write_bytes(b"")
            feedback.get_by_role("button", name="К строке 2", exact=True).click()
            expect(feedback).to_contain_text("сохранённый контекст")
            expect(page.locator("#file-select")).not_to_have_value("duplicate.txt")
            assert not errors
