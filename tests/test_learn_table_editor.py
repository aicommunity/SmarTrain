"""Verify table geometry and actual edit offsets in both supported browser engines."""
from __future__ import annotations

import pytest
from test_learn_browser_scenarios import lesson_ready, serve, url

from smartrain.services.learn.http_service import LearningService
from smartrain.services.learn.workspace import LearningWorkspace

pytestmark = pytest.mark.learn_ui


def settle(page):
    page.evaluate("() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")


def center(node):
    node.evaluate("e => e.scrollIntoView({block:'center', inline:'center', behavior:'instant'})")


def check_term(page, key, label, title):
    term = page.locator('#markdown td .term[aria-describedby^="term-' + key + '-"]').first
    center(term)
    settle(page)
    row = term.locator("xpath=ancestor::tr")
    cells = row.evaluate("""e => Array.from(e.children, cell => {
       const copy = cell.cloneNode(true);
       copy.querySelectorAll('.term-tip').forEach(t => t.remove());
       return copy.textContent;
    })""")
    assert len(cells) == 3 and not any("[[" in cell or "]]" in cell for cell in cells)
    if key == "weights":
        assert "yolo11n.pt" in cells[0] and "весов" in cells[1] and "автомобиль" in cells[2]
    assert term.evaluate("e => e.firstChild.nodeValue") == label
    tip = term.locator(".term-tip")
    assert title in tip.locator("strong").text_content()
    geometry = "e => Array.from(e.children, c => [c.offsetWidth,c.offsetHeight,c.offsetTop])"
    before = row.evaluate(geometry)
    for mode in ("hover", "focus", "tap"):
        if mode == "focus":
            page.mouse.move(1, 1)
            term.focus()
        elif mode == "tap":
            term.blur()
            term.tap()
        else:
            term.hover()
        tip.wait_for(state="visible")
        assert tip.evaluate("""e => {
          const r=e.getBoundingClientRect();
          return r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight &&
            e.contains(document.elementFromPoint(r.left + r.width/2, r.top + r.height/2));
        }""")
        assert row.evaluate(geometry) == before
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
        if mode == "tap":
            page.touchscreen.tap(6, 8)
        else:
            page.keyboard.press("Escape")
        tip.wait_for(state="hidden")


def check_multiple_terms(page):
    cells = page.evaluate(r"""() => {
        const node = document.createElement('section');
        const glossary = {weights:{term:'Веса',definition:'Параметры'},confidence:{term:'Уверенность',definition:'Оценка'}};
        LearnLesson.renderMarkdown(node, '| a | b | c |\n| --- | --- | --- |\n' +
           '| один | [[weights|весов]] и [[confidence\\|уверенности]] | три |', {glossary});
        node.querySelectorAll('.term-tip').forEach(t=>t.remove());
        return Array.from(node.querySelectorAll('td'), td=>td.textContent);
    }""")
    assert cells == ["один", "весов и уверенности", "три"]


def click_visible_glyph(page, editor, target, row):
    """Measure the highlighted glyph, then click the native textarea at that exact point."""
    center(editor)
    editor.evaluate("""(e, row) => {
        e.scrollTop=row * parseFloat(getComputedStyle(e).lineHeight) - e.clientHeight / 2;
        e.scrollLeft=0;
    }""", row)
    settle(page)
    measure = """([target,row]) => {
        const layer=document.querySelector('#editor-highlights');
        const e=document.querySelector('#editor'), span=layer.children[row];
        const node=document.createTreeWalker(span, NodeFilter.SHOW_TEXT);
        let text;
        while ((text=node.nextNode()) && !text.data.includes(target)) {}
        const range=document.createRange(), i=text.data.indexOf(target);
        range.setStart(text,i); range.setEnd(text,i+1);
        const r=range.getBoundingClientRect(), box=e.getBoundingClientRect();
        const styles=[e,layer].map(n => {const s=getComputedStyle(n);
            return [s.fontFamily,s.fontSize,s.lineHeight,s.tabSize,s.paddingLeft,s.paddingTop,s.whiteSpace]});
        return {x:r.x+r.width*.2, y:r.y+r.height*.5, styles, sx:e.scrollLeft, sy:e.scrollTop,
          scrollNeeded:r.x - box.x - e.clientWidth / 2, marker:span.classList.contains('target-line')};
    }"""
    editor.evaluate("(e, dx) => {e.scrollLeft=dx}", page.evaluate(measure, [target, row])["scrollNeeded"])
    settle(page)
    point = page.evaluate(measure, [target, row])
    assert point["styles"][0] == point["styles"][1] and editor.get_attribute("wrap") == "off"
    assert point["sx"] > 0 and point["sy"] > 0 and point["marker"]
    expected = editor.input_value().index(target)
    page.mouse.click(point["x"], point["y"])
    assert editor.evaluate("e => [e.selectionStart, e.selectionEnd]") == [expected, expected]


def edit_source(page, editor, ws, lesson, name, target, line, text):
    assert editor.input_value() == text
    click_visible_glyph(page, editor, target, line)
    idx = text.index(target)
    page.keyboard.press("Shift+ArrowRight")
    assert editor.evaluate("e=>e.value.slice(e.selectionStart,e.selectionEnd)") == target[0]
    top = editor.bounding_box()["y"]
    page.keyboard.insert_text("Ж")
    assert editor.input_value() == text[:idx] + "Ж" + text[idx+1:]
    assert abs(editor.bounding_box()["y"] - top) < 1
    page.wait_for_function("() => document.querySelector('#draft-status').textContent.includes('Черновик сохранён')")
    assert abs(editor.bounding_box()["y"] - top) < 1
    page.keyboard.press("Control+z")
    assert editor.input_value() == text
    settle(page)
    assert abs(editor.bounding_box()["y"] - top) < 1
    click_visible_glyph(page, editor, target, line)
    page.keyboard.press("Backspace")
    assert editor.input_value() == text[:idx-1] + text[idx:]
    page.keyboard.press("Delete")
    assert editor.input_value() == text[:idx-1] + text[idx+1:]
    page.keyboard.insert_text("новый\tтекст")
    expected = text[:idx-1] + "новый\tтекст" + text[idx+1:]
    assert editor.input_value() == expected
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1")
    with page.expect_response("**/api/code/save"):
        page.keyboard.press("Control+s")
    assert ws.read_code(lesson, "operator", name)["content"].replace("\r\n", "\n") == expected


@pytest.mark.parametrize("engine", ["chromium", "firefox"])
def test_course_terms_and_scrolled_edits(tmp_path, engine):
    api = pytest.importorskip("playwright.sync_api", reason="install the ui-test extra")
    ws = LearningWorkspace(tmp_path / "learn")
    with serve(LearningService(ws)) as server, api.sync_playwright() as pw:
        try:
            browser = getattr(pw, engine).launch(headless=True, ignore_default_args=["--hide-scrollbars"])
        except api.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(f"Install the Playwright {engine} browser")
            raise
        page = browser.new_page(has_touch=True)
        page.set_default_timeout(45000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        try:
            for lesson, key, label, title in (
                ("ml_01_neural_networks", "confidence", "уверенностью", "Уверенность"),
                ("yolo_01_overview", "weights", "весов", "Веса"),
            ):
                page.goto(url(server, "/#/unit/" + lesson), wait_until="networkidle")
                lesson_ready(page, api.expect)
                for width in (360, 768, 1366):
                    page.set_viewport_size(dict(width=width, height=870))
                    check_term(page, key, label, title)
            check_multiple_terms(page)
            for lesson, name in (("st_01_workspace", "README.md"), ("ult_04_predict", "solution.py")):
                info = ws.read_code(lesson, "operator", name)
                original = info["content"].replace("\r\n", "\n")
                target = "REPLACE_ME" if name == "README.md" else "ЦЕЛЬ"
                if name == "solution.py":
                    original = '# learn-edit:cursor\nresult="ЦЕЛЬ"  # Фрагмент с подсветкой\n' + original
                text = "# начало\n" * 75 + original + "\n# конец" * 24
                text = text.replace(target, "табуляция\t" + "длинная строка " * 11 + target, 1)
                line = text[:text.index(target)].count("\n")
                for width in (360, 768, 1366):
                    page.goto("about:blank")
                    ws.save_code(lesson, text, ws.read_code(lesson, "operator", name)["sha256"], "operator", name)
                    page.set_viewport_size(dict(width=width, height=870))
                    page.goto(url(server, "/#/unit/" + lesson), wait_until="networkidle")
                    lesson_ready(page, api.expect)
                    page.locator("#part-practice").press("Enter")
                    editor = page.locator("#editor")
                    editor.wait_for(state="visible")
                    assert page.locator("#file-select").input_value() == name
                    edit_source(page, editor, ws, lesson, name, target, line, text)
            assert not errors
        finally:
            browser.close()
