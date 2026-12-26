(() => {
"use strict";

// Safe Markdown renderer for Learn lessons. It builds DOM nodes directly and never uses innerHTML.
// Supported: headings with anchors, paragraphs, nested lists, tables, fenced code with highlighting,
// images and galleries from illustrations/, blockquotes, callouts (> [!TIP] …), collapsible blocks
// (::: details Title … :::) and glossary terms ([[id]] / [[id|text]]).

  const CALLOUTS = {
    ACTION: { css: "tip", label: "Ваш ход" },
    NOTE: { css: "note", label: "Важно" },
    TIP: { css: "tip", label: "Совет" },
    WARNING: { css: "warning", label: "Внимание" },
    EXAMPLE: { css: "example", label: "Пример" },
    MISTAKE: { css: "mistake", label: "Типичная ошибка" },
  };
  const IMAGE_LINE = /^!\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)\s*$/;
  const LIST_ITEM = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/;
  const TABLE_SEPARATOR = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$/;

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function slugify(text, used) {
    const base = String(text).toLowerCase().replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-+|-+$/g, "") || "section";
    let slug = `lesson-${base}`, n = 2;
    while (used.has(slug)) slug = `lesson-${base}-${n++}`;
    used.add(slug); return slug;
  }

  function assetUrl(relative) {
    const parts = String(relative).replace(/\\/g, "/").split("/");
    if (parts.some((part) => !part || part === "." || part === "..") || parts[0] !== "illustrations") return null;
    if (!/\.(svg|png|jpe?g|webp)$/i.test(parts[parts.length - 1])) return null;
    return `/course-assets/${parts.map(encodeURIComponent).join("/")}`;
  }

  // ---------------------------------------------------------------- code highlighting
  const LANGUAGES = {
    python: [
      ["com", /#[^\n]*/y],
      ["str", /(?:[rRbBfF]{0,2})(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')/y],
      ["kw", /\b(?:def|class|return|import|from|as|if|elif|else|for|while|in|not|and|or|is|None|True|False|with|try|except|finally|raise|lambda|yield|pass|break|continue|global|assert)\b/y],
      ["fn", /\b[A-Za-z_]\w*(?=\()/y],
      ["num", /\b\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\b/y],
    ],
    yaml: [
      ["com", /#[^\n]*/y],
      ["key", /^[ \t]*-?[ \t]*[\w./-]+(?=\s*:)/my],
      ["str", /"(?:\\.|[^"\\\n])*"|'[^'\n]*'/y],
      ["num", /\b\d+(?:\.\d+)?\b/y],
    ],
    bash: [
      ["com", /#[^\n]*/y],
      ["str", /"(?:\\.|[^"\\\n])*"|'[^'\n]*'/y],
      ["kw", /\b(?:smartrain|python|python3|pip|yolo)\b/y],
      ["flag", /(?<=\s)--?[\w-]+/y],
    ],
  };
  LANGUAGES.py = LANGUAGES.python; LANGUAGES.yml = LANGUAGES.yaml;
  LANGUAGES.sh = LANGUAGES.bash; LANGUAGES.shell = LANGUAGES.bash; LANGUAGES.text = LANGUAGES.bash;
  LANGUAGES.powershell = LANGUAGES.bash; LANGUAGES.console = LANGUAGES.bash;

  function highlightInto(target, code, language) {
    target.replaceChildren();
    const rules = LANGUAGES[String(language || "").toLowerCase()];
    if (!rules) { target.textContent = code; return; }
    let index = 0, plain = "";
    const flush = () => { if (plain) { target.append(document.createTextNode(plain)); plain = ""; } };
    while (index < code.length) {
      let matched = null;
      for (const [kind, pattern] of rules) {
        pattern.lastIndex = index;
        const match = pattern.exec(code);
        if (match && match.index === index && match[0].length) { matched = [kind, match[0]]; break; }
      }
      if (matched) {
        flush(); target.append(el("span", `tok-${matched[0]}`, matched[1])); index += matched[1].length;
      } else {
        // Skip a whole identifier so keyword rules only match at word starts.
        const word = /^[\p{L}\p{N}_]+/u.exec(code.slice(index, index + 64));
        const step = word ? word[0].length : 1;
        plain += code.slice(index, index + step); index += step;
      }
    }
    flush();
  }

  // ---------------------------------------------------------------- inline markup
  function appendInline(parent, source, ctx) {
    const pattern = /\[\[([a-z0-9_]+)(?:\|([^\]]+))?\]\]|`([^`]+)`|\*\*([^*]+)\*\*|\*([^*\s][^*]*)\*|\[([^\]]+)\]\(([^)\s]+)\)/g;
    let offset = 0, match;
    const text = String(source);
    while ((match = pattern.exec(text)) !== null) {
      if (match.index > offset) parent.append(document.createTextNode(text.slice(offset, match.index)));
      if (match[1]) parent.append(glossaryTerm(match[1], match[2], ctx));
      else if (match[3]) parent.append(el("code", "", match[3]));
      else if (match[4]) { const node = el("strong"); appendInline(node, match[4], ctx); parent.append(node); }
      else if (match[5]) { const node = el("em"); appendInline(node, match[5], ctx); parent.append(node); }
      else if (match[6]) parent.append(link(match[6], match[7], ctx));
      offset = pattern.lastIndex;
    }
    if (offset < text.length) parent.append(document.createTextNode(text.slice(offset)));
  }

  function link(label, href, ctx) {
    const node = el("a");
    appendInline(node, label, ctx);
    const target = href.trim();
    if (/^(https?:\/\/|mailto:)/i.test(target)) {
      node.href = target;
      if (/^https?:\/\//i.test(target)) { node.target = "_blank"; node.rel = "noopener noreferrer"; }
    } else if (target === "ult_03_val.md" && ctx.showValidation) {
      node.href = "#/unit/ult_03_val";
      node.addEventListener("click", event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        ctx.showValidation();
      });
    } else if (target.startsWith("#")) {
      node.href = target;
      node.addEventListener("click", (event) => {
        const heading = ctx.headingsByText.get(target.slice(1).toLowerCase()) || document.getElementById(target.slice(1));
        if (heading) { event.preventDefault(); heading.scrollIntoView({ block: "start", behavior: "smooth" }); }
      });
    }
    return node;
  }

  function glossaryTerm(id, label, ctx) {
    const entry = (ctx.glossary || {})[id];
    const term = el("span", "term", label || (entry && entry.term) || id);
    if (!entry) return term;
    term.tabIndex = 0;
    const tipId = `term-${id}-${++ctx.termCounter}`;
    const tip = el("span", "term-tip", "");
    tip.id = tipId; tip.setAttribute("role", "tooltip");
    tip.append(el("strong", "", entry.term), document.createTextNode(` — ${entry.definition}`));
    term.setAttribute("aria-describedby", tipId);
    // Escape the clipping region of horizontally scrollable tables.
    const native = typeof tip.showPopover === "function";
    if (native) tip.popover = "manual";
    let events;
    function hide() {
      if (!events) return;
      events.abort();
      events = null;
      if (native && tip.matches(":popover-open")) tip.hidePopover();
      tip.classList.remove("is-open");
      if (!native) tip.remove();
    }
    function show() {
      if (events) return;
      events = new AbortController();
      const { signal } = events;
      if (native) tip.showPopover();
      else document.body.append(tip);
      tip.classList.add("is-open");
      function position() {
        const r = term.getBoundingClientRect();
        if (!term.isConnected || r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) { hide(); return; }
        const left = Math.min(r.left, document.documentElement.clientWidth - tip.offsetWidth - 10);
        tip.style.left = Math.max(10, left) + "px";
        const top = r.bottom + tip.offsetHeight + 10 <= innerHeight ? r.bottom + 5 : r.top - tip.offsetHeight - 5;
        tip.style.top = Math.max(5, top) + "px";
      }
      position();
      window.addEventListener("resize", position, { signal });
      window.addEventListener("scroll", e => { if (e.target !== tip) position(); }, { signal, capture: true });
      document.addEventListener("keydown", e => { if (e.key === "Escape") hide(); }, { signal });
    }
    term.addEventListener("focus", show);
    term.addEventListener("blur", hide);
    term.addEventListener("mouseenter", show);
    term.addEventListener("mouseleave", () => { if (!term.matches(":focus")) hide(); });
    term.addEventListener("click", show);
    term.append(tip);
    return term;
  }

  // ---------------------------------------------------------------- block parser
  function isBlockStart(line) {
    return /^#{1,4}\s+/.test(line) || /^```/.test(line) || LIST_ITEM.test(line) || IMAGE_LINE.test(line)
      || /^>/.test(line) || /^:::/.test(line) || /^\s*\|/.test(line);
  }

  function parseBlocks(lines, target, ctx) {
    let index = 0;
    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) { index += 1; continue; }

      const fence = line.match(/^```\s*([\w+-]*)/);
      if (fence) {
        index += 1; const content = [];
        while (index < lines.length && !/^```\s*$/.test(lines[index])) content.push(lines[index++]);
        if (index < lines.length) index += 1;
        const pre = el("pre", "code-block"), code = el("code");
        if (fence[1]) { code.dataset.language = fence[1]; pre.dataset.language = fence[1]; }
        highlightInto(code, content.join("\n"), fence[1]);
        pre.append(code); target.append(pre); continue;
      }

      const details = line.match(/^:::\s*details\s+(.+?)\s*$/);
      if (details) {
        index += 1; const inner = []; let depth = 1;
        while (index < lines.length) {
          if (/^:::\s*details\s+/.test(lines[index])) depth += 1;
          else if (/^:::\s*$/.test(lines[index]) && --depth === 0) break;
          inner.push(lines[index++]);
        }
        index += 1;
        const box = el("details", "more"), summary = el("summary");
        appendInline(summary, details[1], ctx); box.append(summary);
        const body = el("div", "more-body"); parseBlocks(inner, body, ctx); box.append(body);
        target.append(box); continue;
      }
      if (/^:::\s*$/.test(line)) { index += 1; continue; }

      const heading = line.match(/^(#{1,4})\s+(.+)$/);
      if (heading) {
        const level = heading[1].length, node = el(`h${level}`);
        appendInline(node, heading[2], ctx);
        if (level >= 2) {
          node.id = slugify(heading[2], ctx.usedIds); node.tabIndex = -1;
          ctx.headingsByText.set(heading[2].toLowerCase(), node);
          if (level === 2) ctx.toc.push({ id: node.id, text: node.textContent });
        }
        target.append(node); index += 1; continue;
      }

      if (/^>/.test(line)) {
        const inner = [];
        while (index < lines.length && /^>/.test(lines[index])) inner.push(lines[index++].replace(/^>\s?/, ""));
        const callout = (inner[0] || "").match(/^\[!(ACTION|NOTE|TIP|WARNING|EXAMPLE|MISTAKE)\]\s*(.*)$/);
        if (callout) {
          const kind = CALLOUTS[callout[1]];
          const box = el("aside", `callout callout-${kind.css}`);
          box.setAttribute("role", "note");
          const title = el("p", "callout-title");
          title.append(el("span", "callout-label", kind.label));
          const action = callout[1] === "ACTION" && callout[2].match(/^(editor|quiz|files|images|metrics|output|check) (.+)$/);
          if (action) callout[2] = action[2];
          if (callout[2]) { title.append(document.createTextNode(" ")); appendInline(title, callout[2], ctx); }
          box.append(title); parseBlocks(inner.slice(1), box, ctx);
          if (action) {
            const labels = { editor: "К редактору", quiz: "К вопросам", files: "К файлам", images: "К изображениям", metrics: "К метрикам", output: "К выводу", check: "К проверке" };
            const button = el("button", "secondary", labels[action[1]]);
            button.type = "button"; button.dataset.lessonAction = action[1];
            box.append(button);
          }
          target.append(box);
        } else {
          const quote = el("blockquote"); parseBlocks(inner, quote, ctx); target.append(quote);
        }
        continue;
      }

      if (/^\s*\|/.test(line) && index + 1 < lines.length && TABLE_SEPARATOR.test(lines[index + 1])) {
        const rows = [line]; index += 2;
        while (index < lines.length && /^\s*\|/.test(lines[index])) rows.push(lines[index++]);
        target.append(table(rows, ctx)); continue;
      }

      if (IMAGE_LINE.test(line)) {
        const images = [];
        while (index < lines.length && IMAGE_LINE.test(lines[index])) images.push(lines[index++].match(IMAGE_LINE));
        if (images.length === 1) {
          target.append(figure(images[0]));
          if (images[0][2].endsWith("/convolution_filter.svg")) target.append(convolution());
          if (ctx.predictAttempt && images[0][2].endsWith("/conf_thresholds.svg")) {
            target.append(predictionForecast(ctx.predictAttempt));
          }
        }
        else { const gallery = el("div", "gallery"); images.forEach((image) => gallery.append(figure(image))); target.append(gallery); }
        continue;
      }

      if (LIST_ITEM.test(line)) { index = parseList(lines, index, target, ctx); continue; }

      const p = el("p"), block = [];
      while (index < lines.length && lines[index].trim() && !isBlockStart(lines[index])) block.push(lines[index++].trim());
      if (!block.length) block.push(lines[index++]);
      appendInline(p, block.join(" "), ctx); target.append(p);
    }
  }

  function parseList(lines, start, target, ctx) {
    const first = lines[start].match(LIST_ITEM);
    const indent = first[1].length, ordered = /^\d/.test(first[2]);
    const list = el(ordered ? "ol" : "ul");
    if (ordered) { const n = parseInt(first[2], 10); if (n > 1) list.start = n; }
    let index = start;
    while (index < lines.length) {
      const item = lines[index].match(LIST_ITEM);
      if (!item || item[1].length !== indent || /^\d/.test(item[2]) !== ordered) break;
      const li = el("li"), text = [item[3]]; index += 1;
      // Continuation lines belong to the item; deeper list items become a nested list.
      while (index < lines.length && lines[index].trim()) {
        const next = lines[index].match(LIST_ITEM);
        if (next && next[1].length <= indent) break;
        if (next) break;
        if (!/^\s+/.test(lines[index])) break;
        text.push(lines[index].trim()); index += 1;
      }
      appendInline(li, text.join(" "), ctx);
      while (index < lines.length) {
        const nested = lines[index].match(LIST_ITEM);
        if (nested && nested[1].length > indent) { index = parseList(lines, index, li, ctx); continue; }
        break;
      }
      list.append(li);
      // Allow one blank line between items of a loose list.
      if (index < lines.length - 1 && !lines[index].trim()) {
        const following = lines[index + 1].match(LIST_ITEM);
        if (following && following[1].length === indent && /^\d/.test(following[2]) === ordered) index += 1;
      }
    }
    target.append(list);
    return index;
  }

  function splitRow(line) {
    let row = line.trim();
    if (row.startsWith("|")) row = row.slice(1);
    if (row.endsWith("|") && !row.endsWith("\\|")) row = row.slice(0, -1);
    const cells = []; let current = "", inCode = false;
    for (let i = 0; i < row.length; i += 1) {
      const ch = row[i];
      if (ch === "`") inCode = !inCode;
      if (ch === "\\" && row[i + 1] === "|") { current += "|"; i += 1; continue; }
      if (!inCode && row.startsWith("[[", i)) {
        const end = row.indexOf("]]", i + 2);
        if (end > i) { current += row.slice(i, end + 2).replace("\\|", "|"); i = end + 1; continue; }
      }
      if (ch === "|" && !inCode) { cells.push(current.trim()); current = ""; continue; }
      current += ch;
    }
    cells.push(current.trim());
    return cells;
  }

  function table(rows, ctx) {
    const wrap = el("div", "table-wrap"), node = el("table");
    const header = splitRow(rows[0]);
    const thead = el("thead"), tr = el("tr");
    header.forEach((cell) => { const th = el("th"); th.scope = "col"; appendInline(th, cell, ctx); tr.append(th); });
    thead.append(tr); node.append(thead);
    const tbody = el("tbody");
    rows.slice(1).forEach((row) => {
      const cells = splitRow(row), line = el("tr");
      header.forEach((_, i) => { const td = el("td"); appendInline(td, cells[i] || "", ctx); line.append(td); });
      tbody.append(line);
    });
    node.append(tbody); wrap.append(node); wrap.tabIndex = 0;
    wrap.setAttribute("role", "region"); wrap.setAttribute("aria-label", `Таблица: ${header.join(", ")}`);
    return wrap;
  }

  function convolution() {
    const box = el("section", "conv-widget");
    box.setAttribute("aria-label", "Пошаговая свёртка");
    const table = el("table"), body = el("tbody"), cells = [];
    const controls = el("div", "actions"), output = el("p", "conv-result");
    output.setAttribute("aria-live", "polite");
    let step = 0;
    for (let r = 0; r < 5; r++) {
      const row = el("tr");
      for (let c = 0; c < 5; c++) {
        const cell = el("td", "", String(c < 3 ? 30 : 200));
        cells.push(cell); row.append(cell);
      }
      body.append(row);
    }
    const result = el("div", "conv-grid"), grid = [];
    for (let i=0; i<9; i++) {
      const cell = el("span", "", "·");
      grid.push(cell); result.append(cell);
    }
    function draw() {
      const x = step % 3, y = Math.floor(step / 3);
      cells.forEach((cell, i) => {
        const dx = i % 5 - x, dy = Math.floor(i / 5) - y;
        const active = dx >= 0 && dx < 3 && dy >= 0 && dy < 3;
        cell.classList.toggle("conv-active", active);
        const value = i % 5 < 3 ? 30 : 200;
        cell.textContent = active ? value + "×" + (dx-1)*(dy===1 ? 2 : 1) : String(value);
      });
      grid.forEach((cell, i) => {
        cell.classList.toggle("conv-active", i === step);
        cell.textContent = i > step ? "·" : String(i % 3 === 0 ? 0 : 680);
      });
      output.textContent = "Шаг " + (step + 1) + " из 9. Строка " + (y + 1) + ", столбец " + (x + 1) +
        (x === 0 ? ". Яркость одинаковая. Сумма 0 + 0 + 0 = 0." : ". Справа светлее. Сумма 170 + 340 + 170 = 680.");
      prev.disabled = step === 0;
      next.disabled = step === 8;
    }
    function control(text, target) {
      const b = el("button", "secondary", text);
      b.type = "button";
      b.onclick = () => { step = target(); draw(); };
      controls.append(b); return b;
    }
    const prev = control("Назад", () => step - 1), next = control("Следующий шаг", () => step + 1);
    control("Сначала", () => 0);
    table.append(body);
    box.append(el("h4", "", "Перемещайте фильтр по изображению"), table, el("p", "", "Карта откликов"), result, output, controls);
    draw();
    return box;
  }

  function figure(match) {
    const [, alt, path, caption] = match;
    const node = el("figure"), img = el("img"), src = assetUrl(path);
    img.alt = alt || "Иллюстрация к уроку"; img.loading = "lazy"; img.decoding = "async";
    if (src) img.src = src;
    node.append(img);
    const text = caption || alt;
    if (text) node.append(el("figcaption", "", text));
    if (src) {
      img.tabIndex = 0; img.title = "Открыть крупно";
      const open = () => openLightbox(src, img.alt, text);
      img.addEventListener("click", open);
      img.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); } });
    }
    return node;
  }

  function openLightbox(src, alt, caption) {
    const dialog = el("dialog", "lightbox");
    dialog.setAttribute("aria-label", caption || alt);
    const img = el("img"); img.src = src; img.alt = alt;
    const close = el("button", "secondary lightbox-close", "Закрыть");
    close.type = "button"; close.addEventListener("click", () => dialog.close());
    dialog.append(img);
    if (caption) dialog.append(el("p", "lightbox-caption", caption));
    dialog.append(close);
    dialog.addEventListener("close", () => dialog.remove());
    dialog.addEventListener("click", (event) => { if (event.target === dialog) dialog.close(); });
    document.body.append(dialog); dialog.showModal(); close.focus();
  }

  // Voluntary forecasts live only in this tab, independently from grades. A job
  // keeps the choice made before launch, even if a later forecast changes.
  const predictions = new Map(), runs = new Map();
  const optionsByChange = { "1": "Больше", "0": "Столько же", "-1": "Меньше" };

  function predictionForecast(attempt) {
    const box = el("fieldset", "callout callout-example");
    box.dataset.forecast = attempt;
    box.append(el("legend", "callout-title", "Ваш прогноз для всех кадров при снижении conf с 0,25 до 0,01"));
    const controls = el("div", "actions"), note = el("p", "muted");
    note.setAttribute("role", "status");
    const update = () => {
      const choice = predictions.get(attempt);
      for (const input of controls.querySelectorAll("input")) input.checked = input.value === choice;
      note.textContent = choice === undefined
        ? "По желанию. Прогноз не влияет на зачёт."
        : "Прогноз сохранён в этой вкладке. После запуска откройте «Изображения» и сравните с результатом.";
    };
    for (const change of ["1", "0", "-1"]) {
      const label = el("label"), input = el("input");
      input.type = "radio";
      input.name = "prediction-forecast";
      input.value = change;
      input.addEventListener("change", () => { predictions.set(attempt, change); update(); });
      label.append(input, document.createTextNode(" " + optionsByChange[change]));
      controls.append(label);
    }
    const clear = el("button", "secondary", "Снять выбор");
    clear.type = "button";
    clear.addEventListener("click", () => { predictions.delete(attempt); update(); });
    controls.append(clear);
    box.append(controls, note);
    update();
    return box;
  }

  function currentForecast(target) {
    const attempt = target.querySelector("[data-forecast]")?.dataset.forecast;
    const choice = predictions.get(attempt);
    return choice === undefined ? null : {attempt, choice};
  }

  function recordForecast(jobId, forecast) {
    runs.set(jobId, forecast);
  }

  function forecastReview(jobId, attempt, delta) {
    const forecast = runs.get(jobId);
    if (!forecast || forecast.attempt !== attempt) return "";
    return "Ваш прогноз — «" + optionsByChange[forecast.choice] + "». " +
      (Number(forecast.choice) === Math.sign(delta) ? "Прогноз совпал. " : "Прогноз не совпал. ");
  }

  function renderMarkdown(target, markdown, options = {}) {
    const ctx = { glossary: options.glossary || {}, usedIds: new Set(), toc: [], headingsByText: new Map(),
      termCounter: 0, predictAttempt: options.predictAttempt, showValidation: options.showValidation };
    target.replaceChildren();
    parseBlocks(String(markdown || "").split(/\r?\n/), target, ctx);
    return { toc: ctx.toc };
  }

  function renderToc(target, toc) {
    target.replaceChildren();
    target.hidden = toc.length < 3;
    if (target.hidden) return;
    target.append(el("p", "toc-title", "В этом уроке"));
    const list = el("ol");
    toc.forEach((item) => {
      const li = el("li"), a = el("a", "", item.text); a.href = `#${item.id}`;
      a.addEventListener("click", (event) => {
        event.preventDefault();
        const heading = document.getElementById(item.id);
        if (heading) { heading.scrollIntoView({ block: "start", behavior: "smooth" }); heading.focus({ preventScroll: true }); }
      });
      li.append(a); list.append(li);
    });
    target.append(list);
  }

  window.LearnLesson = { renderMarkdown, renderToc, highlightInto, appendInline, currentForecast,
    recordForecast, forecastReview };
})();
