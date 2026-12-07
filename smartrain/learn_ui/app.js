(() => {
  const token = document.querySelector('meta[name="st-token"]').content;
  const unitsEl = document.getElementById("units");
  const titleEl = document.getElementById("unit-title");
  const introEl = document.getElementById("unit-intro");
  const mdEl = document.getElementById("markdown");
  const assignmentEl = document.getElementById("assignment");
  const editor = document.getElementById("editor");
  const feedback = document.getElementById("feedback");
  const logEl = document.getElementById("log");
  const trackEl = document.getElementById("track");
  const progressCount = document.getElementById("progress-count");

  let currentId = null;
  let codeMeta = { sha256: "", editable: false, path: "" };

  async function api(path, opts = {}) {
    const headers = Object.assign({ "X-ST-Token": token }, opts.headers || {});
    if (opts.body) headers["Content-Type"] = "application/json";
    const res = await fetch(path, Object.assign({}, opts, { headers }));
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || res.statusText);
    return data;
  }

  function setFeedback(text, isError) {
    feedback.textContent = text || "";
    feedback.className = "feedback" + (isError ? " error" : "");
  }

  async function refreshCatalog() {
    const track = trackEl.value;
    const data = await api(`/api/catalog?track=${encodeURIComponent(track)}`);
    const progress = await api("/api/progress");
    const mastered = new Set(progress.mastered || []);
    const completed = new Set(progress.completed || []);
    progressCount.textContent = `${mastered.size} / ${data.units.length}`;
    unitsEl.innerHTML = "";
    data.units.forEach((unit) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.id = unit.id;
      if (unit.id === currentId) btn.classList.add("active");
      const state = mastered.has(unit.id) ? "mastered" : completed.has(unit.id) ? "completed" : "";
      btn.innerHTML = `<strong>${unit.title}</strong><span class="meta">${unit.id} ${state}</span>`;
      btn.addEventListener("click", () => openUnit(unit.id));
      unitsEl.appendChild(btn);
    });
  }

  async function openUnit(id) {
    currentId = id;
    const track = trackEl.value;
    await api("/api/open", { method: "POST", body: JSON.stringify({ id, track }) });
    const unit = await api(`/api/unit?id=${encodeURIComponent(id)}&track=${encodeURIComponent(track)}`);
    titleEl.textContent = unit.title;
    introEl.textContent = unit.intro || "";
    mdEl.textContent = unit.markdown || "";
    assignmentEl.textContent = unit.assignment || unit.transfer_prompt || "";
    codeMeta = await api(`/api/code?id=${encodeURIComponent(id)}&track=${encodeURIComponent(track)}`);
    editor.value = codeMeta.content || "";
    editor.readOnly = !codeMeta.editable;
    setFeedback(unit.in_transfer ? "Режим transfer" : "Режим practice");
    await refreshCatalog();
  }

  async function saveCode() {
    if (!currentId || !codeMeta.editable) return;
    codeMeta = await api("/api/code/save", {
      method: "POST",
      body: JSON.stringify({
        id: currentId,
        track: trackEl.value,
        content: editor.value,
        sha256: codeMeta.sha256,
      }),
    });
    setFeedback("Сохранено");
  }

  async function runCheck() {
    if (!currentId) return;
    setFeedback("Проверка…");
    const result = await api("/api/check", {
      method: "POST",
      body: JSON.stringify({ id: currentId, track: trackEl.value }),
    });
    setFeedback(
      result.ok || result.skipped
        ? (result.success || result.detail || "OK")
        : (result.detail || "FAIL"),
      !(result.ok || result.skipped)
    );
    logEl.textContent = (result.stdout_tail || "") + "\n" + (result.stderr_tail || "");
    await refreshCatalog();
  }

  async function runScript() {
    if (!currentId) return;
    if (codeMeta.editable) await saveCode();
    await api("/api/run", { method: "POST", body: JSON.stringify({ id: currentId, track: trackEl.value }) });
    pollLog();
  }

  let pollTimer = null;
  async function pollLog() {
    if (pollTimer) clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      const st = await api("/api/run/status");
      logEl.textContent = st.log || "";
      if (!st.running) {
        clearInterval(pollTimer);
        setFeedback(st.outcome === "success" ? "Запуск завершён" : `Итог: ${st.outcome}`);
      }
    }, 800);
  }

  document.getElementById("btn-open").addEventListener("click", () => currentId && openUnit(currentId));
  document.getElementById("btn-save").addEventListener("click", () => saveCode().catch((e) => setFeedback(e.message, true)));
  document.getElementById("btn-check").addEventListener("click", () => runCheck().catch((e) => setFeedback(e.message, true)));
  document.getElementById("btn-run").addEventListener("click", () => runScript().catch((e) => setFeedback(e.message, true)));
  document.getElementById("btn-stop").addEventListener("click", () => api("/api/stop", { method: "POST", body: "{}" }));
  document.getElementById("btn-hint").addEventListener("click", async () => {
    const data = await api("/api/hint", { method: "POST", body: JSON.stringify({ id: currentId }) });
    setFeedback(data.hint || "Подсказок больше нет");
  });
  trackEl.addEventListener("change", async () => {
    await api("/api/track", { method: "POST", body: JSON.stringify({ track: trackEl.value }) });
    await refreshCatalog();
  });

  refreshCatalog().catch((e) => setFeedback(e.message, true));
})();
