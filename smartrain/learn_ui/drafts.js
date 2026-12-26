// Keep recovery separate from the source file. Each queued operation captures
// the open file, never the active lesson at the time its response arrives.
export function createDraftController(api, status) {
  let session = null;
  const message = (s, text) => {
    if (session !== s) return;
    status.hidden = !text;
    status.textContent = text;
  };

  function bind(meta, id, track) {
    session = null;
    status.textContent = "";
    status.hidden = true;
    if (!meta?.editable || !meta.editor_token) return;
    session = {
      meta, id, track, timer: null, request: null, next: null, failed: null, error: null,
      stored: Boolean(meta.draft),
    };
    if (meta.draft) {
      message(session, "Черновик восстановлен. Файл в папке попытки пока не изменён.");
    }
  }

  async function send(s) {
    if (s.request) return s.request;
    if (!s.next) return;
    const change = s.next;
    s.next = null;
    const body = JSON.stringify({
      id: s.id, track: s.track, path: s.meta.relative_path, editor_token: s.meta.editor_token,
      expected_sha256: s.meta.sha256, ...change,
    });
    // Browser keepalive requests have a shared 64 KiB limit.
    s.request = api("/api/code/draft", {
      method: "POST", body, keepalive: new Blob([body]).size < 60000,
    }).then(result => {
      s.meta.editor_token = result.editor_token;
      s.error = null;
      s.failed = null;
      s.stored = !change.discard;
      if (!s.next) message(s, s.stored ? "Черновик сохранён в рабочей папке. Файл задания пока не изменён." : "");
    }).catch(error => {
      s.error = error;
      s.failed = change;
      message(s, "Не удалось сохранить черновик. " + error.message);
    }).finally(() => {
      s.request = null;
      if (s.next) send(s);
    });
    return s.request;
  }

  // A failed change is sent again by the next action, unless a newer edit replaced it.
  function requeue(s) {
    if (!s.request && !s.next) s.next = s.failed;
  }

  function edit(content, dirty) {
    const s = session;
    if (!s) return;
    clearTimeout(s.timer);
    s.next = dirty ? { content } : s.stored || s.request ? { discard: true } : null;
    s.error = null;
    s.failed = null;
    message(s, s.next ? "Обновляем черновик…" : "");
    if (s.next) s.timer = setTimeout(() => send(s), 300);
  }

  async function flush() {
    const s = session;
    if (!s) return;
    clearTimeout(s.timer);
    if (s.request) await s.request;
    requeue(s);
    while (s.request || s.next) await send(s);
    if (s.error) throw s.error;
  }

  async function discard() {
    if (!session) return;
    edit("", false);
    await flush();
  }

  function pending() { return Boolean(session && (session.request || session.next || session.error)); }
  const storeNow = () => {
    if (!session) return;
    requeue(session);
    if (session.next) send(session);
  };
  window.addEventListener("pagehide", storeNow);
  document.addEventListener("visibilitychange", () => { if (document.hidden) storeNow(); });
  return { bind, edit, flush, discard, pending, storeNow };
}
