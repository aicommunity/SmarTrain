import { $, make } from "./dom.js";
import { formatSize, JOB_STATE_NAMES } from "./results.js";

const kinds = {run:"Запуск", check:"Проверка", demo:"Демонстрация", experiment:"Эксперимент"};
const preserved = "Учебные проекты, исходные файлы, история и достижения сохранятся.";
function quantity(n) {
  const end = n % 10, plural = n % 100 >= 11 && n % 100 <= 14;
  return n + " " + (plural ? "результатов" : end === 1 ? "результат" : end >= 2 && end <= 4 ? "результата" : "результатов");
}

export function bindStoragePanel({ api, onRemoved, onReplaysRemoved = () => {} }) {
  const dialog = $("storage-dialog"), target = $("storage-content"), notice = $("storage-notice");
  const selected = new Map();
  let epoch = 0, pending = false;
  function action(label, handler, className = "secondary") {
    const button = make("button", className, label);
    button.type = "button";
    button.onclick = () => execute(handler);
    return button;
  }
  async function execute(handler) {
    if (pending) return;
    pending = true; target.inert = true;
    const ticket = ++epoch;
    notice.textContent = "Подождите…";
    try {
      await handler(ticket);
      if (ticket === epoch && notice.textContent === "Подождите…") notice.textContent = "";
    } catch (error) {
      if (ticket === epoch) notice.textContent = error.message;
    } finally {
      if (ticket === epoch) { target.inert = false; pending = false; }
    }
  }
  const clean = (ids, fingerprint) => api("/api/storage/cleanup", {method:"POST",
    body: JSON.stringify({job_ids:ids, dry_run:!fingerprint, fingerprint})});
  const cleanWeights = fingerprint => api("/api/storage/cleanup", {method:"POST",
    body: JSON.stringify({experiments:true, dry_run:!fingerprint, fingerprint})});
  const cleanReplays = fingerprint => api("/api/storage/cleanup", {method:"POST",
    body: JSON.stringify({replays:true, dry_run:!fingerprint, fingerprint})});
  async function reviewReplays(offset, ticket) {
    const plan = await cleanReplays();
    if (ticket !== epoch) return;
    const review = make("div", "storage-list"), buttons = make("div", "file-tools");
    review.append(make("h3", "", "Будет освобождено " + formatSize(plan.bytes)), make("p", "",
      "Учебные копии будут удалены вместе со своими черновиками и результатами. Основные попытки, проекты и зачёты сохранятся."));
    for (const item of plan.files) review.append(make("p", "", item.title + " · " + formatSize(item.bytes) + " · " + item.path));
    const apply = action("Удалить учебные копии", async seq => {
      const result = await cleanReplays(plan.fingerprint);
      await onReplaysRemoved();
      if (seq !== epoch) return;
      notice.textContent = "Освобождено " + formatSize(result.bytes) + ".";
      for (const item of result.remaining) notice.append(make("div", "error", "Осталось · " + item.path + " · " + item.error));
      await load(offset, seq);
    }, "danger");
    apply.disabled = !plan.files.length;
    buttons.append(action("Назад", seq => load(offset, seq)), apply);
    target.replaceChildren(review, buttons);
    dialog.scrollTop = 0;
  }
  async function reviewWeights(offset, ticket) {
    const plan = await cleanWeights();
    if (ticket !== epoch) return;
    const review = make("div", "storage-list"), buttons = make("div", "file-tools");
    review.append(make("h3", "", "Будет освобождено " + formatSize(plan.bytes)), make("p", "",
      "Эти веса не нужны ни одному сохранённому отчёту. Чтобы повторить такой опыт, модель придётся обучить снова."));
    for (const item of plan.files) review.append(make("p", "", formatSize(item.bytes) + " · " + item.path));
    const apply = action("Удалить неиспользуемые веса", async seq => {
      const result = await cleanWeights(plan.fingerprint);
      if (seq !== epoch) return;
      notice.textContent = "Освобождено " + formatSize(result.bytes) + ".";
      for (const item of result.remaining) notice.append(make("div", "error", "Осталось · " + item.path + " · " + item.error));
      await load(offset, seq);
    }, "danger");
    buttons.append(action("Назад", seq => load(offset, seq)), apply);
    target.replaceChildren(review, buttons);
    dialog.scrollTop = 0;
  }
  async function load(offset, ticket) {
    const info = await api("/api/storage?offset=" + offset);
    if (ticket !== epoch) return;
    const list = make("div", "storage-list");
    target.replaceChildren(list);
    list.append(make("p", "", "Результаты · " + formatSize(info.results_bytes) +
      "　 Кэш моделей · " + formatSize(info.models_bytes) + "　 Веса опытов · " + formatSize(info.experiments_bytes) +
      "　 Учебные копии · " + formatSize(info.replays_bytes || 0) +
      "　 Доступно для очистки · " + formatSize(info.available_bytes)),
      make("p", "muted", preserved));
    if (info.unused_experiments_bytes) {
      list.append(action("Неиспользуемые веса опытов · " + formatSize(info.unused_experiments_bytes),
        seq => reviewWeights(offset, seq)));
    }
    if (info.replays_bytes) {
      list.append(action("Очистить учебные копии · " + formatSize(info.replays_bytes),
        seq => reviewReplays(offset, seq)));
    }
    if (!info.total) {
      list.append(make("p", "", "Сохранённых результатов с файлами пока нет."));
      return;
    }
    if (!info.jobs.some(job => !job.protected_reason)) {
      list.append(make("p", "", "Все результаты на этой странице защищены. Причина указана под каждым названием."));
    } else {
      list.append(make("p", "", "Отметьте ненужные результаты (до 50). Перед удалением вы увидите список папок."));
    }
    const total = make("strong"), actions = make("div", "file-tools"), preview = action("Проверить, что будет удалено", async id => {
      const ids = [...selected.keys()];
      const plan = await clean(ids);
      if (id !== epoch) return;
      const back = action("Назад", seq => load(offset, seq));
      const apply = action("Удалить " + quantity(plan.files.length), async seq => {
        apply.disabled = true;
        const result = await clean(ids, plan.fingerprint);
        await onRemoved(result.files.map(item => item.job_id));
        if (seq !== epoch) return;
        selected.clear();
        notice.textContent = "Удалено " + quantity(result.files.length) + ". Освобождено " + formatSize(result.bytes) + ".";

        if (result.files.length) {
          const details = make("details");
          details.append(make("summary", "", "Удалённые папки"));
          for (const item of result.files) details.append(make("div", "", item.title + " · " + item.path));
          notice.append(details);
        }
        for (const item of result.remaining) notice.append(make("div", "error", "Осталось · " + item.path + " · " + item.error));
        await load(0, seq);
      }, "danger");
      const review = make("div", "storage-list");
      target.replaceChildren(review);
      review.append(make("h3", "", "Будет освобождено " + formatSize(plan.bytes)), make("p", "", preserved));
      for (const item of plan.files) review.append(make("p", "", item.title + " · " + formatSize(item.bytes) + " · " + item.path));
      const buttons = make("div", "file-tools");
      buttons.append(back, apply); target.append(buttons);
      dialog.scrollTop = 0;
    }, "");
    total.role = "status";
    const update = () => {
      total.textContent = "Выбрано " + quantity(selected.size) + " · " + formatSize([...selected.values()].reduce((a,b) => a+b, 0));
      preview.disabled = !selected.size;
      for (const box of target.querySelectorAll("input:not([data-protected])")) box.disabled = !box.checked && selected.size >= 50;
    };
    actions.append(total, preview); target.append(actions);
    for (const job of info.jobs) {
      const label = make("label", "cleanup-item"), checkbox = make("input");
      checkbox.type = "checkbox"; checkbox.checked = selected.has(job.job_id);
      if (job.protected_reason) {
        checkbox.disabled = true; checkbox.dataset.protected = ""; selected.delete(job.job_id); checkbox.checked = false;
      }
      checkbox.onchange = () => {
        if (checkbox.checked) selected.set(job.job_id, job.bytes);
        else selected.delete(job.job_id);
        update();
      };
      const caption = make("span", "", job.title);
      caption.append(make("small", "muted", ["Попытка " + (job.attempt_id?.split("-").pop() || 1),
        kinds[job.kind] || "Задание", new Date(job.created_at * 1000).toLocaleString("ru-RU"),
        JOB_STATE_NAMES[job.state], formatSize(job.bytes), job.protected_reason].filter(Boolean).join(" · ")));
      label.append(checkbox, caption); list.append(label);
    }
    const nav = make("div", "file-tools");
    if (offset > 0) nav.append(action("Предыдущие 50", seq => load(offset-50, seq)));
    if (offset + 50 < info.total) nav.append(action("Следующие 50", seq => load(offset+50, seq)));
    list.append(nav);
    update(); dialog.scrollTop = 0;
  }
  $("storage-close").onclick = () => dialog.close();
  dialog.onclose = () => { if (!dialog.open) { epoch++; pending = false; target.inert = false; } };
  $("btn-storage").onclick = () => {
    selected.clear(); target.replaceChildren(); dialog.showModal();
    execute(id => load(0, id));
  };
}
