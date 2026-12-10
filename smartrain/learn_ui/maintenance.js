import { $, make } from "./dom.js";
import { isRunning } from "./results.js";

export function bindStoragePanel({ api, onError }) {
  const showError = onError;
  async function showStorage() {
    const info = await api("/api/storage");
    const target = $("storage-content"); target.replaceChildren();
    const mib = (bytes) => `${(bytes / 1048576).toFixed(1)} МиБ`;
    target.append(make("p", "", `Результаты: ${mib(info.results_bytes)}. Модели: ${mib(info.models_bytes)}. Автоматическая очистка выключена.`));
    const selected = [];
    for (const job of info.jobs || []) {
      if (isRunning(job.state) || !job.result?.result_path || job.artifacts_removed_at) continue;
      const label = make("label"); const checkbox = make("input"); checkbox.type = "checkbox";
      selected.push([checkbox, job.job_id]);
      label.append(checkbox, ` ${job.unit_id} · ${job.state} · ${new Date(job.created_at * 1000).toLocaleString()}`);
      target.append(label, make("br"));
    }
    const preview = make("button", "secondary", "Посмотреть план очистки");
    preview.type = "button";
    preview.addEventListener("click", async () => {
      try {
        const ids = selected.filter(([box]) => box.checked).map(([, id]) => id);
        const plan = await api("/api/storage/cleanup", { method: "POST", body: JSON.stringify({ job_ids: ids, dry_run: true }) });
        const message = make("p", "", `Будут удалены результаты ${plan.files.length} заданий (${mib(plan.bytes)}). Исходники и история сохранятся.`);
        const apply = make("button", "danger", "Удалить перечисленные результаты"); apply.type = "button";
        apply.addEventListener("click", async () => {
          try { await api("/api/storage/cleanup", { method: "POST", body: JSON.stringify({ job_ids: ids, dry_run: false }) }); await showStorage(); }
          catch (error) { showError(error); }
        });
        target.append(message, apply); preview.disabled = true;
      } catch (error) { showError(error); }
    });
    target.append(preview);
  }
  $("btn-storage").addEventListener("click", () => showStorage().catch(showError));

}
