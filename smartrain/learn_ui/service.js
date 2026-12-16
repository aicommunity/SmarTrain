// Link to the local Learn service: requests, the "service stopped" dialog and the heartbeat (U22).
import { createLearnApi } from "./api.js";
import { $ } from "./dom.js";

export const OFFLINE_MESSAGE = "Страница больше не может связаться с локальным сервисом SmarTrain Learn. Ваши сохранённые файлы и прогресс не пострадали.";
export const RESTARTED_MESSAGE = "Учебный сервис был перезапущен: у этой вкладки устаревший ключ доступа. Откройте новую ссылку из терминала или обновите страницу.";

export function createServiceLink({ token, onReset }) {
  const dialog = () => $("service-offline");
  function showOffline(message) {
    service.offline = true; $("offline-message").textContent = message;
    if (!dialog().open) { try { dialog().showModal(); } catch (_) { dialog().setAttribute("open", ""); } }
  }
  function restarted() { service.restarted = true; showOffline(RESTARTED_MESSAGE); }
  const { request: api, service } = createLearnApi({
    token,
    onFailure: () => { service.failures += 1; if (service.failures >= 2) showOffline(OFFLINE_MESSAGE); },
    onRestarted: restarted,
    onSuccess: () => {
      service.failures = 0;
      if (service.offline && !service.restarted) { service.offline = false; if (dialog().open) dialog().close(); }
    },
  });
  async function heartbeat() {
    if (document.hidden && !service.offline) return;
    try {
      const status = await api("/api/status");
      if (service.instance && status.instance_id && status.instance_id !== service.instance) restarted();
      else if (service.resetAt !== undefined && (status.reset_at || 0) !== service.resetAt) {
        service.resetAt = status.reset_at || 0;
        onReset();
      }
    } catch (_) { /* counted by the API client */ }
  }
  $("btn-offline-retry").addEventListener("click", () => heartbeat());
  $("btn-offline-reload").addEventListener("click", () => window.location.reload());
  // While the service is gone the dialog must stay: Escape would leave a page that cannot save.
  dialog().addEventListener("cancel", (event) => { if (service.offline) event.preventDefault(); });
  return { api, service, heartbeat };
}
