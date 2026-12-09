export function createLearnApi({ token, onFailure, onRestarted, onSuccess }) {
  const service = { failures: 0, offline: false, restarted: false, instance: "" };

  async function request(path, options = {}) {
    const headers = Object.assign({ "X-ST-Token": token }, options.headers || {});
    if (options.body !== undefined) headers["Content-Type"] = "application/json";
    let response;
    try {
      response = await fetch(path, Object.assign({}, options, { headers }));
    } catch (networkError) {
      onFailure();
      const error = new Error("Нет связи с учебным сервисом");
      error.status = 0;
      error.offline = true;
      throw error;
    }

    const data = await response.json().catch(() => ({}));
    if (response.status === 403 && data.code === "token_invalid") onRestarted();
    else onSuccess();
    if (!response.ok) {
      const error = new Error(data.error || response.statusText || "Ошибка запроса");
      error.status = response.status;
      error.code = data.code || null;
      error.data = data;
      throw error;
    }
    return data;
  }

  return { request, service };
}
