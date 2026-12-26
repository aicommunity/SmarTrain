import { $ } from "./dom.js";

// One local learner per workspace. Wait for onboarding before opening even a direct lesson URL.
export async function bindProfile(api, { beforeEdit, afterEdit } = {}) {
  const button = $("learner"), dialog = $("profile-dialog"), form = $("profile-form");
  const name = $("learner-name"), email = $("learner-email"), error = $("profile-error");
  const save = $("profile-save"), cancel = $("profile-cancel");
  let { profile } = await api("/api/profile");

  function display() {
    button.textContent = profile.name;
    button.title = "Профиль · " + profile.name;
    button.setAttribute("aria-label", button.title);
    button.hidden = false;
  }

  function open() {
    $("profile-title").textContent = profile ? "Профиль" : "Знакомство";
    save.textContent = profile ? "Сохранить" : "Начать";
    cancel.hidden = !profile;
    error.hidden = true;
    name.value = profile?.name ?? "";
    email.value = profile?.email ?? "";
    dialog.showModal();
  }

  dialog.oncancel = event => {
    if (!profile || save.disabled) event.preventDefault();
  };
  button.onclick = open;
  cancel.onclick = () => dialog.close();
  form.onsubmit = async event => {
    event.preventDefault();
    if (save.disabled) return;
    if (!name.value.trim()) {
      error.textContent = "Введите имя.";
      error.hidden = false;
      name.focus();
      return;
    }
    save.disabled = cancel.disabled = true;
    name.readOnly = email.readOnly = true;
    try {
      const editing = Boolean(profile);
      if (editing) await beforeEdit?.();
      const result = await api("/api/profile", {
        method: "POST", body: JSON.stringify({ name: name.value.trim(), email: email.value.trim() }),
      });
      profile = result.profile;
      if (editing) await afterEdit?.();
      display();
      dialog.close();
    } catch (exc) {
      error.textContent = exc.message;
      error.hidden = false;
    } finally {
      name.readOnly = email.readOnly = save.disabled = cancel.disabled = false;
    }
  };

  if (profile) display();
  else {
    open();
    await new Promise(resolve => dialog.addEventListener("close", resolve, { once: true }));
  }
}
