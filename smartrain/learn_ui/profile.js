import { $ } from "./dom.js";

// A learner who started before profiles were introduced can opt in from the header.
export async function bindProfile(api, hasLearningHistory) {
  const button = $("learner"), dialog = $("profile-dialog"), form = $("profile-form");
  const name = $("learner-name"), email = $("learner-email"), error = $("profile-error");
  const save = $("profile-save"), cancel = $("profile-cancel");
  let { profile } = await api("/api/profile");
  const required = () => !profile && !hasLearningHistory;

  function display() {
    button.textContent = profile?.name ?? "Представиться";
    button.title = profile ? "Профиль · " + profile.name : "Представиться";
    button.setAttribute("aria-label", button.title);
    button.hidden = false;
  }

  function open() {
    $("profile-title").textContent = required() ? "Знакомство" : "Профиль";
    save.textContent = required() ? "Начать" : "Сохранить";
    cancel.hidden = required();
    error.hidden = true;
    name.value = profile?.name ?? "";
    email.value = profile?.email ?? "";
    dialog.showModal();
  }

  dialog.oncancel = event => {
    if (required() || save.disabled) event.preventDefault();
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
      const result = await api("/api/profile", {
        method: "POST", body: JSON.stringify({ name: name.value.trim(), email: email.value.trim() }),
      });
      profile = result.profile;
      display();
      dialog.close();
    } catch (exc) {
      error.textContent = exc.message;
      error.hidden = false;
    } finally {
      name.readOnly = email.readOnly = save.disabled = cancel.disabled = false;
    }
  };

  if (!required()) display();
  else {
    open();
    await new Promise(resolve => dialog.addEventListener("close", resolve, { once: true }));
  }
}
