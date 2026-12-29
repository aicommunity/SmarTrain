// The report is local to the active attempt. Never insert user-controlled text as markup.
import { make } from "./dom.js";

function table(headers, rows) {
  const box = make("div", "applied-scroll");
  const grid = make("table");
  const head = grid.createTHead().insertRow();
  for (const h of headers) head.append(make("th", "", h));
  const body = grid.createTBody();
  for (const cells of rows) {
    const row = body.insertRow();
    for (const value of cells) row.insertCell().textContent = String(value ?? "нет данных");
  }
  box.append(grid);
  return box;
}

const asPercent = n => n == null ? null : (100 * n).toFixed(1) + "%";
const scores = ([k, v]) => [k, v.objects, v.tp, v.fp, v.fn, asPercent(v.precision), asPercent(v.recall)];
const labels = ["Объекты", "TP", "FP", "FN", "Точность", "Полнота"];

function details(title, ...children) {
  const block = make("details");
  block.append(make("summary", "", title), ...children);
  return block;
}

function boxesTable(example) {
  const rows = [["T", example.truth], ["P", example.predictions]].flatMap(([prefix, boxes]) =>
    boxes.map(([cls, ...values], i) => [prefix + i, cls, ...values.map(n => n.toFixed(3)), ...(prefix === "T" ? ["—"] : [])]));
  return rows.length ? table(["№", "Класс", "x1", "y1", "x2", "y2", "conf"], rows) : make("p", "", "Рамок нет.");
}

function viewExperiment(key, result) {
  const config = result.parameters;
  const block = details(key + " · " + result.split + " · " + result.images + " кадр(ов)",
    make("p", "", "Размер " + config.imgsz + ", эпох " + config.epochs + ", conf " + config.conf),
    make("p", "muted", "Веса в .smartrain-learn/" + result.model.weights + " · SHA-256 " + result.model.sha256));
  if (result.classes) {
    block.append(table(["Класс", ...labels], Object.entries(result.classes).map(scores)));
    block.append(table(["Серия", "Кадры", ...labels], Object.entries(result.groups).map(entry => {
      const [name, ...values] = scores(entry);
      return [name, entry[1].images, ...values];
    })));
    if (Object.keys(result.groups).length === 25) block.append(make("p", "", "Все серии доступны в report.json."));
  }
  const tray = result.tray;
  if (tray) block.append(table(["Ошибка", "Число", "Из", "Доля"], [
    ["Ложный допуск", tray.false_accepts, tray.incomplete, asPercent(tray.false_accept_rate)],
    ["Ложный отказ", tray.false_rejects, tray.complete, asPercent(tray.false_reject_rate)],
  ]));
  const example = result.example;
  block.append(make("strong", "", "Кадр " + example.frame + " · " + example.size.join(" × ")), boxesTable(example));
  if (example.pairs) block.append(make("p", "", "Пары " + (example.pairs.map(([p,t,v]) =>
    "P" + p + " → T" + t + " (IoU " + v.toFixed(3) + ")").join(", ") || "отсутствуют")));
  return block;
}

function action(label, callback, target) {
  const button = make("button", "secondary", label);
  button.type = "button";
  button.onclick = async () => {
    button.disabled = true;
    try { await callback(); }
    catch (err) { target.append(make("p", "error", err.message)); }
    finally { button.disabled = false; }
  };
  return button;
}

function inventory(box, get) {
  const panel = make("div");
  async function load(offset) {
    const data = await get({ offset });
    panel.replaceChildren(table(["Снимок", "Серия", "Размер", "Объекты"], data.rows.map(row =>
      [row.image, row.group, row.size.join(" × "), row.objects])));
    if (offset > 0) panel.append(action("Назад", () => load(offset - 25), panel));
    panel.append(make("span", "", " " + (offset+1) + "–" + (offset+data.rows.length) + " из " + data.total + " "));
    if (offset + 25 < data.total) panel.append(action("Далее", () => load(offset + 25), panel));
  }
  box.append(action("Перечень снимков", () => load(0), panel), panel);
}

export async function renderApplied(target, unit, api) {
  const attempt = unit.attempts.find(a => a.active)?.id;
  if (!attempt) return;
  const get = async extra => {
    const data = await api("/api/applied?" + new URLSearchParams({ id: unit.id, track: unit.track, attempt, ...extra }));
    if (Object.keys(extra).length && (data.message || data.needed))
      throw new Error(data.message || "Сначала проверьте предыдущий урок.");
    return data;
  };
  const box = make("section", "applied-report");
  box.setAttribute("aria-label", "Данные практикума");
  target.prepend(box);
  try {
    const data = await get({});
    if (!box.isConnected) return;
    if (data.needed) {
      const link = make("a", "", data.title);
      link.href = "#/unit/" + data.needed;
      box.append("Сначала завершите урок «", link, "» в этом профиле.");
      return;
    }
    const r = data.report;
    if (data.origin?.attempt) {
      const { attempt, version, variant, parameters, sha256 } = data.origin;
      box.append(make("strong", "", "Источник · " + attempt), make("p", "", "Версия набора " + version.slice(0,12)));
      if (variant) {
        box.append(make("p", "", "Выбран " + variant + " · SHA-256 " + sha256 + " · размер " + parameters.imgsz +
          " · conf " + parameters.conf + " · NMS 0,70 · сопоставление одного класса при IoU ≥ 0,50."),
          make("strong", "", "Запуск раскроет контрольную съёмку. Для другого решения понадобится новая серия."));
      }
    }
    if (!r) {
      box.append(make("p", "muted", data.message));
      if (unit.id === "real_01_audit") box.append(make("p", "",
        "Проверьте распределение по датам в task.json и разметку четырёх снимков. " +
        "После запуска или проверки замечания появятся над журналом в разделе «Результат задания»."));
      return;
    }
    box.append(make("strong", "", unit.mastered ? "Практикум зачтён" : r.message),
      make("p", "muted", [r.attempt, r.parent && "из " + r.parent, r.version?.slice(0,12)].filter(Boolean).join(" · ")));
    if (r.splits) {
      box.append(table(["Часть", "Кадры", "Пустые", ...r.names], Object.entries(r.splits).map(
        ([k,s]) => [k, s.images, s.empty, ...r.names.map(n => s.objects[n])])));
      if (r.similar_count) box.append(details("Похожие снимки (" + r.similar_count + ")",
        table(["Снимок", "Похож на"], r.similar), make("p", "", "Полный список в passport.json.")));
      inventory(box, get);
    }
    const variants = ["A", "B", "control", "new"].filter(k => r[k]);
    if (r.repeat_control) box.append(make("p", "", "Эта контрольная серия уже открывалась в другой попытке. Результат учебный."));
    if (variants.length) {
      if (r.selected) box.append(make("p", "", "Выбран вариант " + r.selected));
      box.append(table(["Оценка", ...labels], variants.filter(k => r[k].totals).map(k => scores([k, r[k].totals]))),
        make("p", "muted", r.legend), make("p", "muted", r.matching));
      for (const key of variants) box.append(viewExperiment(key, r[key]));
    }
    if (r.practice_case) box.append(details("Учебный пример · отдельно от результатов модели",
      make("p", "", "Какие номера P и T остались без пары? Начните с самого уверенного прогноза."),
      boxesTable(r.practice_case)));
    if (data.pictures?.length) {
      const pictures = make("div", "applied-pictures");
      for (const key of data.pictures.filter(k => k.endsWith("_boxes"))) {
        const name = key.slice(0, -6);
        box.append(action("Снимок " + name, async () => {
          const pair = await Promise.all(["original", "boxes"].map(async suffix => {
            const response = await get({ picture: name + "_" + suffix });
            const img = make("img");
            img.alt = name + (suffix === "original" ? " · оригинал" : " · рамки разметки и предсказаний");
            img.src = "data:image/jpeg;base64," + response.image;
            return img;
          }));
          pictures.replaceChildren(...pair);
        }, pictures));
      }
      box.append(pictures);
    }
    if (data.rubric && Object.keys(data.rubric).length) box.append(details("После ответа · критерии самопроверки",
      ...Object.entries(data.rubric).map(([k, v]) => make("p", "", k + " · " + v))));
  } catch (error) {
    box.append(make("p", "error", error.message));
  }
}
