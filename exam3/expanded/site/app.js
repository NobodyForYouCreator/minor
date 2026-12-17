const form = document.querySelector("#form");
const text = document.querySelector("#text");
const file = document.querySelector("#file");
const submit = document.querySelector("#submit");
const clear = document.querySelector("#clear");
const error = document.querySelector("#error");
const result = document.querySelector("#result");
const placeholder = document.querySelector("#result-placeholder");
const fileName = document.querySelector("#file-name");
const maxFileBytes = 2_500_000;
const format = new Intl.NumberFormat("ru");
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 0 });

const example = "К полуночи корабль ушёл с орбиты, и Земля стала синей точкой в иллюминаторе. " +
  "В рубке погас основной экран. Инженер подключила резервный передатчик и заметила, " +
  "что радиосигнал повторяется через ровные промежутки времени. Сигнал шёл со стороны Марса, " +
  "хотя по расчётам экспедиции ближайшая станция оттуда давно перестала отвечать. " +
  "Командир попросил не менять курс, пока компьютер проверяет координаты. " +
  "Через минуту на экране появилась карта подземных тоннелей. " +
  "Один из них был отмечен как вход в жилой модуль, а в углу карты стояло вчерашнее число.";

function updateCount() {
  const count = (text.value.match(/[а-яёѣіѳѵ]+(?:[-‐‑][а-яёѣіѳѵ]+)*/giu) || []).length;
  document.querySelector("#word-count").value = format.format(count) + " слов";
  clear.hidden = text.value.length === 0;
  error.hidden = true;
  result.hidden = true;
  placeholder.hidden = false;
}

function showError(message) {
  error.textContent = message;
  error.hidden = false;
}

function fillList(element, items) {
  element.replaceChildren(...items.map((item) => {
    const li = document.createElement("li");
    li.textContent = item;
    return li;
  }));
}

function showResult(data) {
  document.querySelector("#top-genre").textContent = data.genres[0].name;
  document.querySelector("#uncertainty").hidden = !data.low_confidence;
  const scores = document.querySelector("#scores");
  scores.replaceChildren(...data.genres.map(({ name, score }) => {
    const li = document.createElement("li");
    const label = document.createElement("div");
    label.className = "score-label";
    for (const value of [name, percent.format(score)]) {
      const span = document.createElement("span");
      span.textContent = value;
      label.append(span);
    }
    const meter = document.createElement("meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = score;
    meter.setAttribute("aria-label", name);
    li.append(label, meter);
    return li;
  }));
  document.querySelector("#word-explanation").hidden = data.terms.length === 0;
  fillList(document.querySelector("#terms"), data.terms);
  document.querySelector("#analysis-info").textContent =
    "Модель: " + data.analyzer + ". Проанализировано слов: " +
    format.format(data.analyzed_words) + " из " + format.format(data.words) + ".";
  placeholder.hidden = true;
  result.hidden = false;
}

text.addEventListener("input", updateCount);
document.querySelector("#choose-file").addEventListener("click", () => file.click());
document.querySelector("#example").addEventListener("click", () => {
  text.value = example;
  file.value = "";
  fileName.hidden = true;
  updateCount();
  text.focus();
});
clear.addEventListener("click", () => {
  text.value = "";
  file.value = "";
  fileName.hidden = true;
  result.hidden = true;
  placeholder.hidden = false;
  updateCount();
  text.focus();
});

file.addEventListener("change", async () => {
  const selected = file.files[0];
  if (!selected) return;
  if (selected.size > maxFileBytes) {
    showError("Файл слишком большой. Загрузите отрывок размером до 2,5 МБ.");
    return;
  }
  try {
    const bytes = await selected.arrayBuffer();
    let content;
    try {
      content = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
    } catch {
      content = new TextDecoder("windows-1251").decode(bytes);
    }
    text.value = content;
    fileName.textContent = selected.name;
    fileName.hidden = false;
    updateCount();
  } catch {
    showError("Файл не удалось прочитать.");
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  error.hidden = true;
  if (!text.value.trim()) {
    showError("Вставьте текст или загрузите файл.");
    text.focus();
    return;
  }
  const body = JSON.stringify({ text: text.value });
  if (new TextEncoder().encode(body).length > 3_000_000) {
    showError("Текст слишком большой. Попробуйте загрузить отрывок.");
    return;
  }

  submit.disabled = true;
  submit.textContent = "Анализируем…";
  const submittedText = text.value;
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body,
    });
    const data = await response.json();
    if (text.value !== submittedText) return;
    if (!response.ok) {
      showError(data.error || "Не удалось определить жанр.");
      return;
    }
    showResult(data);
  } catch {
    showError("Не удалось связаться с моделью. Попробуйте ещё раз.");
  } finally {
    submit.disabled = false;
    submit.textContent = "Определить жанр";
  }
});

fetch("/api/info")
  .then((response) => response.json())
  .then((info) => {
    document.querySelector("#corpus-info").textContent =
      "В корпусе " + format.format(info.texts) + " произведений, авторов — " + format.format(info.authors) + ".";
    fillList(document.querySelector("#genres"), info.genres);
  })
  .catch(() => {
    document.querySelector("#corpus-info").textContent = "Сведения о корпусе временно недоступны.";
  });

updateCount();
