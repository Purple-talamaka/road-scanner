"use strict";

const $ = (id) => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-mode]")];
const MAX_PHOTOS = 500;
const SAMPLE_URL = "/api/sample";
const formats = {
  photo: {
    title: "Анализ фото", description: "Загрузите одно фото или подборку до 500 кадров дороги.",
    action: "Найти дефекты", fileTitle: "Изображения", upload: "Открыть фото",
    accept: "image/*", confidence: 0.25, size: 640,
  },
  video: {
    title: "Анализ видео", description: "Загрузите запись поездки и задайте шаг обработки кадров.",
    action: "Обработать видео", fileTitle: "Запись поездки", upload: "Открыть видео",
    accept: ".mp4,.mov,.avi,.mkv,.webm", confidence: 0.25,
  },
};
const modelLabels = {
  "yolo26s_rdd_yolo_e_ufa.pt": "Наша дообученная модель · Уфа",
  "yolo26s_rdd_yolo_e.pt": "RDD-YOLO E",
  "yolo26s_rdd_yolo_f2.onnx": "RDD-YOLO F2 · ONNX",
  "yolo26s_japan_india.pt": "YOLO26s · Япония и Индия",
  "yolo26s_ufa_scratch.pt": "YOLO26s · Уфа с нуля",
  "v1_japan_india.pt": "YOLOv8s · Япония и Индия",
  "YOLOv8_Small_RDD.pt": "YOLOv8 Small · RDD",
};
const colors = { D00: "#00c800", D10: "#0080ff", D20: "#ff3333", D40: "#ffd700" };
const photo = { items: [{ name: "Пример из Уфы" }], index: 0, pending: false };
const quality = { photo: null, video: null };
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 2 });
let mode = "photo";
let displayedPhoto;
let photoUrl;

function setMessage(text, options = {}) {
  formats[options.mode || mode].status = { text, ...options };
  showMessage();
}

function showMessage() {
  const { text, error, progress } = formats[mode].status || {};
  $("status-message").textContent = text || "";
  $("status").hidden = !text;
  $("status").classList.toggle("is-error", !!error);
  $("batch-progress").hidden = !progress;
  if (progress) {
    $("batch-progress").max = progress.total;
    $("batch-progress").value = progress.done;
  }
}

function showControls() {
  const screen = formats[mode];
  const isPhoto = mode === "photo";
  const locked = isPhoto ? photo.pending : !!screen.pending;
  const isF2 = isPhoto && screen.model === "yolo26s_rdd_yolo_f2.onnx";
  $("media-file").disabled = locked;
  $("annotation-files").disabled = locked || !!screen.annotationLoading;
  $("clear-annotations").disabled = locked || !!screen.annotationLoading;
  $("sample-button").disabled = locked;
  $("model-select").disabled = locked;
  $("video-step").disabled = isPhoto || locked;
  $("photo-size").disabled = locked || isF2;
  $("photo-size-hint").hidden = !isF2;
  $("photo-size").value = isF2 ? "800" : screen.size || 640;
  $("section-tag").textContent = isPhoto ? "ФОТО / " + (isF2 ? 800 : screen.size) + " PX" : "ВИДЕО / ВХОД";
  $("confidence").value = screen.confidence;
  $("confidence-value").value = screen.confidence.toFixed(2);
  $("run-button").disabled = locked || screen.annotationLoading || !screen.model || (!isPhoto && !screen.file);
  $("run-button").firstChild.nodeValue = (locked ? "Обрабатываю…" : screen.action) + " ";
  $("annotation-action").textContent = screen.annotations ? "Заменить разметку" : "Загрузить разметку";
  $("annotation-name").textContent = screen.annotations?.name || "YOLO · ZIP или TXT";
  $("clear-annotations").hidden = !screen.annotations;
  $("annotation-status").textContent = screen.annotationLoading ? "Читаю разметку…"
    : screen.annotationError || (screen.annotations ? "Кадров в разметке: " + screen.annotations.frames
      : isPhoto ? "Имена файлов разметки должны совпадать с именами фото."
        : "Файлы кадров: frame_000000.txt или имя ролика с суффиксом _t00000s_f000000.txt.");
  $("annotation-status").classList.toggle("field-error", !!screen.annotationError);
}

function showScreen(name) {
  mode = name;
  const screen = formats[name];
  const isPhoto = name === "photo";
  for (const button of buttons) {
    const selected = button.dataset.mode === name;
    button.classList.toggle("is-active", selected);
    if (selected) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
    $(button.dataset.mode + "-panel").hidden = !selected;
  }
  $("page-title").textContent = screen.title;
  $("page-description").textContent = screen.description;
  $("paste-hint").hidden = !isPhoto;
  $("video-step-field").hidden = isPhoto;
  $("video-step").disabled = isPhoto;
  $("photo-size-field").hidden = !isPhoto;
  $("results-panel").hidden = !isPhoto;
  $("media-file").value = "";
  $("media-file").accept = screen.accept;
  $("media-file").multiple = isPhoto;
  $("file-title").textContent = screen.fileTitle;
  $("upload-action").textContent = screen.upload;
  $("upload-hint").textContent = isPhoto ? "до 500 фото за раз" : screen.filename || "или перетащите сюда";
  if (screen.model) $("model-select").value = screen.model;
  showControls();
  showMessage();
  if (isPhoto) showPhoto();
  showQuality();
}

function visibleDetections(result) {
  return (result?.candidates || result?.detections || []).filter((box) => box.confidence >= formats.photo.confidence);
}

function updatePhotoQuality() {
  quality.photo = summarizeQuality(photo.items.flatMap((item) => item.result?.assessment ? [item.result.assessment] : []));
  if (mode === "photo") showQuality();
}

function showQuality() {
  const settings = formats[mode];
  const summary = settings.annotations ? quality[mode] : null;
  const operating = qualityAtThreshold(summary, settings.confidence);
  const values = {
    map50: summary?.map50, map95: summary?.map95,
    f1: operating?.f1, precision: operating?.precision, recall: operating?.recall,
    accuracy: operating?.accuracy,
  };
  for (const [name, value] of Object.entries(values)) {
    $("quality-" + name).textContent = value == null ? "—" : percent.format(value);
  }
  const video = formats.video.result;
  const processed = mode === "photo" ? photo.items.filter((item) => item.result).length : video?.processed || 0;
  const details = $("quality-details");
  details.hidden = !operating;
  details.textContent = operating ? "Верных: " + operating.tp + " · ложных: " + operating.fp + " · пропущено: " + operating.fn : "";
  $("quality-count").textContent = settings.annotations && settings.assessmentRun && processed
    ? (summary?.frames || 0) + " / " + processed + " с разметкой" : "Нет оценки";
  const note = $("quality-note");
  note.hidden = Boolean(summary);
  if (!summary) {
    note.textContent = !settings.annotations
      ? "Загрузите разметку, чтобы посчитать метрики."
      : settings.assessmentRun && processed
        ? "В загруженной разметке нет совпадений с обработанными кадрами."
        : "Разметка загружена. Запустите обработку для расчёта метрик.";
  }
}

function setAnnotations(name, selection) {
  const settings = formats[name];
  settings.annotations = selection;
  settings.assessmentRun = false;
  settings.annotationError = "";
  quality[name] = null;
  if (name === "photo") {
    for (const item of photo.items) {
      if (item.result) item.result.assessment = null;
    }
  }
  if (name === mode) {
    showControls();
    showQuality();
  }
}

async function uploadAnnotations(files) {
  if (!files.length) return;
  const name = mode;
  const settings = formats[name];
  settings.annotationLoading = true;
  settings.annotationError = "";
  showControls();
  const form = new FormData();
  for (const file of files) form.append("files", file);
  try {
    const response = await fetch("/api/annotations", { method: "POST", body: form });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Не удалось прочитать разметку.");
    setAnnotations(name, {
      ...result, name: files.length === 1 ? files[0].name : "Файлов загружено: " + files.length,
    });
  } catch (error) {
    settings.annotationError = error.message;
  } finally {
    settings.annotationLoading = false;
    if (name === mode) showControls();
  }
}

function drawBoxes() {
  const canvas = $("photo-boxes");
  const result = photo.items[photo.index]?.result;
  const stage = $("photo-stage");
  if (!result || !stage.clientWidth || !$("photo-preview").complete) {
    canvas.hidden = true;
    return;
  }
  const { width, height } = result;
  const detections = visibleDetections(result);
  const scale = Math.min(stage.clientWidth / width, stage.clientHeight / height);
  canvas.width = width;
  canvas.height = height;
  canvas.style.width = width * scale + "px";
  canvas.style.height = height * scale + "px";
  canvas.hidden = false;
  const ctx = canvas.getContext("2d");
  const font = Math.max(16, Math.round(Math.max(width, height) / 75));
  ctx.font = "600 " + font + "px monospace";
  ctx.lineWidth = Math.max(2, font / 7);
  for (const item of detections) {
    const [x1, y1, x2, y2] = item.box;
    const text = item.class + " " + Math.round(item.confidence * 100) + "%";
    const labelY = Math.max(0, y1 - font - 6);
    ctx.fillStyle = ctx.strokeStyle = colors[item.class] || "#f1eee5";
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.fillRect(x1, labelY, ctx.measureText(text).width + 12, font + 6);
    ctx.fillStyle = "#111110";
    ctx.fillText(text, x1 + 6, labelY + font);
  }
}

function showPhoto() {
  const item = photo.items[photo.index];
  const image = $("photo-preview");
  if (displayedPhoto !== item) {
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    photoUrl = item.file ? URL.createObjectURL(item.file) : null;
    image.src = photoUrl || SAMPLE_URL;
    image.alt = item.file ? "Кадр дороги: " + item.name : "Кадр дороги в Уфе";
    displayedPhoto = item;
  }
  $("photo-stage").classList.toggle("is-example", !item.file && !item.result);
  $("photo-label").textContent = item.result ? "Результат обработки" : item.file ? "Исходный кадр" : "Пример из Уфы";
  $("photo-file-name").textContent = item.file ? item.name : "Кадр из выборки Уфы";
  $("photo-navigation").hidden = photo.items.length < 2;
  $("photo-index").value = photo.index;
  $("previous-photo").disabled = photo.index === 0;
  $("next-photo").disabled = photo.index >= photo.items.length - 1;

  const detections = visibleDetections(item.result);
  $("result-count").textContent = item.result ? detections.length : "—";
  $("results-empty").hidden = detections.length > 0;
  $("results-empty").textContent = item.error || (item.result ? "При выбранном пороге дефекты не найдены."
    : "Результаты появятся после анализа кадра.");
  $("photo-detections").hidden = !detections.length;
  const rows = detections.map((item) => {
    const tr = document.createElement("tr");
    for (const value of [item.class, item.label, Math.round(item.confidence * 100) + "%"]) {
      const td = document.createElement("td");
      td.textContent = value;
      tr.append(td);
    }
    return tr;
  });
  $("photo-rows").replaceChildren(...rows);
  drawBoxes();
}

function setPhotos(items) {
  photo.items = items;
  photo.index = 0;
  formats.photo.assessmentRun = false;
  $("photo-index").replaceChildren(...items.map((item, index) => new Option((index + 1) + " / " + items.length + " · " + item.name, index)));
  showPhoto();
  updatePhotoQuality();
}

function receiveFiles(list) {
  const files = [...list];
  if (!files.length) return;
  if (mode === "photo") {
    if (photo.pending) return;
    if (files.length > MAX_PHOTOS) {
      setMessage("Выберите не больше 500 фото за раз.", { error: true });
      return;
    }
    if (files.some((file) => !file.type.startsWith("image/") && !/\.(jpe?g|png|webp|bmp|avif)$/i.test(file.name))) {
      setMessage("В подборке должны быть только изображения.", { error: true });
      return;
    }
    setPhotos(files.map((file) => ({ file, name: file.name })));
    setMessage("Загружено фото: " + files.length);
    return;
  }

  if (formats.video.pending) return;
  const [file] = files;
  if (files.length !== 1 || !/\.(mp4|mov|avi|mkv|webm)$/i.test(file.name)) {
    setMessage("Выберите один файл видео.", { error: true });
    return;
  }
  const video = formats.video;
  if (video.url) URL.revokeObjectURL(video.url);
  video.url = URL.createObjectURL(file);
  video.file = file;
  video.result = quality.video = null;
  video.assessmentRun = false;
  video.filename = file.name;
  $("video-preview").src = video.url;
  $("video-preview").hidden = false;
  $("video-empty").hidden = true;
  $("video-label").textContent = "Исходное видео";
  $("video-download").hidden = true;
  $("video-file-name").textContent = file.name;
  $("upload-hint").textContent = file.name;
  setMessage("");
  showControls();
  showQuality();
}

async function analyzePhotos() {
  if (photo.pending) return;
  const { model, confidence, size, annotations } = formats.photo;
  formats.photo.assessmentRun = !!annotations;
  photo.pending = true;
  showControls();
  let ok = 0;
  let failed = 0;
  const total = photo.items.length;
  for (const item of photo.items) {
    item.result = item.error = null;
  }
  showPhoto();
  updatePhotoQuality();

  try {
    for (const [index, item] of photo.items.entries()) {
      setMessage("Обработано " + index + " из " + total, { mode: "photo", progress: { done: index, total } });
      const form = new FormData();
      form.set("weights", model);
      form.set("confidence", confidence);
      form.set("size", model === "yolo26s_rdd_yolo_f2.onnx" ? 800 : size);
      if (annotations) form.set("annotation_id", annotations.id);
      if (item.file) form.set("image", item.file);
      try {
        const response = await fetch("/api/photo", { method: "POST", body: form });
        const result = await response.json();
        if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Не удалось обработать фото.");
        item.result = result;
        ok += 1;
      } catch (error) {
        item.error = error.message;
        failed += 1;
      }
      if (mode === "photo" && photo.index === index) showPhoto();
      if (index === 0 || (index + 1) % 8 === 0) updatePhotoQuality();
    }
    const summary = "Обработано " + ok + " из " + total + (failed ? " · ошибок: " + failed : ".");
    setMessage(summary, { mode: "photo", error: failed > 0 });
  } finally {
    photo.pending = false;
    updatePhotoQuality();
    showControls();
  }
}

async function analyzeVideo() {
  const video = formats.video;
  if (video.pending || !video.file) return;
  video.pending = true;
  video.result = quality.video = null;
  video.assessmentRun = !!video.annotations;
  $("video-download").hidden = true;
  $("video-preview").src = video.url;
  $("video-label").textContent = "Исходное видео";
  showControls();
  showQuality();
  setMessage("Обрабатываю видео…", { mode: "video" });
  try {
    const form = new FormData();
    form.set("file", video.file);
    form.set("weights", video.model);
    form.set("confidence", video.confidence);
    form.set("every_n", $("video-step").value);
    if (video.annotations) form.set("annotation_id", video.annotations.id);
    const response = await fetch("/api/video", { method: "POST", body: form });
    const result = await response.json();
    if (!response.ok) throw new Error(typeof result.detail === "string" ? result.detail : "Не удалось обработать видео.");
    video.result = result;
    quality.video = summarizeQuality(result.assessments);
    $("video-preview").src = result.video;
    $("video-label").textContent = "Видео с рамками";
    $("video-download").href = result.video;
    $("video-download").hidden = false;
    setMessage("Обработано кадров: " + result.processed + " · найдено рамок: " + result.detections, { mode: "video" });
  } catch (error) {
    setMessage(error.message, { mode: "video", error: true });
  } finally {
    video.pending = false;
    showControls();
    if (mode === "video") showQuality();
  }
}

function updateThreshold(value) {
  formats[mode].confidence = value;
  if (mode === "photo") showPhoto();
  showQuality();
}

for (const button of buttons) button.addEventListener("click", () => showScreen(button.dataset.mode));
$("controls").addEventListener("submit", (event) => {
  event.preventDefault();
  if (mode === "photo") analyzePhotos();
  else analyzeVideo();
});
$("model-select").addEventListener("change", (event) => { formats[mode].model = event.target.value; showControls(); });
$("photo-size").addEventListener("change", (event) => { formats.photo.size = Number(event.target.value); showControls(); });
$("confidence").addEventListener("input", (event) => {
  const value = event.target.valueAsNumber;
  $("confidence-value").value = value.toFixed(2);
  updateThreshold(value);
});
$("confidence-value").addEventListener("input", (event) => {
  const input = event.target;
  if (!input.validity.valid) return;
  $("confidence").value = input.value;
  updateThreshold(input.valueAsNumber);
});
$("media-file").addEventListener("change", (event) => {
  receiveFiles(event.target.files);
  event.target.value = "";
});
$("annotation-files").addEventListener("change", (event) => {
  uploadAnnotations([...event.target.files]);
  event.target.value = "";
});
$("clear-annotations").addEventListener("click", () => setAnnotations(mode, null));
for (const type of ["dragenter", "dragover"]) {
  $("dropzone").addEventListener(type, (event) => { event.preventDefault(); $("dropzone").classList.add("is-over"); });
}
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("is-over"));
$("dropzone").addEventListener("drop", (event) => {
  event.preventDefault();
  $("dropzone").classList.remove("is-over");
  receiveFiles(event.dataTransfer.files);
});
document.addEventListener("paste", (event) => {
  if (mode !== "photo" || photo.pending) return;
  const images = [...(event.clipboardData?.files ?? [])].filter((file) => file.type.startsWith("image/"));
  if (images.length) {
    event.preventDefault();
    receiveFiles(images);
  }
});
$("sample-button").addEventListener("click", () => {
  if (photo.pending) return;
  setPhotos([{ name: "Пример из Уфы" }]);
  setMessage("");
});
$("photo-index").addEventListener("change", (event) => { photo.index = Number(event.target.value); showPhoto(); });
$("previous-photo").addEventListener("click", () => { if (photo.index > 0) { photo.index--; showPhoto(); } });
$("next-photo").addEventListener("click", () => { if (photo.index < photo.items.length - 1) { photo.index++; showPhoto(); } });
$("photo-preview").addEventListener("load", drawBoxes);
new ResizeObserver(drawBoxes).observe($("photo-stage"));

showScreen("photo");
fetch("/api/config").then((response) => {
  if (!response.ok) throw new Error("Список моделей недоступен.");
  return response.json();
}).then(({ weights, default_model: defaultModel, photo_sizes: sizes, device }) => {
  $("model-select").replaceChildren(...weights.map((weight) => new Option(modelLabels[weight] || weight, weight)));
  $("photo-size").replaceChildren(...sizes.map((size) => new Option(size + " px", size)));
  $("device-label").textContent = device;
  for (const screen of Object.values(formats)) screen.model = defaultModel;
  showScreen(mode);
}).catch((error) => setMessage(error.message, { error: true }));
