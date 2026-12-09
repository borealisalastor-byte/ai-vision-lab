let CLASS_EN = [];
let CLASS_ZH = {};
let COCO_MAP = {};

const COLORS = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#06b6d4",
  "#eab308", "#14b8a6", "#d946ef", "#22c55e", "#f97316", "#64748b"];

const I18N = {
  en: {
    "nav.demo": "Demo",
    "nav.how": "How it works",
    "hero.eyebrow": "191 everyday object classes · runs locally in your browser",
    "hero.title": "Point at a photo.<br /><span class=\"grad\">See everything inside it.</span>",
    "hero.lede": "Upload any picture and Vestra draws a box around every object it finds — people, cars, cups, laptops, dogs, chairs and more. The 51 MB model runs on your own CPU through WebAssembly. Nothing is uploaded to a server.",
    "stats.classes": "everyday classes",
    "stats.model": "model size",
    "stats.speed": "per image in the browser",
    "stats.upload": "images uploaded",
    "demo.choose": "Choose or drop a photo",
    "status.loading": "Loading model…",
    "status.ready": "Model ready · local inference",
    "status.error": "Model failed to load — check your network and reload",
    "drop.title": "Click to choose an image, or drag it here",
    "drop.sub": "JPG / PNG / WebP, any size — it is resized to 480 px internally",
    "controls.confidence": "Confidence threshold",
    "samples.title": "Or try a sample scene",
    "result.title": "Detected objects",
    "result.empty": "Upload a photo or pick a sample to start",
    "result.found": "objects found",
    "how.title": "How it works",
    "how.1.title": "Letterbox in the browser",
    "how.1.text": "Your image is resized to 480×480 with preserved aspect ratio, then normalized — all on the client.",
    "how.2.title": "YOLO11n on WebAssembly",
    "how.2.text": "A open-vocabulary detector runs through ONNX Runtime Web, about 1 s per image on a laptop CPU.",
    "how.3.title": "Boxes, labels, scores",
    "how.3.text": "Predictions are decoded and filtered with class-aware NMS, then drawn with a confidence score for each object.",
    "footer.note": "Vestra · 80-class object detection · YOLO11n + ONNX Runtime Web",
    "footer.source": "Source",
    "footer.readme": "README",
    "latency": "Inference {ms} ms",
    "mode.fast": "Fast · COCO 80",
    "mode.full": "Full · 191 classes",
    "status.loadingFull": "Loading the 191-class model…",
    "status.fullFailed": "191-class model failed to load — staying in fast mode",
    "history.title": "Your uploads",
    "history.empty": "No uploads yet — choose a photo above.",
    "history.clear": "Clear all",
    "history.confirmClear": "Delete all saved uploads from this browser?",
    "history.delete": "Delete this upload",
    "history.reopen": "Reopen this upload",
    "history.objects": "objects",
    "history.degraded": "Storage is blocked here; uploads are kept for this session only.",
    "langButton": "中文",
    "docTitle": "Vestra · Detect every object in your photo",
  },
  zh: {
    "nav.demo": "在线演示",
    "nav.how": "工作原理",
    "hero.eyebrow": "80 类日常物体 · 浏览器本地运行",
    "hero.title": "上传一张照片，<br /><span class=\"grad\">看清里面的每样东西。</span>",
    "hero.lede": "上传任意照片，Vestra 会为识别到的每个物体画出边框——人、汽车、杯子、笔记本电脑、狗、椅子等等。51 MB 的模型通过 WebAssembly 在你的 CPU 上运行，图片不会上传到服务器。",
    "stats.classes": "可识别日常类别",
    "stats.model": "模型大小",
    "stats.speed": "浏览器单图耗时",
    "stats.upload": "上传到服务器的图片",
    "demo.choose": "选择或拖入一张照片",
    "status.loading": "模型加载中…",
    "status.ready": "模型就绪 · 本地推理",
    "status.error": "模型加载失败，请检查网络后刷新",
    "drop.title": "点击选择图片，或直接拖进来",
    "drop.sub": "支持 JPG / PNG / WebP，任意尺寸，内部会缩放到 480 像素",
    "controls.confidence": "置信度阈值",
    "samples.title": "或者试试示例场景",
    "result.title": "识别到的物体",
    "result.empty": "上传照片或选择示例开始",
    "result.found": "个物体",
    "how.title": "它是怎么跑起来的",
    "how.1.title": "浏览器内预处理",
    "how.1.text": "图片在本地保持比例缩放到 480×480 并归一化，像素不会离开设备。",
    "how.2.title": "WASM 上的 YOLO11n",
    "how.2.text": "开放词表检测器通过 ONNX Runtime Web 运行，笔记本 CPU 上约 1 秒一张。",
    "how.3.title": "画框、标签、置信度",
    "how.3.text": "预测结果经过解码与按类别的非极大值抑制，再为每个物体画出边框和置信度。",
    "footer.note": "Vestra · 80 类物体检测 · YOLO11n + ONNX Runtime Web",
    "footer.source": "源码",
    "footer.readme": "说明文档",
    "latency": "推理 {ms} 毫秒",
    "mode.fast": "快速 · COCO 80 类",
    "mode.full": "完整 · 191 类",
    "status.loadingFull": "正在加载 191 类模型…",
    "status.fullFailed": "191 类模型加载失败，已回退到快速模式",
    "history.title": "你的上传记录",
    "history.empty": "还没有上传记录——先在上方选一张照片。",
    "history.clear": "全部清空",
    "history.confirmClear": "删除本浏览器里保存的所有上传照片？",
    "history.delete": "删除这张照片",
    "history.reopen": "重新打开这张照片",
    "history.objects": "个目标",
    "history.degraded": "当前环境禁止本地存储，上传记录仅在本次会话可见。",
    "langButton": "English",
    "docTitle": "Vestra · 识别照片里的每个物体",
  },
};

const state = {
  lang: "en",
  session: null,
  coco: null,
  ready: false,
  busy: false,
  mode: 'fast',
  image: null,
  detections: [],
  elapsed: null,
  history: [],
  storageOk: true,
  historyUrls: [],
};

const el = {
  status: document.getElementById("status"),
  latency: document.getElementById("latency"),
  canvas: document.getElementById("canvas"),
  empty: document.getElementById("empty"),
  objects: document.getElementById("objects"),
  count: document.getElementById("count"),
  samples: document.getElementById("samples"),
  dropzone: document.getElementById("dropzone"),
  file: document.getElementById("file"),
  conf: document.getElementById("conf"),
  confValue: document.getElementById("conf-value"),
  langToggle: document.getElementById("lang-toggle"),
  mode: document.getElementById("mode-toggle"),
  historyGrid: document.getElementById("history-grid"),
  historyEmpty: document.getElementById("history-empty"),
  historyNote: document.getElementById("history-note"),
  historyClear: document.getElementById("history-clear"),
};

function t(key, vars = {}) {
  let text = (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
  Object.entries(vars).forEach(([k, v]) => { text = text.replace(`{${k}}`, v); });
  return text;
}

function classLabel(id) {
  const name = CLASS_EN[id] || "";
  return state.lang === "zh" ? `${CLASS_ZH[name] || name}` : name;
}

function applyLanguage() {
  document.documentElement.lang = state.lang === "zh" ? "zh-CN" : "en";
  document.title = t("docTitle");
  document.querySelectorAll("[data-i18n]").forEach((node) => { node.textContent = t(node.dataset.i18n); });
  document.querySelectorAll("[data-i18n-html]").forEach((node) => { node.innerHTML = t(node.dataset.i18nHtml); });
  el.langToggle.textContent = t("langButton");
  renderHistory();
  if (state.ready) setStatus(t("status.ready"), "ready");
  if (state.elapsed !== null) el.latency.textContent = t("latency", { ms: state.elapsed.toFixed(1) });
  renderObjects(state.detections);
  drawScene();
}

function setStatus(text, kind = "") {
  el.status.textContent = text;
  el.status.className = `status ${kind}`.trim();
}

function ensureOrt() {
  if (window.ort) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://unpkg.com/onnxruntime-web@1.23.0/dist/ort.min.js";
    script.onload = resolve;
    script.onerror = reject;
    document.head.appendChild(script);
  });
}

async function loadClasses() {
  const [en, zh, map] = await Promise.all([
    fetch("assets/classes.json").then((r) => r.json()),
    fetch("assets/classes_zh.json").then((r) => r.json()),
    fetch("assets/coco_map.json").then((r) => r.json()),
  ]);
  CLASS_EN = en;
  CLASS_ZH = zh;
  COCO_MAP = map;
}

async function init() {
  try {
    await ensureOrt();
    await loadClasses();
    await loadHistory();
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/";
    state.session = await ort.InferenceSession.create("assets/coco.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    state.mode = "fast";
    state.ready = true;
    setStatus(t("status.ready"), "ready");
    if (el.mode) el.mode.textContent = t("mode.fast");
  } catch (error) {
    setStatus(`${t("status.error")} (${(error && error.message) || error})`, "error");
  }
}

async function loadFullModel() {
  if (state.mode === "full") return;
  setStatus(t("status.loadingFull"), "");
  try {
    state.session = await ort.InferenceSession.create("assets/omni191.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    state.mode = "full";
    if (el.mode) el.mode.textContent = t("mode.full");
    setStatus(t("status.ready"), "ready");
  } catch (error) {
    console.error(error);
    setStatus(t("status.fullFailed"), "error");
  }
}

function letterbox(image, size = 480) {
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#727272";
  ctx.fillRect(0, 0, size, size);

  const scale = size / Math.max(image.width, image.height);
  const newW = Math.round(image.width * scale);
  const newH = Math.round(image.height * scale);
  const padX = (size - newW) / 2;
  const padY = (size - newH) / 2;
  ctx.drawImage(image, padX, padY, newW, newH);

  const data = ctx.getImageData(0, 0, size, size).data;
  const pixels = new Float32Array(3 * size * size);
  const area = size * size;
  for (let i = 0; i < area; i += 1) {
    pixels[i] = data[i * 4] / 255;
    pixels[area + i] = data[i * 4 + 1] / 255;
    pixels[2 * area + i] = data[i * 4 + 2] / 255;
  }
  return { tensor: new ort.Tensor("float32", pixels, [1, 3, size, size]), scale, padX, padY };
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0]);
  const y1 = Math.max(a[1], b[1]);
  const x2 = Math.min(a[2], b[2]);
  const y2 = Math.min(a[3], b[3]);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

function decode(output, scale, padX, padY, threshold, iouThreshold) {
  const anchors = output.dims[2];
  const channels = output.dims[1];
  const data = output.data;
  const candidates = [];

  for (let i = 0; i < anchors; i += 1) {
    let best = 0;
    let bestScore = 0;
    for (let c = 4; c < channels; c += 1) {
      const score = data[c * anchors + i];
      if (score > bestScore) { bestScore = score; best = c - 4; }
    }
    if (bestScore < threshold) continue;

    const cx = data[i];
    const cy = data[anchors + i];
    const w = data[anchors * 2 + i];
    const h = data[anchors * 3 + i];
    candidates.push({
      cls: best,
      score: bestScore,
      box: [
        (cx - w / 2 - padX) / scale,
        (cy - h / 2 - padY) / scale,
        (cx + w / 2 - padX) / scale,
        (cy + h / 2 - padY) / scale,
      ],
    });
  }

  const kept = [];
  const byClass = new Map();
  candidates.sort((a, b) => b.score - a.score);
  for (const candidate of candidates) {
    const list = byClass.get(candidate.cls) || [];
    if (list.every((other) => iou(candidate.box, other.box) <= iouThreshold)) {
      list.push(candidate);
      byClass.set(candidate.cls, list);
      kept.push(candidate);
    }
  }
  return kept.slice(0, 100);
}

function stageSize(image) {
  const maxW = 900;
  const scale = Math.min(1, maxW / image.width);
  return { width: Math.round(image.width * scale), height: Math.round(image.height * scale) };
}

function drawScene() {
  const ctx = el.canvas.getContext("2d");
  if (!state.image) return;
  const { width, height } = stageSize(state.image);
  el.canvas.width = width;
  el.canvas.height = height;
  ctx.drawImage(state.image, 0, 0, width, height);
  if (state.image.width === 0) return;

  const scaleX = width / state.image.width;
  const scaleY = height / state.image.height;
  ctx.font = "600 14px 'Segoe UI', system-ui, sans-serif";
  ctx.textBaseline = "top";

  for (const detection of state.detections) {
    const [x1, y1, x2, y2] = detection.box;
    const color = COLORS[detection.cls % COLORS.length];
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.strokeRect(x1 * scaleX, y1 * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);

    const label = `${classLabel(detection.cls)} ${detection.score.toFixed(2)}`;
    const padding = 5;
    const textWidth = ctx.measureText(label).width;
    const labelX = Math.max(0, x1 * scaleX);
    const labelY = Math.max(0, y1 * scaleY - 24);
    ctx.fillStyle = color;
    ctx.fillRect(labelX, labelY, textWidth + padding * 2, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(label, labelX + padding, labelY + 3);
  }
}

function renderObjects(detections) {
  el.objects.innerHTML = "";
  if (!detections || detections.length === 0) return;
  const grouped = new Map();
  for (const detection of detections) {
    const entry = grouped.get(detection.cls) || { count: 0, best: 0 };
    entry.count += 1;
    entry.best = Math.max(entry.best, detection.score);
    grouped.set(detection.cls, entry);
  }
  [...grouped.entries()]
    .sort((a, b) => b[1].count - a[1].count || b[1].best - a[1].best)
    .forEach(([cls, info]) => {
      const li = document.createElement("li");
      li.className = "object-row";
      li.innerHTML = `
        <span class="swatch" style="background:${COLORS[cls % COLORS.length]}"></span>
        <span class="object-name">${classLabel(cls)}${info.count > 1 ? ` × ${info.count}` : ""}</span>
        <span class="object-score">${info.best.toFixed(2)}</span>`;
      el.objects.appendChild(li);
    });
}

async function run(image, { cache = true } = {}) {
  if (!state.ready || state.busy || !image) return;
  state.busy = true;
  try {
    if (cache) state.image = image;
    const threshold = parseFloat(el.conf.value);
    const input = letterbox(image, state.mode === "full" ? 480 : 640);
    const started = performance.now();
    const output = await state.session.run({ images: input.tensor });
    const elapsed = performance.now() - started;

    let detections = decode(output.output0, input.scale, input.padX, input.padY, threshold, 0.45);
    if (state.mode === "fast") {
      detections = detections
        .map((d) => ({ ...d, cls: COCO_MAP[d.cls] }))
        .filter((d) => typeof d.cls === "number");
    }
    detections.sort((a, b) => b.score - a.score);
    state.detections = detections;
    state.elapsed = elapsed;
    el.latency.textContent = t("latency", { ms: elapsed.toFixed(1) });
    el.count.textContent = detections.length;
    el.empty.style.display = "none";
    drawScene();
    renderObjects(detections);
  } catch (error) {
    console.error(error);
    setStatus(t("status.error"), "error");
  } finally {
    state.busy = false;
  }
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const image = new Image();
    image.onload = () => resolve(image);
    image.onerror = reject;
    image.src = src;
  });
}

async function buildSamples() {
  try {
    const response = await fetch("assets/samples.json");
    const items = await response.json();
    el.samples.innerHTML = "";
    items.forEach((item) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "sample";
      button.title = item.name;
      button.setAttribute("aria-label", item.name);
      const img = document.createElement("img");
      img.src = `assets/samples/${item.file}`;
      img.alt = item.name;
      img.loading = "lazy";
      button.appendChild(img);
      button.addEventListener("click", async () => {
        el.samples.querySelectorAll(".sample").forEach((node) => node.classList.remove("active"));
        button.classList.add("active");
        const image = await loadImage(img.src);
        state.image = image;
        run(image);
      });
      el.samples.appendChild(button);
    });
  } catch (error) {
    console.error(error);
  }
}


const HISTORY_DB = "vestra-history";
const HISTORY_STORE = "uploads";
const HISTORY_LIMIT = 24;
let historyDB = null;

function openHistoryDB() {
  return new Promise((resolve, reject) => {
    if (!("indexedDB" in window)) { reject(new Error("indexedDB unavailable")); return; }
    const request = indexedDB.open(HISTORY_DB, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(HISTORY_STORE, { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function historyRequest(mode, action) {
  return new Promise((resolve, reject) => {
    if (!historyDB) { reject(new Error("no history db")); return; }
    const tx = historyDB.transaction(HISTORY_STORE, mode);
    const request = action(tx.objectStore(HISTORY_STORE));
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function loadHistory() {
  try {
    historyDB = await openHistoryDB();
    const rows = await historyRequest("readonly", (store) => store.getAll());
    state.history = (rows || []).sort((a, b) => b.ts - a.ts);
    state.storageOk = true;
  } catch (error) {
    historyDB = null;
    state.storageOk = false;
    state.history = state.history || [];
  }
  renderHistory();
}

function downscale(image, max = 720) {
  const scale = Math.min(1, max / Math.max(image.width, image.height));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.82));
}

async function archiveUpload(image) {
  try {
    const blob = await downscale(image);
    const record = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      ts: Date.now(),
      blob,
      detections: state.detections.map((d) => ({ box: d.box, score: d.score, cls: d.cls })),
      mode: state.mode,
      latency: state.elapsed,
    };
    state.history.unshift(record);
    if (state.history.length > HISTORY_LIMIT) {
      const removed = state.history.splice(HISTORY_LIMIT);
      if (historyDB) for (const item of removed) {
        try { await historyRequest("readwrite", (store) => store.delete(item.id)); } catch (error) { /* best effort */ }
      }
    }
    if (historyDB) {
      await historyRequest("readwrite", (store) => store.put(record));
    } else {
      state.storageOk = false;
    }
  } catch (error) {
    console.warn("history write failed", error);
    state.storageOk = false;
  }
  renderHistory();
}

function formatTime(ts) {
  const date = new Date(ts);
  return `${date.getMonth() + 1}/${date.getDate()} ${String(date.getHours()).padStart(2, "0")}:${String(date.getMinutes()).padStart(2, "0")}`;
}

function renderHistory() {
  if (!el.historyGrid) return;
  state.historyUrls.forEach((url) => URL.revokeObjectURL(url));
  state.historyUrls = [];
  el.historyGrid.innerHTML = "";
  el.historyEmpty.style.display = state.history.length ? "none" : "block";
  el.historyNote.textContent = state.storageOk ? "" : t("history.degraded");
  el.historyClear.disabled = state.history.length === 0;

  for (const record of state.history) {
    const url = URL.createObjectURL(record.blob);
    state.historyUrls.push(url);
    const card = document.createElement("article");
    card.className = "history-card";
    const count = record.detections.length;
    card.innerHTML = `
      <button class="history-open" type="button" title="${t("history.reopen")}">
        <img src="${url}" alt="" loading="lazy" />
      </button>
      <div class="history-meta">
        <span>${count} ${t("history.objects")}</span>
        <span>${formatTime(record.ts)}</span>
        <button class="history-delete" type="button" aria-label="${t("history.delete")}">×</button>
      </div>`;
    card.querySelector(".history-open").addEventListener("click", async () => {
      const image = await loadImage(url);
      state.image = image;
      state.detections = record.detections;
      state.elapsed = record.latency || null;
      el.count.textContent = String(record.detections.length);
      el.latency.textContent = record.latency ? t("latency", { ms: record.latency.toFixed(1) }) : "—";
      el.empty.style.display = "none";
      drawScene();
      renderObjects(record.detections);
      document.getElementById("demo").scrollIntoView({ behavior: "smooth", block: "start" });
    });
    card.querySelector(".history-delete").addEventListener("click", async () => {
      state.history = state.history.filter((item) => item.id !== record.id);
      if (historyDB) {
        try { await historyRequest("readwrite", (store) => store.delete(record.id)); } catch (error) { /* best effort */ }
      }
      renderHistory();
    });
    el.historyGrid.appendChild(card);
  }
}

async function clearHistory() {
  if (!state.history.length) return;
  if (!window.confirm(t("history.confirmClear"))) return;
  state.history = [];
  if (historyDB) {
    try { await historyRequest("readwrite", (store) => store.clear()); } catch (error) { /* best effort */ }
  }
  renderHistory();
}

function bindEvents() {
  el.file.addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    try {
      const image = await loadImage(url);
      state.image = image;
      el.samples.querySelectorAll(".sample").forEach((node) => node.classList.remove("active"));
      await run(image);
      await archiveUpload(image);
    } finally {
      URL.revokeObjectURL(url);
      el.file.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((name) => el.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    el.dropzone.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach((name) => el.dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    el.dropzone.classList.remove("drag");
  }));
  el.dropzone.addEventListener("drop", async (event) => {
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (!file) return;
    const image = await loadImage(URL.createObjectURL(file));
    state.image = image;
    await run(image);
    await archiveUpload(image);
  });

  let timer = null;
  el.conf.addEventListener("input", () => {
    el.confValue.textContent = parseFloat(el.conf.value).toFixed(2);
    if (!state.image) return;
    clearTimeout(timer);
    timer = setTimeout(() => run(state.image, { cache: false }), 120);
  });

  if (el.mode) el.mode.addEventListener("click", () => { if (state.mode === "fast") loadFullModel(); });

  if (el.historyClear) el.historyClear.addEventListener("click", clearHistory);

  el.langToggle.addEventListener("click", () => {
    state.lang = state.lang === "en" ? "zh" : "en";
    applyLanguage();
  });
}

applyLanguage();
bindEvents();
buildSamples();
init();