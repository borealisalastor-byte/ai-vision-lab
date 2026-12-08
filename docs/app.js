const CLASSES = [
  "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
  "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
];

const state = { session: null, ready: false, busy: false };

const el = {
  status: document.getElementById("status"),
  latency: document.getElementById("latency"),
  preview: document.getElementById("preview"),
  topLabel: document.getElementById("top-label"),
  topScore: document.getElementById("top-score"),
  bars: document.getElementById("bars"),
  samples: document.getElementById("samples"),
  dropzone: document.getElementById("dropzone"),
  file: document.getElementById("file"),
};

function setStatus(text, kind = "") {
  el.status.textContent = text;
  el.status.className = `status ${kind}`.trim();
}

function ensureOrt() {
  if (window.ort) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://unpkg.com/onnxruntime-web@1.19.2/dist/ort.min.js";
    script.onload = resolve;
    script.onerror = reject;
    document.head.appendChild(script);
  });
}

async function init() {
  try {
    await ensureOrt();
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.19.2/dist/";
    state.session = await ort.InferenceSession.create("assets/vestra.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    state.ready = true;
    setStatus("模型就绪 · 本地推理", "ready");
  } catch (error) {
    console.error(error);
    setStatus("模型加载失败，请检查网络后刷新", "error");
  }
}

function preprocess(source) {
  const size = 28;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  const width = source.width || source.naturalWidth;
  const height = source.height || source.naturalHeight;
  const side = Math.min(width, height);
  const sx = (width - side) / 2;
  const sy = (height - side) / 2;
  ctx.drawImage(source, sx, sy, side, side, 0, 0, size, size);

  const { data } = ctx.getImageData(0, 0, size, size);
  const pixels = new Float32Array(size * size);
  let sum = 0;
  for (let i = 0; i < size * size; i += 1) {
    const r = data[i * 4];
    const g = data[i * 4 + 1];
    const b = data[i * 4 + 2];
    const value = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    pixels[i] = value;
    sum += value;
  }

  const mean = sum / pixels.length;
  if (mean > 0.5) {
    for (let i = 0; i < pixels.length; i += 1) pixels[i] = 1 - pixels[i];
  }

  return { pixels, canvas };
}

function drawPreview(processedCanvas) {
  const ctx = el.preview.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  ctx.clearRect(0, 0, el.preview.width, el.preview.height);
  ctx.drawImage(processedCanvas, 0, 0, el.preview.width, el.preview.height);
}

function renderResult(probs) {
  const ranked = Array.from(probs)
    .map((score, index) => ({ score, index }))
    .sort((a, b) => b.score - a.score);

  const top = ranked[0];
  el.topLabel.textContent = CLASSES[top.index];
  el.topScore.textContent = `置信度 ${(top.score * 100).toFixed(2)}%`;

  el.bars.innerHTML = "";
  ranked.slice(0, 3).forEach((item, rank) => {
    const li = document.createElement("li");
    li.className = `bar-row${rank === 0 ? " top" : ""}`;
    li.innerHTML = `
      <span class="bar-name">${CLASSES[item.index]}</span>
      <span class="bar-track"><span class="bar-fill" style="width:${(item.score * 100).toFixed(1)}%"></span></span>
      <span class="bar-value">${(item.score * 100).toFixed(1)}%</span>`;
    el.bars.appendChild(li);
  });
}

async function predict(source) {
  if (!state.ready || state.busy) return;
  state.busy = true;
  try {
    const { pixels, canvas } = preprocess(source);
    drawPreview(canvas);

    const tensor = new ort.Tensor("float32", pixels, [1, 28, 28, 1]);
    const started = performance.now();
    const output = await state.session.run({ image: tensor });
    const elapsed = performance.now() - started;

    const probs = output.predictions.data;
    renderResult(probs);
    el.latency.textContent = `推理 ${elapsed.toFixed(1)} ms`;
  } catch (error) {
    console.error(error);
    setStatus("推理出错，请换一张图片试试", "error");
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
    const response = await fetch("assets/samples/labels.json");
    const items = await response.json();
    el.samples.innerHTML = "";
    items.forEach((item) => {
      const button = document.createElement("button");
      button.className = "sample";
      button.type = "button";
      button.title = `样例：${item.name}`;
      button.setAttribute("aria-label", `样例 ${item.name}`);
      const img = document.createElement("img");
      img.src = `assets/samples/${item.file}`;
      img.alt = item.name;
      img.loading = "lazy";
      button.appendChild(img);
      button.addEventListener("click", async () => {
        const image = await loadImage(img.src);
        predict(image);
      });
      el.samples.appendChild(button);
    });
  } catch (error) {
    console.error(error);
    el.samples.textContent = "样例加载失败";
  }
}

function bindUpload() {
  el.file.addEventListener("change", async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    try {
      const image = await loadImage(url);
      await predict(image);
    } finally {
      URL.revokeObjectURL(url);
      el.file.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((name) => {
    el.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      el.dropzone.classList.add("drag");
    });
  });
  ["dragleave", "drop"].forEach((name) => {
    el.dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      el.dropzone.classList.remove("drag");
    });
  });
  el.dropzone.addEventListener("drop", async (event) => {
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (!file) return;
    const image = await loadImage(URL.createObjectURL(file));
    predict(image);
  });
}

bindUpload();
buildSamples();
init();