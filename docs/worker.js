/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Detection worker: keeps WebAssembly inference off the main thread so the
   live view keeps painting at display refresh rate while frames are analysed. */
importScripts("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/ort.min.js");
importScripts("vcore.js");

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.0/dist/";

var current = { key: null, session: null };

function now() { return performance.now(); }

async function ensureSession(modelUrl) {
  if (current.key === modelUrl && current.session) return current.session;
  if (current.session) {
    try { await current.session.release(); } catch (error) { /* ignore */ }
    current.session = null;
    current.key = null;
  }
  current.session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  current.key = modelUrl;
  return current.session;
}

self.onmessage = async function (event) {
  var msg = event.data;
  if (msg.type === "init") {
    try {
      await ensureSession(msg.model);
      self.postMessage({ type: "ready", model: msg.model });
    } catch (error) {
      self.postMessage({ type: "error", stage: "init", message: String((error && error.message) || error) });
    }
    return;
  }

  if (msg.type === "frame") {
    var t0 = now();
    try {
      var session = await ensureSession(msg.model);
      var size = msg.size;
      var rgba = new Uint8ClampedArray(msg.buffer);
      var tensorData = VestraCore.rgbaToTensor(rgba, size);
      var tensor = new ort.Tensor("float32", tensorData, [1, 3, size, size]);
      var t1 = now();
      var results = await session.run({ images: tensor });
      var t2 = now();
      var output = results[Object.keys(results)[0]];
      var detections = VestraCore.decode(output, msg.scale, msg.padX, msg.padY, msg.conf, msg.iou, 100, msg);
      if (msg.mode === "fast") detections = VestraCore.mapClasses(detections, msg.classMap || {});
      var t3 = now();
      self.postMessage({
        type: "result",
        id: msg.id,
        detections: detections,
        timing: { tensor: t1 - t0, inference: t2 - t1, post: t3 - t2, total: t3 - t0 },
      });
    } catch (error) {
      self.postMessage({ type: "error", stage: "frame", message: String((error && error.message) || error) });
    }
  }
};