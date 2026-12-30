/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Vestra core: pure math + tracking, shared by the page and the detection worker.
   No DOM assumptions beyond canvas creation, no ONNX import. */
(function (global) {
  "use strict";

  var COLORS = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6", "#06b6d4",
    "#eab308", "#14b8a6", "#d946ef", "#22c55e", "#f97316", "#64748b"];

  function colorFor(cls) { return COLORS[Math.abs(cls) % COLORS.length]; }

  function iou(a, b) {
    var x1 = Math.max(a[0], b[0]);
    var y1 = Math.max(a[1], b[1]);
    var x2 = Math.min(a[2], b[2]);
    var y2 = Math.min(a[3], b[3]);
    var inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    var union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return union > 0 ? inter / union : 0;
  }

  /** Draw a source (image or video frame) into a size x size letterboxed canvas. */
  function letterbox(source, size, mirror) {
    var canvas = document.createElement("canvas");
    canvas.width = size;
    canvas.height = size;
    var ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.fillStyle = "#727272";
    ctx.fillRect(0, 0, size, size);
    var sw = source.videoWidth || source.width || size;
    var sh = source.videoHeight || source.height || size;
    var scale = size / Math.max(sw, sh);
    var w = Math.round(sw * scale);
    var h = Math.round(sh * scale);
    var padX = (size - w) / 2;
    var padY = (size - h) / 2;
    if (mirror) {
      ctx.translate(size, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(source, padX, padY, w, h);
    return { canvas: canvas, ctx: ctx, scale: scale, padX: padX, padY: padY, width: sw, height: sh };
  }

  /** RGBA bytes -> NCHW float tensor data in [0,1]. */
  function rgbaToTensor(rgba, size) {
    var area = size * size;
    var out = new Float32Array(3 * area);
    for (var i = 0; i < area; i += 1) {
      out[i] = rgba[i * 4] / 255;
      out[area + i] = rgba[i * 4 + 1] / 255;
      out[2 * area + i] = rgba[i * 4 + 2] / 255;
    }
    return out;
  }

  /**
   * Decode a YOLO-style (1, 4 + classes, anchors) output into image-space boxes.
   * Pass the original frame bounds (width, height) to exclude letterbox padding.
   * Returns [{cls, score, box:[x1,y1,x2,y2]}] sorted by score.
   */
  function decode(output, scale, padX, padY, confThreshold, iouThreshold, maxDetections, bounds) {
    var width = bounds && bounds.width != null ? bounds.width : Infinity;
    var height = bounds && bounds.height != null ? bounds.height : Infinity;
    var dims = output.dims;
    var channels = dims[1];
    var anchors = dims[2];
    var data = output.data;
    var candidates = [];
    for (var i = 0; i < anchors; i += 1) {
      var best = 0;
      var bestScore = 0;
      for (var c = 4; c < channels; c += 1) {
        var score = data[c * anchors + i];
        if (!Number.isFinite(score)) { bestScore = NaN; break; }
        if (score > bestScore) { bestScore = score; best = c - 4; }
      }
      if (!Number.isFinite(bestScore) || bestScore < confThreshold) continue;
      var cx = data[i];
      var cy = data[anchors + i];
      var w = data[anchors * 2 + i];
      var h = data[anchors * 3 + i];
      if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(w) || !Number.isFinite(h)) continue;

      // Only visible pixels should affect IoU or count toward the detection limit.
      var x1 = Math.max(0, (cx - w / 2 - padX) / scale);
      var y1 = Math.max(0, (cy - h / 2 - padY) / scale);
      var x2 = Math.min(width, (cx + w / 2 - padX) / scale);
      var y2 = Math.min(height, (cy + h / 2 - padY) / scale);
      if (x2 <= x1 || y2 <= y1) continue;
      candidates.push({ cls: best, score: bestScore, box: [x1, y1, x2, y2] });
    }

    return suppress(candidates, iouThreshold, maxDetections);
  }

  function suppress(candidates, iouThreshold, maxDetections) {
    candidates.sort(function (a, b) { return b.score - a.score; });
    var kept = [];
    var byClass = {};
    for (var k = 0; k < candidates.length; k += 1) {
      var cand = candidates[k];
      var list = byClass[cand.cls] || [];
      var ok = true;
      for (var j = 0; j < list.length; j += 1) {
        if (iou(cand.box, list[j].box) > iouThreshold) { ok = false; break; }
      }
      if (!ok) continue;
      list.push(cand);
      byClass[cand.cls] = list;
      kept.push(cand);
      if (kept.length >= (maxDetections || 100)) break;
    }
    return kept;
  }

  /** Combine score-sorted detections from the original and a mirrored photo. */
  function fuseDetail(base, mirrored, width, threshold) {
    var other = mirrored.map(function (d) {
      var b = d.box;
      return { cls: d.cls, score: d.score, box: [width - b[2], b[1], width - b[0], b[3]] };
    });
    var used = new Set();
    var candidates = [];

    // A missing view votes zero. Scale the mean by agreement, from 0.75
    // at the match boundary (or no match) to 1 for identical boxes.
    var minOverlap = 0.5;
    function add(first, second, overlap) {
      var total = first.score + (second ? second.score : 0);
      var score = (total / 2) * ((1 + overlap) / 2);
      if (score < threshold) return;
      var box = second ? first.box.map(function (x, i) {
        return (x * first.score + second.box[i] * second.score) / total;
      }) : first.box.slice();
      candidates.push({ cls: first.cls, score: score, box: box });
    }

    base.forEach(function (d) {
      var best = null;
      var overlap = minOverlap;
      other.forEach(function (e) {
        if (d.cls !== e.cls || used.has(e)) return;
        var value = iou(d.box, e.box);
        if (value >= overlap) { best = e; overlap = value; }
      });
      if (best) used.add(best);
      add(d, best, overlap);
    });
    other.forEach(function (e) {
      if (!used.has(e)) add(e, null, minOverlap);
    });
    return suppress(candidates, 0.45, 100);
  }

  /** Map COCO class indices onto the 191-class label space (fast mode). */
  function mapClasses(detections, classMap) {
    var out = [];
    for (var i = 0; i < detections.length; i += 1) {
      var mapped = classMap[detections[i].cls];
      if (typeof mapped === "number") {
        out.push({ cls: mapped, score: detections[i].score, box: detections[i].box });
      }
    }
    return out;
  }

  /**
   * Lightweight multi-object tracker: constant-velocity prediction + class-aware
   * greedy IoU matching. Same lifecycle as the Python SORT implementation
   * (tentative -> confirmed -> retired after maxAge missed detections).
   */
  function Tracker(options) {
    options = options || {};
    this.iouThreshold = options.iou || 0.3;
    this.maxAge = options.maxAge || 10;
    this.minHits = options.minHits || 3;
    this.trailLength = options.trail || 40;
    this.nextId = 1;
    this.tracks = [];
    this.lastTime = 0;
  }

  Tracker.prototype.reset = function () {
    this.nextId = 1;
    this.tracks = [];
    this.lastTime = 0;
  };

  Tracker.prototype.predict = function (dtSeconds) {
    for (var i = 0; i < this.tracks.length; i += 1) {
      var t = this.tracks[i];
      if (!t.velocity) continue;
      var dx = t.velocity[0] * dtSeconds;
      var dy = t.velocity[1] * dtSeconds;
      t.box = [t.box[0] + dx, t.box[1] + dy, t.box[2] + dx, t.box[3] + dy];
    }
  };

  Tracker.prototype.update = function (detections, now) {
    var time = now || (typeof performance !== "undefined" ? performance.now() : Date.now());
    var dt = this.lastTime ? Math.min(0.5, Math.max(0.001, (time - this.lastTime) / 1000)) : 0;
    this.lastTime = time;

    var i, j, t;
    for (i = 0; i < this.tracks.length; i += 1) {
      t = this.tracks[i];
      t.age += 1;
      t.timeSinceUpdate += 1;
      if (t.velocity) {
        var dx = t.velocity[0] * dt;
        var dy = t.velocity[1] * dt;
        t.box = [t.box[0] + dx, t.box[1] + dy, t.box[2] + dx, t.box[3] + dy];
      }
    }

    var pairs = [];
    for (i = 0; i < this.tracks.length; i += 1) {
      for (j = 0; j < detections.length; j += 1) {
        if (this.tracks[i].cls !== detections[j].cls) continue;
        var overlap = iou(this.tracks[i].box, detections[j].box);
        if (overlap >= this.iouThreshold) pairs.push({ t: i, d: j, v: overlap });
      }
    }
    pairs.sort(function (a, b) { return b.v - a.v; });

    var usedTracks = {};
    var usedDets = {};
    for (i = 0; i < pairs.length; i += 1) {
      var pair = pairs[i];
      if (usedTracks[pair.t] || usedDets[pair.d]) continue;
      usedTracks[pair.t] = true;
      usedDets[pair.d] = true;

      t = this.tracks[pair.t];
      var det = detections[pair.d];
      var prev = t.center || [(t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2];
      var next = [(det.box[0] + det.box[2]) / 2, (det.box[1] + det.box[3]) / 2];
      if (dt > 0) {
        var vx = (next[0] - prev[0]) / dt;
        var vy = (next[1] - prev[1]) / dt;
        t.velocity = t.velocity
          ? [0.65 * t.velocity[0] + 0.35 * vx, 0.65 * t.velocity[1] + 0.35 * vy]
          : [vx, vy];
      }
      t.box = det.box;
      t.center = next;
      t.score = t.score * 0.4 + det.score * 0.6;
      t.hits += 1;
      t.timeSinceUpdate = 0;
      t.trail.push(next);
      if (t.trail.length > this.trailLength) t.trail.shift();
      if (!t.confirmed && t.hits >= this.minHits) t.confirmed = true;
    }

    for (j = 0; j < detections.length; j += 1) {
      if (usedDets[j]) continue;
      var box = detections[j].box;
      var centre = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];
      this.tracks.push({
        id: this.nextId++,
        cls: detections[j].cls,
        box: box,
        center: centre,
        velocity: null,
        score: detections[j].score,
        hits: 1,
        age: 1,
        timeSinceUpdate: 0,
        confirmed: this.minHits <= 1,
        trail: [centre],
      });
    }

    var kept = [];
    for (i = 0; i < this.tracks.length; i += 1) {
      t = this.tracks[i];
      if (t.timeSinceUpdate > this.maxAge) continue;
      if (!t.confirmed && t.timeSinceUpdate > 0) continue;
      kept.push(t);
    }
    this.tracks = kept;

    return this.tracks.filter(function (track) {
      return track.confirmed && track.timeSinceUpdate === 0;
    });
  };

  global.VestraCore = {
    COLORS: COLORS,
    colorFor: colorFor,
    iou: iou,
    letterbox: letterbox,
    rgbaToTensor: rgbaToTensor,
    decode: decode,
    fuseDetail: fuseDetail,
    mapClasses: mapClasses,
    Tracker: Tracker,
  };
})(typeof self !== "undefined" ? self : this);
