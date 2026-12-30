// SPDX-License-Identifier: AGPL-3.0-or-later
// Run with node --test tests/test_vcore.js (no model or npm install needed).
const test = require("node:test");
const assert = require("node:assert/strict");
const { decode } = require("../docs/vcore.js").VestraCore;

// Rows are [cx, cy, width, height, ...scores]. YOLO stores channels first.
function output(rows) {
  return {
    dims: [1, rows[0].length, rows.length],
    data: Float32Array.from(rows[0].flatMap((_, c) => rows.map(row => row[c]))),
  };
}

test("padding cannot take the last slot from a visible detection", () => {
  const raw = output([
    [20, 10, 8, 8, 0.99],
    [30, 45, 20, 10, 0.85],
  ]);
  const found = decode(raw, 1, 0, 25, 0.25, 0.45, 1, { width: 100, height: 50 });
  assert.deepEqual(found.map(d => d.box), [[20, 15, 40, 25]]);
});

test("clip before class-aware NMS, using the original portrait dimensions", () => {
  // The first two boxes have IoU 0.25 before clipping but identical visible areas.
  const raw = output([
    [20, 95, 20, 30, 0.9, 0],
    [27.5, 95, 5, 30, 0.8, 0],
    [27.5, 95, 5, 30, 0, 0.7],
    [75, 5, 10, 20, 0.6, 0],
  ]);
  const found = decode(raw, 0.5, 25, 0, 0.25, 0.45, 100, { width: 100, height: 200 });
  assert.deepEqual(found.map(d => [d.cls, d.box]), [
    [0, [0, 160, 10, 200]],
    [1, [0, 160, 10, 200]],
    [0, [90, 0, 100, 30]],
  ]);
});

test("discard degenerate boxes and non-finite values before clipping", () => {
  const raw = output([
    [40, 50, 0, 12, 0.9, 0],
    [40, 50, 12, -2, 0.9, 0],
    [40, 50, Infinity, 12, 0.9, 0],
    [NaN, 50, 12, 12, 0.9, 0],
    [40, 50, 12, 12, Infinity, 0],
    [40, 50, 12, 12, 0.9, NaN],
  ]);
  assert.deepEqual(decode(raw, 1, 0, 25, 0.25, 0.45, 100, { width: 100, height: 50 }), []);
});

const { fuseDetail } = require("../docs/vcore.js").VestraCore;

test("Detail restores mirrored coordinates and averages scores before filtering", () => {
  const base = [{ cls: 12, box: [10, 0, 30, 20], score: 0.2 }];
  const mirror = [{ cls: 12, box: [66, 0, 86, 20], score: 0.6 }];
  const before = JSON.stringify([base, mirror]);
  const [d] = fuseDetail(base, mirror, 100, 0.25);
  assert.equal(d.cls, 12);
  assert.deepEqual(d.box.map(Math.round), [13, 0, 33, 20]);
  // Mean confidence 0.4, IoU 2/3, agreement weight 5/6.
  assert.ok(Math.abs(d.score - 1 / 3) < 1e-9);
  assert.deepEqual(fuseDetail(base, mirror, 100, 0.35), []);
  assert.equal(JSON.stringify([base, mirror]), before);
});

test("Detail cannot reuse a mirror box for two neighbors", () => {
  const base = [
    { cls: 0, box: [10, 0, 30, 20], score: 0.6 },
    { cls: 0, box: [22, 0, 42, 20], score: 0.5 },
  ];
  const mirror = [{ cls: 0, box: [64, 0, 84, 20], score: 0.8 }];
  const found = fuseDetail(base, mirror, 100, 0.25);
  assert.equal(found.length, 1);
  assert.ok(found[0].box[0] < 16);
});

test("different classes vote separately, even at the same location", () => {
  const base = [{ cls: 0, box: [0, 5, 20, 30], score: 0.6 }];
  const mirror = [{ cls: 1, box: [80, 5, 100, 30], score: 0.8 }];
  assert.deepEqual(fuseDetail(base, mirror, 100, 0.25).map(d => [d.cls, d.box]),
    [[1, [0, 5, 20, 30]]]);
  assert.deepEqual(fuseDetail(base, mirror, 100, 0.2).map(d => d.cls), [1, 0]);
  assert.deepEqual(fuseDetail([], [], 100, 0.05), []);
});

test("Detail suppresses residual duplicates and caps the combined result", () => {
  // IoU 0.48 is below the pairing threshold but above the final NMS threshold.
  const base = [{ cls: 4, box: [0, 0, 37, 20], score: 0.9 }];
  const mirror = [{ cls: 4, box: [50, 0, 87, 20], score: 0.8 }];
  const kept = fuseDetail(base, mirror, 100, 0.25);
  assert.equal(kept.length, 1);
  assert.deepEqual(kept[0].box, base[0].box);
  const many = Array.from({ length: 60 }, (_, i) => ({
    cls: 1, box: [i, 0, i + 1, 1], score: 0.9,
  }));
  assert.equal(fuseDetail(many, many, 200, 0.25).length, 100);
});
