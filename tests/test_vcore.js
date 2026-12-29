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
