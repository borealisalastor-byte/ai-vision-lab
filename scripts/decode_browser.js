// SPDX-License-Identifier: AGPL-3.0-or-later
// JSON Lines bridge for evaluate_browser.py. Use the Studio decoder for both arms.
const readline = require("node:readline");
const core = require("../docs/vcore.js").VestraCore;
const classMap = require("../docs/assets/coco_map.json");

function predict({ width, height, views }) {
  const decode = (v, threshold) => core.mapClasses(
    core.decode(v, v.scale, v.padX, v.padY, threshold, 0.45, 100, { width, height }),
    classMap
  );
  const fast = decode(views[0], 0.25);
  const detail = core.fuseDetail(decode(views[0], 0.05), decode(views[1], 0.05), width, 0.25);
  return [fast, detail].map(boxes => boxes.map(({ cls, score, box }) => ({ class_id: cls, score, box })));
}

readline.createInterface({ input: process.stdin }).on("line", line => {
  console.log(JSON.stringify(predict(JSON.parse(line))));
});
