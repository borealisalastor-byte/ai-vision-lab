# SPDX-License-Identifier: AGPL-3.0-or-later
"""Can scene context reduce false alarms on real photographs?

Install numpy, Pillow and onnxruntime, fetch both Vestra weights, then unpack
https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
and run python scripts/real_precision.py /path/to/coco128

This pilot uses COCO train2017 images. Pretraining overlap is possible.
Only the 32 mapped categories count. The three splits isolate post-processing
by image, with no claim of scene independence or detector generalization.
Use the original hybrid detector at 480/640 with proposals >= .15. Compare
score cuts on that shared candidate set. Same-class matching uses IoU >= .50.
Select maximum development TP at >=90% precision (at least 15 predictions).
A missing selection means the operating requirement was unmet. Never pick
a threshold on test. The bootstrap resamples test photos with a fixed fit.

Reference run (seed 17, 64 fit / 32 development / 32 test):
147 test objects. Raw .25 gave TP/FP/FN 80/12/67. Development selected
raw .40, giving 70/3/77. This sacrifices recall. Calibration reduced Brier
from .1808 to .1301. MRF Brier was .1315. Context minus calibration micro
AP was -.00077 (paired image bootstrap 95% interval [-.00327, .00123]).
No clear gain from context. This does not evaluate the temporal filter.
Keep all settings fixed for independent validation on new photographs.
"""
import sys
from pathlib import Path
import random
import argparse
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scene_experiment import evaluate, detection_metrics, write_json
from scene_reasoning import Scene, SceneModel


def collect(root, out):
    from PIL import Image
    from detection.coco_map import COCO_TO_VESTRA as mapping
    from detection.hybrid import HybridDetector
    model = HybridDetector(ROOT/'models/omni191.onnx', ROOT/'models/coco.onnx', num_threads=2)
    paths = sorted((root/'images/train2017').glob('*.jpg'))
    if len(paths) != 128:
        raise ValueError('Expected 128 COCO128 photographs')
    rows = []
    for path in paths:
        with Image.open(path) as im:
            w, h = im.size
            boxes, _ = model.detect(im, .15, .45)
        truth = []
        label = root/'labels/train2017'/path.with_suffix('.txt').name
        for line in label.read_text().splitlines():
            c, x, y, bw, bh = map(float, line.split())
            if int(c) in mapping:
                truth.append(dict(class_id=mapping[int(c)], box=[
                    (x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h]))
        detections = [dict(class_id=d.class_id, box=list(d.box), score=d.score)
                      for d in boxes if d.class_id in mapping.values()
                      and d.box[2]>d.box[0] and d.box[3]>d.box[1]]
        rows.append(dict(image_id=path.name, group=path.stem, width=w, height=h,
                         detections=detections, truth=truth))
        if len(rows)%16 == 0:
            print(len(rows), flush=True)
    write_json(out/'candidates.json', dict(scenes=rows))


def run(rows, out):
    import numpy as np
    scenes = [Scene.from_dict(row) for row in rows]
    if len(scenes) != 128 or len({s.group for s in scenes}) != 128:
        raise ValueError('Expected 128 distinct groups')
    random.Random(17).shuffle(scenes)
    fit, dev, test = scenes[:64], scenes[64:96], scenes[96:]
    model = SceneModel.fit(fit, min_support=3)
    write_json(out/'model.json', model.to_dict())
    dev_scores = [model.score(s.detections, s.width, s.height) for s in dev]
    # Freeze the operating point before examining test outcomes.
    choices = []
    for variant in ('raw', 'calibrated', 'context'):
        scores = [r[variant] for r in dev_scores]
        for k in range(15, 100):
            m = detection_metrics(dev, scores, score_threshold=k/100)
            if m['selected'] >= 15 and m['precision_at_threshold'] >= .90:
                choices.append((m['matched'], m['precision_at_threshold'], -k, variant))
    chosen = max(choices, default=None)
    report = evaluate(model, test, score_threshold=.25)
    report['split'] = {key: [s.image_id for s in part]
                       for key, part in [('fit', fit), ('dev', dev), ('test', test)]}
    report['selection'] = None
    test_scores = [model.score(s.detections, s.width, s.height) for s in test]
    if chosen:
        n, precision, neg_k, variant = chosen
        threshold = -neg_k/100
        metrics = detection_metrics(test, [r[variant] for r in test_scores],
                                    score_threshold=threshold)
        report['selection'] = dict(variant=variant, threshold=threshold,
                                   development_tp=n, development_precision=precision, test=metrics)
    # Same sampled photos for both variants, including negative images.
    rng = np.random.default_rng(19)
    diffs = []
    for _ in range(1000):
        ids = rng.integers(len(test), size=len(test))
        subset = [test[i] for i in ids]
        if not any(s.truth for s in subset):
            continue
        ap = [detection_metrics(subset, [test_scores[i][v] for i in ids])['micro_ap']
              for v in ('calibrated', 'context')]
        diffs.append(ap[1]-ap[0])
    report['context_minus_calibrated_ap_ci95'] = np.quantile(diffs, [.025,.975]).tolist()
    write_json(out/'report.json', report)
    for v, m in report['variants'].items():
        print(v, {k:x for k,x in m.items() if k != 'reliability'})
    print(report['selection'], report['fitted_pairs'], report['active_edges'],
          report['context_minus_calibrated_ap_ci95'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/real-pilot'))
    args = parser.parse_args()
    collect(args.dataset, args.out)
    run(json.loads((args.out/'candidates.json').read_text())['scenes'], args.out)


if __name__ == '__main__':
    main()
