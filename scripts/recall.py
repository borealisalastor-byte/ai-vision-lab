# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional multi-view detection and COCO128 pilot. Run from repository root."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps
from detect import draw_detections
from detection.coco_map import COCO_TO_VESTRA
from detection.detector import Detector
from detection.hybrid import HybridDetector
from detection.postprocess import Detection
from scene_reasoning import iou, Scene
from scene_experiment import detection_metrics, write_json


def auxiliary(detector, image, mirror=False):
    boxes, _ = detector.detect(ImageOps.mirror(image) if mirror else image, .10, .45)
    result = []
    for d in boxes:
        x, y, right, bottom = d.box
        if d.class_id in COCO_TO_VESTRA and right > x and bottom > y:
            result.append(dict(box=[image.width-right, y, image.width-x, bottom] if mirror else list(d.box),
                               score=d.score, class_id=COCO_TO_VESTRA[d.class_id]))
    return result


def combine(raw, mirror, low=.225, high=.45):
    """Preserve strong boxes, then add weaker ones corroborated across views."""
    def agrees(a, b):
        return a['class_id'] == b['class_id'] and iou(a['box'], b['box']) >= .5

    accepted = [d for d in raw if d["score"] >= (high if d["class_id"] in COCO_TO_VESTRA.values() else .25)]
    for d in mirror:
        if d['score'] >= high and not any(agrees(d, a) for a in accepted):
            accepted.append(d)
    for d in raw:
        if low <= d['score'] < high and any(
                a['score'] >= low and agrees(d, a) for a in mirror):
            if not any(agrees(d, a) for a in accepted):
                accepted.append(d)
    return sorted(accepted, key=lambda d: -d['score'])


def consensus(raw, mirror, large, extra=None, *, low=.225, overlap=.50):
    """Count distinct supporting views, never duplicate boxes within a view."""
    mapped = set(COCO_TO_VESTRA.values())
    groups = [[d for d in raw if d['class_id'] in mapped], mirror, large]
    if extra is not None:
        groups.append(extra)
    proposals = [(d, i) for i, group in enumerate(groups) for d in group if d['score'] >= low]
    accepted = [d for d in raw if d['class_id'] not in mapped and d['score'] >= .25]
    for d, _ in sorted(proposals, key=lambda pair: -pair[0]['score']):
        def matches(other):
            return d['class_id'] == other['class_id'] and iou(d['box'], other['box']) >= overlap

        if any(matches(other) for other in accepted):
            continue
        support = {j for other, j in proposals if matches(other)}
        high, votes = (.50, 2) if extra is None else (.45, 3)
        if d['score'] >= high or len(support) >= votes:
            accepted.append(d)
    return sorted(accepted, key=lambda d: -d['score'])


# Each profile specifies the proposal threshold and spatial agreement.
PROFILES = {'consensus': (.225, .50), 'recall_first': (.20, .45),
            'verified': (.20, .45), 'extended': (.15, .45)}


def fuse(raw, views, mode):
    low, overlap = PROFILES[mode]
    if mode in ('verified', 'extended'):
        if len(views) != 3:
            raise ValueError('missing high-resolution mirror')
        return consensus(raw, *views, low=low, overlap=overlap)
    return consensus(raw, *views[:2], low=low, overlap=overlap)


def compare(rows, views, low=.225, high=.45):
    metrics = {}
    for mode in ('default', 'strict', 'two_view', 'consensus', 'recall_first', 'verified', 'extended'):
        scenes = []
        for row in rows:
            raw = row['detections']
            if mode in PROFILES:
                dets = fuse(raw, views[row['image_id']], mode)
            elif mode == 'two_view':
                dets = combine(raw, views[row['image_id']][0], low, high)
            else:
                cut = .25 if mode == 'default' else .40
                dets = [d for d in raw if d['score'] >= cut]
            scenes.append(Scene.from_dict(dict(row, detections=dets)))
        scores = [[d.score for d in s.detections] for s in scenes]
        m = detection_metrics(scenes, scores, score_threshold=0)
        recall = m['recall_at_threshold']
        f1 = 2 * m['matched'] / (m['selected'] + m['ground_truth'])
        metrics[mode] = {
            'precision': f"{m['precision_at_threshold']:.2%}",
            'recall': f"{recall:.2%}",
            'miss_rate': f"{1 - recall:.2%}",
            'f1': f"{f1:.2%}",
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='*', type=Path)
    parser.add_argument('--pilot', type=Path, help='COCO128 root after running real_precision.py')
    parser.add_argument('--cache', type=Path, default=Path('outputs/real-pilot'))
    parser.add_argument('--out', type=Path, default=Path('outputs/recall'))
    parser.add_argument('--profile', choices=PROFILES, default='consensus',
                        help='photo profile, ignored by the all-profile pilot')
    args = parser.parse_args()
    if not args.images and not args.pilot:
        parser.error('provide images or --pilot')
    args.out.mkdir(parents=True, exist_ok=True)
    model = HybridDetector('models/omni191.onnx', 'models/coco.onnx', num_threads=3)
    large = Detector('models/coco.onnx', size=960, num_threads=3)
    if args.pilot:
        split = json.loads((args.cache/'report.json').read_text())['split']
        rows = json.loads((args.cache/'candidates.json').read_text())['scenes']
        lookup = {r['image_id']: r for r in rows}
        if len(lookup) != 128 or set(split['dev']) & set(split['test']):
            raise ValueError('invalid pilot split')
        results = {}
        for part in ('dev', 'test'):
            views = {}
            for key in split[part]:
                if Path(key).name != key:
                    raise ValueError('expected an image filename')
                with Image.open(args.pilot/'images/train2017'/key) as image:
                    views[key] = (auxiliary(model.coco, image, True), auxiliary(large, image),
                                  auxiliary(large, image, True))
            results[part] = compare([lookup[k] for k in split[part]], views)
        write_json(args.out/'comparison.json', results)
        print(json.dumps(results, indent=2))
    for path in args.images:
        with Image.open(path) as image:
            boxes, _ = model.detect(image, .15, .45)
            raw = [dict(box=d.box, class_id=d.class_id, score=d.score) for d in boxes
                   if d.box[2] > d.box[0] and d.box[3] > d.box[1]]
            views = [auxiliary(model.coco, image, True), auxiliary(large, image)]
            if args.profile in ('verified', 'extended'):
                views.append(auxiliary(large, image, True))
            result = fuse(raw, views, args.profile)
            write_json(args.out/f'{path.stem}.json', result)
            draw_detections(image, [Detection(**d) for d in result], bilingual=False).save(
                args.out/f'{path.stem}.jpg', quality=92)


if __name__ == '__main__':
    main()
