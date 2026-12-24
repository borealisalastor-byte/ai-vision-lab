# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate corroborated additions to YOLO11x without changing its accepted boxes."""
import json
from pathlib import Path
from scene_experiment import Scene, detection_metrics, iou

ROOT = Path('outputs/real-pilot')


def read(name):
    return json.loads((ROOT / (name+'.json')).read_text())


def support(d, group, overlap):
    return max((b['score'] for b in group if b['class_id']==d['class_id']
                and iou(d['box'], b['box']) >= overlap), default=0.)


def recover(x, groups, low, floor, votes, overlap, area, size):
    kept = [d for d in x if d['score'] >= .37]
    pool = sorted(x + groups[0], key=lambda b: -b['score'])
    for d in pool:
        if d['score'] < low:
            break
        l,t,r,b=d['box']
        if (r-l)*(b-t)>area*size: continue
        if support(d, kept, .35) or any(iou(d['box'], a['box']) >= .5 for a in kept):
            continue
        scores = sorted([support(d,g,overlap) for g in [x,*groups]], reverse=True)
        if support(d,x,overlap) >= .1 and support(d,groups[0],overlap) >= floor and scores[votes-1] >= .15:
            kept.append(dict(d, score=min(.369, d['score'])))
    return kept

def load(part):
    rows = {r['image_id']: r for r in read('candidates')['scenes']}
    x, m, views = read('x_'+part), read('m_'+part), read(part+'_views')
    return [(rows[k], x[k], [m[k],rows[k]['detections'], *views[k]])
            for k in read('report')['split'][part]]


def evaluate(data, config):
    scenes = [Scene.from_dict(dict(row, detections=recover(x, groups, *config, row['width']*row['height'])))
              for row,x,groups in data]
    m = detection_metrics(scenes, [[d.score for d in s.detections] for s in scenes],score_threshold=0)
    return m['precision_at_threshold'], m['recall_at_threshold']


CONFIG = (.25,.25,3,.5,.01)


def photo(path):
    from dual_detect import detect, model_for
    from recall import Image, HybridDetector, Detector, auxiliary, COCO_TO_VESTRA
    x = detect(model_for('x'), path)
    m = detect(model_for('m'), path)
    hybrid = HybridDetector('models/omni191.onnx', 'models/coco.onnx', num_threads=2)
    large = Detector('models/coco.onnx', size=960, num_threads=2)
    with Image.open(path) as image:
        raw = [dict(box=d.box, score=d.score, class_id=d.class_id)
               for d in hybrid.detect(image,.15,.45)[0]
               if d.class_id in COCO_TO_VESTRA.values() and
               d.box[2]>d.box[0] and d.box[3]>d.box[1]]
        groups = [m, raw, auxiliary(hybrid.coco,image,True),
                  auxiliary(large,image), auxiliary(large,image,True)]
        return recover(x, groups, *CONFIG, image.width*image.height)


def report():
    results = {}
    for part in ('dev','test'):
        data = load(part)
        results[part] = {}
        for name,params in [('baseline',(1.,1.,1,.5,1.)),('recovery',CONFIG)]:
            p,r = evaluate(data,params)
            results[part][name] = dict(precision=f'{p:.2%}', recall=f'{r:.2%}',
                miss=f'{1-r:.2%}', f1=f'{2*p*r/(p+r):.2%}')
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo', nargs='?', type=Path)
    args = parser.parse_args()
    print(json.dumps(photo(args.photo) if args.photo else report(), indent=2))
