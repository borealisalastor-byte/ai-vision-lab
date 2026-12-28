# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate stronger detectors or run the selected configuration on a photo."""
import argparse
import json
from pathlib import Path

from recall import COCO_TO_VESTRA, Scene, detection_metrics, iou

ROOT = Path('outputs/real-pilot')
CONFIG = ROOT/'dual.json'


def detect(model, path, *, imgsz=640, rect=False):
    result = model.predict(str(path), conf=.05, iou=.55, imgsz=imgsz, device='cpu',
                           verbose=False, rect=rect)[0]
    return [{'box': [x,y,r,b], 'score': p, 'class_id': COCO_TO_VESTRA[int(c)]}
            for x,y,r,b,p,c in result.boxes.data.tolist()
            if int(c) in COCO_TO_VESTRA and x < r and y < b]


def fuse(groups):
    if len(groups) == 1:
        return groups[0]
    pool = sorted([(i,d) for i,g in enumerate(groups) for d in g], key=lambda pair: -pair[1]['score'])
    out = []
    while pool:
        source, d = pool.pop(0)
        matches = [(j,a) for j,a in pool if j != source and a['class_id']==d['class_id'] and iou(a['box'],d['box'])>=.5]
        if matches:
            pool.remove(matches[0])
            _, a = matches[0]
            box = [(x+y)/2 for x,y in zip(d['box'],a['box'])]
            out.append(dict(d, box=box, score=(d['score']+a['score'])/2))
        else:
            out.append(dict(d, score=d['score']*.65))
    return out


def model_for(name):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    path = Path('models')/f'yolo11{name}.pt'
    if not path.is_file():
        raise FileNotFoundError(f'Download {path} as described in the README')
    return YOLO(str(path))


def collect(root, name):
    split = json.loads((ROOT/'report.json').read_text())['split']
    model = model_for(name)
    for part in ('dev','test'):
        data = {key: detect(model, root/'images/train2017'/key) for key in split[part]}
        (ROOT/f'{name}_{part}.json').write_text(json.dumps(data))
        print(name,part,flush=True)


def select():
    rows = {r['image_id']: r for r in json.loads((ROOT/'candidates.json').read_text())['scenes']}
    split = json.loads((ROOT/'report.json').read_text())['split']
    if set(split['dev']).intersection(split['test']):
        raise ValueError('Overlapping pilot splits')


    def evaluate(names, part, thresholds):
        caches = [json.loads((ROOT/f'{n}_{part}.json').read_text()) for n in names]
        scenes = [Scene.from_dict(dict(rows[k], detections=fuse([c[k] for c in caches])))
                  for k in split[part]]
        scores = [[d.score for d in s.detections] for s in scenes]
        for t in thresholds:
            m = detection_metrics(scenes, scores, score_threshold=t)
            p,r = m['precision_at_threshold'], m['recall_at_threshold']
            yield {'models': names, 'threshold': t, 'precision': p, 'recall': r, 'miss': 1-r,
                       'f1': 2*p*r/(p+r) if p+r else 0}


    def rank(m):
        return (m['precision'] >= .883, m['f1'], m['precision'])


    def summary(m):
        return {k:f'{m[k]:.2%}' for k in ('precision','recall','miss','f1')}


    best = max((m for names in ('m','x','mx') for m in evaluate(names,'dev',[i/100 for i in range(10,81)])), key=rank)
    config = {'models': best['models'], 'threshold': best['threshold'], 'dev': summary(best)}
    CONFIG.write_text(json.dumps(config,indent=2))
    test = next(evaluate(best['models'],'test',[best['threshold']]))
    config['test'] = summary(test)
    CONFIG.write_text(json.dumps(config,indent=2))
    print(json.dumps(config, indent=2))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?', help='photo or COCO128 root')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--collect', choices=['m', 'x'])
    modes.add_argument('--select', action='store_true', help='recompute the pilot from caches')
    args = parser.parse_args()
    if args.select:
        select()
    elif args.path is None:
        parser.error('provide a photo or COCO128 root')
    elif args.collect:
        collect(args.path, args.collect)
    else:
        boxes = detect(model_for('x'), args.path)
        print(json.dumps([d for d in boxes if d['score'] >= .37], indent=2))


if __name__ == '__main__':
    main()
