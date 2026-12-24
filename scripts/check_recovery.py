# SPDX-License-Identifier: AGPL-3.0-or-later
"""Freeze the small-object profile and evaluate fresh predictions."""
import argparse
import json
import random
import re
from pathlib import Path
from small_recovery import read, load, recover, CONFIG, Scene, detection_metrics


def collect(coco, penn, out):
    from dual_detect import detect, model_for
    from recall import Image, HybridDetector, Detector, auxiliary, COCO_TO_VESTRA
    import torch
    xmodel, mmodel = model_for('x'), model_for('m')
    torch.set_num_threads(2)
    hybrid = HybridDetector('models/omni191.onnx', 'models/coco.onnx', num_threads=1)
    large = Detector('models/coco.onnx', size=960, num_threads=1)
    rows = {r['image_id']:r for r in read('candidates')['scenes']}
    split = read('report')['split']
    assert not set(split['fit']) & set(split['dev']+split['test'])
    paths = random.Random(17).sample(sorted((penn/'PNGImages').glob('*.png')),32)
    for part, images in [('penn',paths),('fit',[coco/'images/train2017'/k for k in split['fit']])]:
        records = []
        for path in images:
            file = out / (path.name+'.json')
            if not file.exists():
                x = detect(xmodel,path)
                m = detect(mmodel,path)
                with Image.open(path) as im:
                    width,height = im.size
                    if part == 'penn':
                        ann = (penn/'Annotation'/(path.stem+'.txt')).read_text()
                        truth = []
                        for line in ann.splitlines():
                            if line.startswith('Bounding box'):
                                l,t,r,b = map(int,re.findall(r'\d+',line.split(':')[-1]))
                                truth.append(dict(box=[l-1,t-1,r,b],class_id=COCO_TO_VESTRA[0]))
                        assert len(truth)==int(re.search(r'ground truth : (\d+)',ann)[1])
                    else:
                        truth = rows[path.name]['truth']
                    row = dict(image_id=path.name,group=path.stem,width=width,height=height,truth=truth)
                    raw = [dict(box=d.box,score=d.score,class_id=d.class_id)
                           for d in hybrid.detect(im,.15,.45)[0] if d.class_id in COCO_TO_VESTRA.values()
                           and d.box[2]>d.box[0] and d.box[3]>d.box[1]]
                    groups = [m,raw,auxiliary(hybrid.coco,im,True),auxiliary(large,im),auxiliary(large,im,True)]
                    file.write_text(json.dumps([row,x,groups]))
            records.append(json.loads(file.read_text()))
            if len(records)%8==0:
                print(part,len(records),flush=True)
        print(part, measure(records,part),flush=True)
        (out/(part+'.json')).write_text(json.dumps(records))


def measure(records,part,threshold=.5):
    sets=[[],[]]
    for row,x,g in records:
        a = [d for d in x if d['score']>=.37]
        b = recover(x,g,*CONFIG,row['width']*row['height'])
        assert a==b[:len(a)]
        for scenes,boxes in zip(sets,[a,b]):
            if part=='penn':
                boxes=[d for d in boxes if d['class_id']==row['truth'][0]['class_id']]
            scenes.append(Scene.from_dict(dict(row,detections=boxes)))
    metrics=[]
    for scenes in sets:
        metrics.append(detection_metrics(scenes,[[d.score for d in s.detections] for s in scenes],
                                         iou_threshold=threshold,score_threshold=0))
    out={}
    for label,m in zip(['baseline','recovery'],metrics):
        p,r=m['precision_at_threshold'],m['recall_at_threshold']
        out[label]=dict(precision=f'{p:.2%}',recall=f'{r:.2%}',miss=f'{1-r:.2%}',f1=f'{2*p*r/(p+r):.2%}')
    a,b=metrics
    extra=b['selected']-a['selected']
    out['added_precision']=f"{(b['matched']-a['matched'])/extra:.2%}" if extra else None
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--collect',nargs=2,type=Path,metavar=('COCO','PENN'))
    out=Path('outputs/recovery-check')
    out.mkdir(parents=True,exist_ok=True)
    args=ap.parse_args()
    if args.collect:
        collect(*args.collect,out)
    results={}
    for part in ('dev','test','fit','penn'):
        data=load(part) if part in ('dev','test') else json.loads((out/(part+'.json')).read_text())
        results[part]={f'{t:.0%}':measure(data,part,t) for t in (.5,.75)}
    (out/'results.json').write_text(json.dumps(results,indent=2))
    print(results)
