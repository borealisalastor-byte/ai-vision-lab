# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cache extra COCO passes after running real_precision.py."""
import json
import sys
from pathlib import Path
from PIL import Image
from recall import auxiliary, Detector

root = Path('outputs/real-pilot')
small, large = [Detector('models/coco.onnx', size=s, num_threads=2) for s in (640, 960)]
for part, names in json.loads((root/'report.json').read_text())['split'].items():
    data = {}
    for name in names:
        with Image.open(Path(sys.argv[1])/'images/train2017'/name) as im:
            data[name] = [auxiliary(small, im, True), auxiliary(large, im), auxiliary(large, im, True)]
    (root/f'{part}_views.json').write_text(json.dumps(data))
