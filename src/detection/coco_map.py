# SPDX-License-Identifier: AGPL-3.0-or-later
"""Map COCO class names onto the 191-class Vestra label set."""

from __future__ import annotations

from .labels import NAMES

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# COCO name -> Vestra class index, only where the two label sets mean the same thing.
_NAME_MAP = {
    "person": "Person",
    "bicycle": "Bicycle",
    "car": "Car",
    "motorcycle": "Motorcycle",
    "airplane": "Airplane",
    "bus": "Bus",
    "train": "Train",
    "backpack": "Backpack",
    "umbrella": "Umbrella",
    "handbag": "Handbag",
    "suitcase": "Suitcase",
    "sports ball": "Ball",
    "cup": "Cup",
    "fork": "Fork",
    "knife": "Knife",
    "spoon": "Spoon",
    "bowl": "Bowl",
    "chair": "Chair",
    "couch": "Sofa",
    "bed": "Bed",
    "toilet": "Toilet",
    "tv": "Television",
    "laptop": "Laptop",
    "mouse": "Computer mouse",
    "remote": "Remote control",
    "keyboard": "Keyboard",
    "cell phone": "Smartphone",
    "microwave": "Microwave",
    "oven": "Oven",
    "toaster": "Toaster",
    "sink": "Sink",
    "refrigerator": "Refrigerator",
    "book": "Book",
    "clock": "Clock",
    "vase": "Vase",
    "scissors": "Scissors",
    "hair drier": "Hair dryer",
    "toothbrush": "Toothbrush",
}

COCO_TO_VESTRA: dict[int, int] = {}
for _index, _cname in enumerate(COCO_NAMES):
    _target = _NAME_MAP.get(_cname)
    if _target and _target in NAMES:
        COCO_TO_VESTRA[_index] = NAMES.index(_target)
