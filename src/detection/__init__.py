"""Vestra 191-class open-vocabulary detection."""

from .detector import Detector
from .postprocess import Detection, decode

__all__ = ["Detector", "Detection", "decode"]
