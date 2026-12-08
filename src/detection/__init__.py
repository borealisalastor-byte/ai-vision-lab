# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vestra 191-class open-vocabulary detection."""

from .detector import Detector
from .postprocess import Detection, decode

__all__ = ["Detector", "Detection", "decode"]
