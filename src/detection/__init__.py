# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vestra 191-class open-vocabulary detection."""

from .postprocess import Detection, decode

__all__ = ["Detector", "Detection", "decode"]


def __getattr__(name: str):
    # Import the ONNX-dependent detector only when it is actually requested,
    # so lightweight modules such as the tracker tests do not need onnxruntime.
    if name == "Detector":
        from .detector import Detector

        globals()["Detector"] = Detector
        return Detector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
