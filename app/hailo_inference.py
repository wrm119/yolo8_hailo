"""HailoRT wrapper: load HEF, run sync inference, return raw outputs.

Single shared VDevice across all HailoModel instances (Hailo-8 constraint).
"""
from __future__ import annotations
import numpy as np
from typing import Dict

try:
    from hailo_platform import (
        HEF, VDevice, ConfigureParams, HailoStreamInterface,
        InputVStreamParams, OutputVStreamParams, InferVStreams, FormatType,
        HailoSchedulingAlgorithm,
    )
    HAILO_AVAILABLE = True
except ImportError:
    HAILO_AVAILABLE = False


_SHARED_VDEVICE = None


def get_vdevice() -> "VDevice":
    global _SHARED_VDEVICE
    if _SHARED_VDEVICE is None:
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.ROUND_ROBIN
        _SHARED_VDEVICE = VDevice(params)
    return _SHARED_VDEVICE


class HailoModel:
    """One HEF on the shared VDevice. Call .infer(np.ndarray) -> dict[name, ndarray]."""

    def __init__(self, hef_path: str):
        if not HAILO_AVAILABLE:
            raise RuntimeError(
                "hailo_platform not available. Ensure HailoRT libraries are mounted."
            )
        self.hef = HEF(hef_path)
        self.vdevice = get_vdevice()
        cfg = ConfigureParams.create_from_hef(
            hef=self.hef, interface=HailoStreamInterface.PCIe
        )
        self.network_group = self.vdevice.configure(self.hef, cfg)[0]

        self.in_params = InputVStreamParams.make(
            self.network_group, format_type=FormatType.UINT8
        )
        self.out_params = OutputVStreamParams.make(
            self.network_group, format_type=FormatType.FLOAT32
        )

        in_infos = self.hef.get_input_vstream_infos()
        self.input_name = in_infos[0].name
        self.input_shape = in_infos[0].shape  # (H, W, C)

    def infer(self, image_uint8_hwc: np.ndarray) -> Dict[str, np.ndarray]:
        if image_uint8_hwc.shape != tuple(self.input_shape):
            raise ValueError(
                f"Expected input shape {self.input_shape}, got {image_uint8_hwc.shape}"
            )
        batch = np.expand_dims(image_uint8_hwc, 0)
        with InferVStreams(
            self.network_group, self.in_params, self.out_params
        ) as pipeline:
            return pipeline.infer({self.input_name: batch})
