"""Adapt the installed DEEPX pose pipeline to the monitor's pose representation."""
import os
from pathlib import Path
import sys

import cv2
import numpy as np

DX_SUITE = Path(os.environ.get('ELEVATOR_DX_SUITE', Path.home() / 'nfs/dx-all-suite'))
DX_RUNTIME = DX_SUITE / 'dx-runtime'
PYTHON_VERSION = f'python{sys.version_info.major}.{sys.version_info.minor}'
sys.path.append(str(DX_RUNTIME / 'venv-dx-runtime/lib' / PYTHON_VERSION / 'site-packages'))
sys.path.append(str(DX_RUNTIME / 'dx_app/src/python_example'))

from dx_engine import InferenceEngine
from common.processors import LetterboxPreprocessor, YOLOv8PosePostprocessor

MODEL_NAME = 'yolov8-m-pose_640x640.dxnn'
DEFAULT_MODEL = DX_SUITE / 'workspace/res/models/models-2_5_0' / MODEL_NAME


class DxPose:
    def __init__(self, score_threshold):
        model = Path(os.environ.get('ELEVATOR_DX_MODEL', DEFAULT_MODEL))
        if not model.is_file():
            raise FileNotFoundError(f'DX-M1 pose model missing: {model}')
        self.engine = InferenceEngine(str(model))
        self.preprocess = LetterboxPreprocessor(640, 640)
        self.postprocess = YOLOv8PosePostprocessor(
            640, 640, {'score_threshold': score_threshold, 'nms_threshold': 0.45}
        )

    def infer(self, rgb):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        prepared, context = self.preprocess.process(bgr)
        poses = self.postprocess.process(list(self.engine.run([prepared])), context)
        items = []
        for pose in poses:
            x1, y1, x2, y2 = pose.box
            items.append({
                'confidence': pose.confidence,
                'bounding_box': {
                    'origin': {'x': x1, 'y': y1},
                    'size': {'x': x2 - x1, 'y': y2 - y1},
                },
                'landmarks': {'points': [
                    {'x': point.x, 'y': point.y, 'visibility': point.confidence}
                    for point in pose.keypoints
                ]},
            })
        return items

    def close(self):
        self.engine.dispose()
