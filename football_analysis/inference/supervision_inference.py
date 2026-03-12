import numpy as np
import torch
from ultralytics import YOLO
import supervision as sv
from typing import List, Union, Dict, Any, Optional
import pandas as pd

class Detection:
    def __init__(self, points: np.ndarray, data: Dict[str, Any] = None):
        self.points = points
        self.data = data or {}
        self.absolute_points = points # Simplification for now

class SupervisionDetector:
    def __init__(self, model_path: str, device: str = None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(model_path)
        self.model.to(self.device)

    def predict(self, frame: np.ndarray, conf: float = 0.3) -> sv.Detections:
        result = self.model(frame, conf=conf, device=self.device)[0]  # ← FIX: force GPU device
        detections = sv.Detections.from_ultralytics(result)
        return detections

class PitchDetector:
    def __init__(self, model_path: str, device: str = None):
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(model_path)
        self.model.to(self.device)

    def predict(self, frame: np.ndarray, conf: float = 0.3) -> sv.KeyPoints:
        result = self.model(frame, conf=conf, device=self.device)[0]  # ← FIX: force GPU device
        if not hasattr(result, 'keypoints') or result.keypoints is None:
            return sv.KeyPoints.empty()
        key_points = sv.KeyPoints.from_ultralytics(result)
        return key_points
