from typing import List

import numpy as np
import pandas as pd
import torch

from .base_detector import BaseDetector


class YoloV5(BaseDetector):
    def __init__(
        self,
        model_path: str = None,
    ):
        """
        Initialize detector

        Parameters
        ----------
        model_path : str, optional
            Path to model, by default None. If it's None, it will download the model with COCO weights
        """
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Device initialized: {self.device}")
        
        # Optimize for CPU performance/stability
        if self.device.type == "cpu":
            # On limited CPU environments (like HF), many threads can actually SLOW DOWN
            # and starve the WebSocket heartbeats.
            torch.set_num_threads(2) # Limit to 2 threads
            print("Limiting PyTorch to 2 threads for stability")

        if model_path:
            self.model = torch.hub.load("ultralytics/yolov5", "custom", path=model_path)
        else:
            # Use smaller model on CPU to speed up processing
            # yolov5s is much faster than yolov5x on CPU
            model_name = "yolov5x" if self.device.type == "cuda" else "yolov5s"
            print(f"Loading YOLOv5 model: {model_name}")
            self.model = torch.hub.load(
                "ultralytics/yolov5", model_name, pretrained=True
            )

    def predict(self, input_image: List[np.ndarray]) -> pd.DataFrame:
        """
        Predicts the bounding boxes of the objects in the image

        Parameters
        ----------
        input_image : List[np.ndarray]
            List of input images

        Returns
        -------
        pd.DataFrame
            DataFrame containing the bounding boxes
        """

        result = self.model(input_image, size=640)

        return result.pandas().xyxy[0]
