from typing import List, Dict, Any
import numpy as np
import pandas as pd
import supervision as sv
from .supervision_inference import Detection

class Converter:
    @staticmethod
    def DataFrame_to_Detections(df: pd.DataFrame) -> List[Detection]:
        """
        Converts a DataFrame to a list of Detection
        """
        detections = []
        for index, row in df.iterrows():
            xmin = round(row["xmin"])
            ymin = round(row["ymin"])
            xmax = round(row["xmax"])
            ymax = round(row["ymax"])

            box = np.array([[xmin, ymin], [xmax, ymax]])
            name = row["name"]
            confidence = row["confidence"]

            data = {"name": name, "p": confidence}
            if "color" in row: data["color"] = row["color"]
            if "label" in row: data["label"] = row["label"]
            if "classification" in row: data["classification"] = row["classification"]

            detection = Detection(points=box, data=data)
            detections.append(detection)
        return detections

    @staticmethod
    def Supervision_to_Detections(detections: sv.Detections) -> List[Detection]:
        """
        Converts supervision.Detections to a list of Detection
        """
        converted = []
        for i in range(len(detections)):
            xyxy = detections.xyxy[i]
            confidence = detections.confidence[i]
            class_id = detections.class_id[i]
            tracker_id = detections.tracker_id[i] if detections.tracker_id is not None else None
            
            box = np.array([[xyxy[0], xyxy[1]], [xyxy[2], xyxy[3]]])
            data = {
                "p": float(confidence),
                "class_id": int(class_id),
                "id": int(tracker_id) if tracker_id is not None else None
            }
            
            converted.append(Detection(points=box, data=data))
        return converted
