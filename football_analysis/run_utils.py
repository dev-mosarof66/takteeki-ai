from typing import List
from .inference.supervision_inference import Detection
from .soccer import Ball, Match

def get_main_ball(detections: List[Detection], match: Match = None) -> Ball:
    """
    Gets the main ball from a list of detections.
    """
    ball = Ball(detection=None)
    if match:
        ball.set_color(match)
    if detections:
        ball.detection = detections[0]
    return ball
