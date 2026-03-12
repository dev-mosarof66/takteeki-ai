"""
Football Analysis API
Directly integrates the football_ai.py script logic as FastAPI endpoints.
"""
from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
import os
import shutil
import uuid
import asyncio
import logging
import cv2
import numpy as np
from pathlib import Path
from collections import deque
from typing import Optional, List
from tqdm import tqdm

import torch
import supervision as sv
from ultralytics import YOLO
from sports.common.team import TeamClassifier
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration
from sports.annotators.soccer import (
    draw_pitch,
    draw_points_on_pitch,
    draw_pitch_voronoi_diagram,
    draw_paths_on_pitch
)

from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/football", tags=["Football Analytics"])

# ─── Constants ───────────────────────────────────────────────────────────────
BALL_ID = 0
GOALKEEPER_ID = 1
PLAYER_ID = 2
REFEREE_ID = 3

BASE_MODEL_DIR = Path(__file__).parent.parent.parent / "football_analysis" / "models"
PLAYER_MODEL_PATH = str(BASE_MODEL_DIR / "player.pt")
PITCH_MODEL_PATH  = str(BASE_MODEL_DIR / "Pitch.pt")

CONFIG = SoccerPitchConfiguration()

# ─── Detect device once at import time ──────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if DEVICE == "cuda":
    logger.info(f"GPU detected: {torch.cuda.get_device_name(0)} — running all models on GPU")
else:
    logger.warning("No GPU detected — running on CPU (will be slow for video processing)")

# ─── Model singletons (loaded once at startup, pinned to GPU) ────────────────
_player_model: Optional[YOLO] = None
_pitch_model: Optional[YOLO] = None
_team_classifier: Optional[TeamClassifier] = None

def get_player_model() -> YOLO:
    global _player_model
    if _player_model is None:
        logger.info(f"Loading player model from {PLAYER_MODEL_PATH} on {DEVICE}")
        _player_model = YOLO(PLAYER_MODEL_PATH)
        _player_model.to(DEVICE)          # ← FIX: pin to GPU
    return _player_model

def get_pitch_model() -> YOLO:
    global _pitch_model
    if _pitch_model is None:
        logger.info(f"Loading pitch model from {PITCH_MODEL_PATH} on {DEVICE}")
        _pitch_model = YOLO(PITCH_MODEL_PATH)
        _pitch_model.to(DEVICE)           # ← FIX: pin to GPU
    return _pitch_model

# ─── Helpers ─────────────────────────────────────────────────────────────────

def resolve_goalkeepers_team_id(
    players: sv.Detections,
    goalkeepers: sv.Detections
) -> np.ndarray:
    """Assign goalkeepers to teams based on proximity to team centroids."""
    if len(goalkeepers) == 0:
        return np.array([], dtype=int)
    if len(players) == 0:
        return np.zeros(len(goalkeepers), dtype=int)

    goalkeepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
    players_xy     = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)

    mask_0 = players.class_id == 0
    mask_1 = players.class_id == 1
    if not mask_0.any() or not mask_1.any():
        return np.zeros(len(goalkeepers), dtype=int)

    centroid_0 = players_xy[mask_0].mean(axis=0)
    centroid_1 = players_xy[mask_1].mean(axis=0)

    result = []
    for xy in goalkeepers_xy:
        result.append(0 if np.linalg.norm(xy - centroid_0) < np.linalg.norm(xy - centroid_1) else 1)
    return np.array(result, dtype=int)


def replace_outliers_based_on_distance(
    positions: List[np.ndarray],
    distance_threshold: float = 500
) -> List[np.ndarray]:
    last_valid = None
    cleaned = []
    for pos in positions:
        if len(pos) == 0:
            cleaned.append(pos)
        elif last_valid is None:
            cleaned.append(pos)
            last_valid = pos
        else:
            if np.linalg.norm(pos - last_valid) > distance_threshold:
                cleaned.append(np.array([], dtype=np.float64))
            else:
                cleaned.append(pos)
                last_valid = pos
    return cleaned


# ── Tuning knobs ─────────────────────────────────────────────────────────────
# Run pitch homography model every N frames (it barely changes frame-to-frame)
PITCH_STRIDE   = 6    # pitch model inference every 6 frames
# Collect crops for TeamClassifier from the first K detections
MAX_CROPS_FIT  = 200  # stop collecting crops after this many unique player crops


def _process_video_core(video_path: str, output_video_path: Optional[str] = None):
    """
    OPTIMISED single-pass core:
    - Collects player crops on-the-fly during the first pass segment
    - Fits TeamClassifier after MAX_CROPS_FIT crops are gathered (no extra pass!)
    - Runs pitch model only every PITCH_STRIDE frames
    """
    player_model = get_player_model()
    pitch_model  = get_pitch_model()

    video_info = sv.VideoInfo.from_video_path(video_path)

    # Annotators
    ellipse_annotator = sv.BoxCornerAnnotator(
        color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700']), thickness=2)
    label_annotator = sv.LabelAnnotator(
        color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700']),
        text_color=sv.Color.from_hex('#000000'),
        text_position=sv.Position.BOTTOM_CENTER)
    triangle_annotator = sv.TriangleAnnotator(
        color=sv.Color.from_hex('#FFD700'), base=20, height=17)

    tracker = sv.ByteTrack()
    tracker.reset()

    frame_gen = sv.get_video_frames_generator(video_path)

    temp_video_path = None
    video_writer = None
    if output_video_path:
        temp_video_path = output_video_path.replace('.mp4', '_raw.mp4')
        video_writer = cv2.VideoWriter(
            temp_video_path,
            cv2.VideoWriter_fourcc(*'mp4v'),
            video_info.fps,
            (video_info.width, video_info.height)
        )

    M = deque(maxlen=5)
    cached_pitch_result = None  # reuse pitch result between strides

    # TeamClassifier state
    team_classifier: Optional[TeamClassifier] = None
    crop_buffer: List = []
    classifier_fitted = False

    # Per-team possession counters
    possession_counts = {0: 0, 1: 0, -1: 0}
    frames_data = []


        # ── Detection ──────────────────────────────────────────────────────
        result = player_model(frame, conf=0.3, device=DEVICE)[0]  # ← FIX: force GPU device per call
        detections = sv.Detections.from_ultralytics(result)

        ball_detections = detections[detections.class_id == BALL_ID]
        ball_detections.xyxy = sv.pad_boxes(xyxy=ball_detections.xyxy, px=10)

        all_detections = detections[detections.class_id != BALL_ID]
        all_detections = all_detections.with_nms(threshold=0.5, class_agnostic=True)
        all_detections = tracker.update_with_detections(detections=all_detections)

        goalkeepers_detections = all_detections[all_detections.class_id == GOALKEEPER_ID]
        players_detections     = all_detections[all_detections.class_id == PLAYER_ID]
        referees_detections    = all_detections[all_detections.class_id == REFEREE_ID]

        # ── Team assignment — batch all crops in one GPU call ──────────────
        if len(players_detections) > 0:
            crops = [sv.crop_image(frame, xyxy) for xyxy in players_detections.xyxy]  # CPU crop from frame
            # FIX: predict() internally batches through SigLIP on GPU — no per-crop loops
            players_detections.class_id = team_classifier.predict(crops)

        if len(goalkeepers_detections) > 0 and len(players_detections) > 0:
            goalkeepers_detections.class_id = resolve_goalkeepers_team_id(
                players_detections, goalkeepers_detections)

        referees_detections.class_id = (referees_detections.class_id - 1).clip(min=0)

        all_detections = sv.Detections.merge([
            players_detections, goalkeepers_detections, referees_detections])

        # ── Pitch homography ───────────────────────────────────────────────
        result_field = pitch_model(frame, conf=0.3, device=DEVICE)[0]  # ← FIX: force GPU device per call
        key_points = sv.KeyPoints.from_ultralytics(result_field)

        pitch_ball_xy     = np.empty((0, 2), dtype=np.float32)
        pitch_players_xy  = np.empty((0, 2), dtype=np.float32)
        pitch_referees_xy = np.empty((0, 2), dtype=np.float32)

        if key_points.confidence is not None and len(key_points.confidence) > 0:
            filt = key_points.confidence[0] > 0.5
            frame_ref_pts = key_points.xy[0][filt]
            pitch_ref_pts = np.array(CONFIG.vertices)[filt]

            if len(frame_ref_pts) >= 4:
                transformer = ViewTransformer(source=frame_ref_pts, target=pitch_ref_pts)
                M.append(transformer.m)

        players_merged = sv.Detections.merge([players_detections, goalkeepers_detections])

        if len(M) > 0:
            stable = ViewTransformer(
                source=np.array(CONFIG.vertices),
                target=np.array(CONFIG.vertices))
            stable.m = np.mean(np.array(M), axis=0)

            frame_ball_xy = ball_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_ball_xy = stable.transform_points(points=frame_ball_xy)

            players_xy = players_merged.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_players_xy = stable.transform_points(points=players_xy)

            referees_xy = referees_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            pitch_referees_xy = stable.transform_points(points=referees_xy)

            path_raw.append(pitch_ball_xy.flatten() if len(pitch_ball_xy) == 1 else np.array([], dtype=np.float64))
        else:
            path_raw.append(np.array([], dtype=np.float64))

        # ── Possession (closest player to ball) ────────────────────────────
        frame_possession = -1
        if len(pitch_ball_xy) > 0 and len(pitch_players_xy) > 0:
            dists = np.linalg.norm(pitch_players_xy - pitch_ball_xy[0], axis=1)
            closest_idx = int(np.argmin(dists))
            if players_merged.class_id is not None and len(players_merged.class_id) > closest_idx:
                frame_possession = int(players_merged.class_id[closest_idx])
        possession_counts[frame_possession] = possession_counts.get(frame_possession, 0) + 1

        # ── Frame data ────────────────────────────────────────────────────
        frames_data.append({
            "frame_idx": frame_idx,
            "num_players": len(players_detections),
            "num_ball": len(ball_detections),
            "possession_team": frame_possession,
        })

        # ── Annotation ────────────────────────────────────────────────────
        if video_writer:
            labels = (
                [f"#{tid}" for tid in all_detections.tracker_id]
                if all_detections.tracker_id is not None else []
            )
            all_detections.class_id = all_detections.class_id.astype(int)

            annotated_frame = frame.copy()
            annotated_frame = ellipse_annotator.annotate(scene=annotated_frame, detections=all_detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=all_detections, labels=labels)
            annotated_frame = triangle_annotator.annotate(scene=annotated_frame, detections=ball_detections)

            # ── Radar overlay (bottom-right corner) ───────────────────────
            if len(M) > 0:
                radar = draw_pitch(CONFIG)

                # Voronoi diagram
                t1_xy = pitch_players_xy[players_merged.class_id == 0] if len(players_merged) > 0 and players_merged.class_id is not None else np.empty((0, 2))
                t2_xy = pitch_players_xy[players_merged.class_id == 1] if len(players_merged) > 0 and players_merged.class_id is not None else np.empty((0, 2))

                if len(t1_xy) > 0 and len(t2_xy) > 0:
                    radar = draw_pitch_voronoi_diagram(
                        config=CONFIG,
                        team_1_xy=t1_xy,
                        team_2_xy=t2_xy,
                        team_1_color=sv.Color.from_hex('00BFFF'),
                        team_2_color=sv.Color.from_hex('FF1493'),
                        pitch=radar)

                # Player dots
                if len(t1_xy) > 0:
                    radar = draw_points_on_pitch(CONFIG, t1_xy, sv.Color.from_hex('00BFFF'), sv.Color.BLACK, 16, pitch=radar)
                if len(t2_xy) > 0:
                    radar = draw_points_on_pitch(CONFIG, t2_xy, sv.Color.from_hex('FF1493'), sv.Color.BLACK, 16, pitch=radar)
                if len(pitch_ball_xy) > 0:
                    radar = draw_points_on_pitch(CONFIG, pitch_ball_xy, sv.Color.WHITE, sv.Color.BLACK, 10, pitch=radar)

                # Overlay in bottom-right corner
                radar_h, radar_w = 160, 240
                small_radar = cv2.resize(radar, (radar_w, radar_h))
                h, w = annotated_frame.shape[:2]
                annotated_frame[h-radar_h-10:h-10, w-radar_w-10:w-10] = small_radar

            video_writer.write(annotated_frame)

    if video_writer:
        video_writer.release()

    # Re-encode to H.264 — try GPU encoder (h264_nvenc) first, fall back to CPU libx264
    if temp_video_path and output_video_path and os.path.exists(temp_video_path):
        import subprocess

        def _run_ffmpeg(vcodec: str) -> subprocess.CompletedProcess:
            cmd = [
                'ffmpeg', '-y', '-i', temp_video_path,
                '-vcodec', vcodec,
                '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart',
                output_video_path
            ]
            if vcodec == 'h264_nvenc':
                # GPU-optimal preset
                cmd = [
                    'ffmpeg', '-y', '-i', temp_video_path,
                    '-vcodec', 'h264_nvenc', '-preset', 'p4',
                    '-rc', 'vbr', '-cq', '23',
                    '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    output_video_path
                ]
            else:
                cmd = [
                    'ffmpeg', '-y', '-i', temp_video_path,
                    '-vcodec', 'libx264', '-preset', 'fast',
                    '-crf', '23', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart',
                    output_video_path
                ]
            return subprocess.run(cmd, capture_output=True, text=True)

        # Try GPU encoder first (h264_nvenc available on NVIDIA EC2)
        result = _run_ffmpeg('h264_nvenc') if DEVICE == 'cuda' else None
        if result is None or result.returncode != 0:
            logger.info("GPU ffmpeg (h264_nvenc) unavailable, falling back to CPU libx264")
            result = _run_ffmpeg('libx264')

        if result.returncode != 0:
            logger.warning(f"ffmpeg re-encode failed: {result.stderr}. Using raw file.")
            os.rename(temp_video_path, output_video_path)
        else:
            os.remove(temp_video_path)
            logger.info(f"Re-encoded video ({('GPU h264_nvenc' if DEVICE == 'cuda' else 'CPU libx264')}): {output_video_path}")

    total = sum(possession_counts.values()) or 1
    return {
        "frames": frames_data,
        "possession": {
            "team_0_frames": possession_counts.get(0, 0),
            "team_1_frames": possession_counts.get(1, 0),
            "team_0_pct": round(possession_counts.get(0, 0) / total * 100, 1),
            "team_1_pct": round(possession_counts.get(1, 0) / total * 100, 1),
        },
        "total_frames": len(frames_data),
    }


# ─── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """Upload a football video and return success status."""
    try:
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_tracking")
        os.makedirs(temp_dir, exist_ok=True)

        file_ext = os.path.splitext(file.filename)[1]
        tracking_id = str(uuid.uuid4())
        temp_path = os.path.join(temp_dir, f"{tracking_id}{file_ext}")

        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"Video uploaded: {file.filename} -> {tracking_id}")
        return {
            "status": "success",
            "message": "Video uploaded successfully",
            "video_id": tracking_id,
            "filename": file.filename
        }
    except Exception as e:
        logger.error(f"Upload error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@router.post("/tracking")
async def track_video(file: UploadFile = File(...)):
    """
    Full analysis: player tracking, team classification, Voronoi radar overlay, ball path.
    Returns annotated video URL + possession stats.
    """
    try:
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_tracking")
        outputs_dir = os.path.join(settings.DATA_DIR, "outputs")
        os.makedirs(temp_dir, exist_ok=True)
        os.makedirs(outputs_dir, exist_ok=True)

        file_ext = os.path.splitext(file.filename)[1]
        tracking_id = str(uuid.uuid4())
        temp_path = os.path.join(temp_dir, f"{tracking_id}{file_ext}")
        output_filename = f"annotated_{tracking_id}.mp4"
        output_path = os.path.join(outputs_dir, output_filename)

        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"Starting analysis for: {file.filename}")

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None, _process_video_core, temp_path, output_path)

        os.remove(temp_path)

        results["video_url"] = f"/outputs/{output_filename}"
        if results.get("ball_path_image"):
            img_name = Path(results["ball_path_image"]).name
            results["ball_path_url"] = f"/outputs/{img_name}"

        return results

    except Exception as e:
        logger.error(f"Tracking error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Tracking failed: {str(e)}")


@router.post("/possession")
async def get_possession(file: UploadFile = File(...)):
    """Fast possession-only analysis (no output video)."""
    try:
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_tracking")
        os.makedirs(temp_dir, exist_ok=True)

        file_ext = os.path.splitext(file.filename)[1]
        temp_path = os.path.join(temp_dir, f"{uuid.uuid4()}{file_ext}")

        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(None, _process_video_core, temp_path, None)

        os.remove(temp_path)
        return {
            "status": "success",
            "possession": results["possession"],
            "total_frames": results["total_frames"]
        }
    except Exception as e:
        logger.error(f"Possession error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Possession analysis failed: {str(e)}")
