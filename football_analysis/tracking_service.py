import logging
import os
import shutil
import subprocess
import cv2
import torch
import numpy as np
import PIL.Image
from pathlib import Path
import supervision as sv
from .inference.supervision_inference import SupervisionDetector, PitchDetector, Detection
from .inference.team_classifier_siglip import SigLIPTeamClassifier

from .inference import Converter
from .run_utils import get_main_ball
from .soccer import Match, Player, Team
from .soccer.pass_event import Pass
from .tactical_view import TacticalViewProjector

# For advanced visualizations from football_ai.py
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration
from sports.annotators.soccer import (
    draw_pitch,
    draw_points_on_pitch,
    draw_pitch_voronoi_diagram,
    draw_paths_on_pitch
)
from collections import deque

# ─── Detect GPU once at module load ─────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def make_serializable(obj):
    """Recursively convert NumPy types to standard Python types for JSON serialization."""
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple, np.ndarray)):
        return [make_serializable(x) for x in obj]
    elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj

logger = logging.getLogger(__name__)

class TrackingService:
    def __init__(self, player_model_path="models/player.pt", pitch_model_path="models/Pitch.pt", device=None):
        self.device = device or DEVICE   # ← FIX: use global GPU device
        logger.info(f"TrackingService initializing on device: {self.device}")
        
        # Resolve paths relative to this file
        base_path = Path(__file__).parent
        self.player_model_path = str(base_path / player_model_path)
        self.pitch_model_path = str(base_path / pitch_model_path)
        self.device = device
        
        # Initialize detectors
        self.player_detector = SupervisionDetector(model_path=self.player_model_path, device=device)
        self.pitch_detector = PitchDetector(model_path=self.pitch_model_path, device=device)
        
        # Initialize team classifier
        self.team_classifier = SigLIPTeamClassifier(device=device)

        # Pitch config for projection
        self.pitch_config = SoccerPitchConfiguration()

    def build_match_setup(self, match_key, fps, pixels_to_meters=None):
        if match_key == "chelsea_man_city":
            home = Team(name="Chelsea", abbreviation="CHE", color=(255, 0, 0), board_color=(244, 86, 64), text_color=(255, 255, 255))
            away = Team(name="Man City", abbreviation="MNC", color=(240, 230, 188), text_color=(0, 0, 0))
            initial_possession = away
        elif match_key == "real_madrid_barcelona":
            home = Team(name="Real Madrid", abbreviation="RMA", color=(255, 255, 255), board_color=(235, 214, 120), text_color=(0, 0, 0))
            away = Team(name="Barcelona", abbreviation="BAR", color=(128, 0, 128), board_color=(28, 43, 92), text_color=(255, 215, 0))
            initial_possession = home
        elif match_key == "france_croatia":
            home = Team(name="France", abbreviation="FRA", color=(0, 56, 168), board_color=(16, 44, 87), text_color=(255, 255, 255))
            away = Team(name="Croatia", abbreviation="CRO", color=(208, 16, 44), board_color=(230, 230, 230), text_color=(0, 0, 0))
            initial_possession = home
        else:
            # Default or generic setup
            home = Team(name="Home", abbreviation="HOM", color=(255, 255, 255))
            away = Team(name="Away", abbreviation="AWY", color=(0, 0, 0))
            initial_possession = home

        match = Match(home=home, away=away, fps=fps, pixels_to_meters=pixels_to_meters)
        match.team_possession = initial_possession
        return match, [home, away]

    def resolve_goalkeepers_team_id(self, players: sv.Detections, goalkeepers: sv.Detections) -> np.ndarray:
        """Assign goalkeepers to teams based on proximity to team centroids."""
        if len(goalkeepers) == 0: return np.array([])
        if len(players) == 0: return np.array([0] * len(goalkeepers))

        goalkeepers_xy = goalkeepers.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        players_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        
        team_0_mask = players.class_id == 0
        team_1_mask = players.class_id == 1
        
        if not np.any(team_0_mask) or not np.any(team_1_mask):
             return np.array([0] * len(goalkeepers))

        team_0_centroid = players_xy[team_0_mask].mean(axis=0)
        team_1_centroid = players_xy[team_1_mask].mean(axis=0)
        
        goalkeepers_team_id = []
        for goalkeeper_xy in goalkeepers_xy:
            dist_0 = np.linalg.norm(goalkeeper_xy - team_0_centroid)
            dist_1 = np.linalg.norm(goalkeeper_xy - team_1_centroid)
            goalkeepers_team_id.append(0 if dist_0 < dist_1 else 1)

        return np.array(goalkeepers_team_id)

    async def process_video(self, video_path: str, match_key: str = "chelsea_man_city", output_video_path: str = None, skip_frames: int = 1):
        """
        Process a video and return tracking data in JSON-serializable format.
        If output_video_path is provided, writes the annotated video to that path.
        skip_frames: Process every N-th frame to speed up on CPU.
        """
        video_info = sv.VideoInfo.from_video_path(video_path)
        fps = video_info.fps
        width, height = video_info.resolution_wh
        
        # Pixels to meters - keeping the generic fallback for now if auto_calibrate is gone or moved
        # Original: pixels_to_meters = auto_calibrate(video_path, verbose=False)
        pixels_to_meters = 0.1 # Default fallback
        
        match, teams = self.build_match_setup(match_key=match_key, fps=fps, pixels_to_meters=pixels_to_meters)
        
        player_tracker = sv.ByteTrack(frame_rate=fps)
        ball_tracker = sv.ByteTrack(frame_rate=fps)
        
        # Initialize VideoWriter if output path provided
        video_writer = None
        if output_video_path:
            temp_output_path = output_video_path + ".tmp.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))

        results = {
            "metadata": {
                "fps": fps,
                "match_key": match_key,
                "pixels_to_meters": pixels_to_meters,
                "home": {"name": match.home.name, "abbr": match.home.abbreviation, "color": match.home.color},
                "away": {"name": match.away.name, "abbr": match.away.abbreviation, "color": match.away.color}
            },
            "frames": []
        }
        
        import asyncio
        all_player_crops = []
        classifier_fitted = False
        
        # Generator for frames
        frame_generator = sv.get_video_frames_generator(video_path)
        
        # Ball path history and homography buffer
        ball_path_raw = []
        homography_buffer = deque(maxlen=5)
        
        for i, frame in enumerate(frame_generator):
            if i % skip_frames != 0:
                continue

            if i % 10 == 0: await asyncio.sleep(0.01)
            
            # 1. Detection
            players_sv = self.player_detector.predict(frame)
            pitch_sv = self.pitch_detector.predict(frame)
            
            # Assuming models from football_ai.py:
            BALL_ID = 0
            GOALKEEPER_ID = 1
            PLAYER_ID = 2
            REFEREE_ID = 3
            
            # Extract ball before tracking
            ball_sv = players_sv[players_sv.class_id == BALL_ID]
            
            # 2. Tracking
            players_sv = player_tracker.update_with_detections(players_sv)
            ball_sv = ball_tracker.update_with_detections(ball_sv)
            
            # 3. Homography / Perspective Transformation
            transformer = None
            if pitch_sv.confidence is not None and len(pitch_sv.confidence) > 0:
                filter_mask = pitch_sv.confidence[0] > 0.5
                frame_ref_points = pitch_sv.xy[0][filter_mask]
                pitch_ref_points = np.array(self.pitch_config.vertices)[filter_mask]
                
                if len(frame_ref_points) >= 4:
                    transformer = ViewTransformer(source=frame_ref_points, target=pitch_ref_points)
                    homography_buffer.append(transformer.m)
            
            # Use average homography for stability
            if len(homography_buffer) > 0:
                stable_transformer = ViewTransformer(source=np.array(self.pitch_config.vertices), target=np.array(self.pitch_config.vertices))
                stable_transformer.m = np.mean(np.array(homography_buffer), axis=0)
                
                # Transform ball path
                fb_xy = ball_sv.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                pb_xy = stable_transformer.transform_points(points=fb_xy)
                ball_path_raw.append(pb_xy)
            else:
                ball_path_raw.append(np.empty((0, 2), dtype=np.float32))

            # 4. Team Classification Logic
            if not classifier_fitted:
                if i < 100: # Collect crops for first 100 frames
                    crops = [sv.crop_image(frame, xyxy) for xyxy in players_sv.xyxy]
                    all_player_crops.extend(crops)
                
                if i >= 100 and len(all_player_crops) > 10:
                    self.team_classifier.fit(all_player_crops)
                    classifier_fitted = True
                    logger.info("SigLIP Team Classifier fitted.")
            
            # Convert sv.Detections to our local Detection compatibility class
            player_detections = Converter.Supervision_to_Detections(players_sv)
            
            # Filter and group detections based on the tracked results
            ball_detections_sv = players_sv[players_sv.class_id == BALL_ID]
            goalkeepers_detections_sv = players_sv[players_sv.class_id == GOALKEEPER_ID]
            players_detections_sv = players_sv[players_sv.class_id == PLAYER_ID]
            referees_detections_sv = players_sv[players_sv.class_id == REFEREE_ID]

            if classifier_fitted:
                if len(players_detections_sv) > 0:
                    crops = [sv.crop_image(frame, xyxy) for xyxy in players_detections_sv.xyxy]
                    players_detections_sv.class_id = self.team_classifier.predict(crops)
                
                if len(goalkeepers_detections_sv) > 0:
                    goalkeepers_detections_sv.class_id = self.resolve_goalkeepers_team_id(players_detections_sv, goalkeepers_detections_sv)
            
            # Convert sv.Detections to our local Detection compatibility class
            player_detections = Converter.Supervision_to_Detections(players_detections_sv)
            for det in player_detections:
                team_idx = det.data.get("class_id", 0)
                det.data["classification"] = teams[min(team_idx, len(teams)-1)].name
                
            gk_detections = Converter.Supervision_to_Detections(goalkeepers_detections_sv)
            for det in gk_detections:
                team_idx = det.data.get("class_id", 0)
                det.data["classification"] = teams[min(team_idx, len(teams)-1)].name
                
            all_player_detections = player_detections + gk_detections
            
            ball = get_main_ball(Converter.Supervision_to_Detections(ball_sv))
            players = Player.from_detections(detections=all_player_detections, teams=teams)
            match.update(players, ball, frame=frame)
            
            # Draw annotations
            annotated_frame = None
            if output_video_path:
                pil_frame = PIL.Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pil_frame = Player.draw_players(players, pil_frame, id=True, match=match)
                if ball:
                    pil_frame = ball.draw(pil_frame)
                
                pass_list = match.passes
                if pass_list:
                    pil_frame = Pass.draw_pass_list(img=pil_frame, passes=pass_list)
                
                pil_frame = match.draw_active_tackles(pil_frame, players)
                pil_frame = match.draw_active_set_piece(pil_frame)
                
                annotated_frame = cv2.cvtColor(np.array(pil_frame), cv2.COLOR_RGB2BGR)
                
                # Advanced Visualizations from football_ai.py
                if len(homography_buffer) > 0:
                    radar_view = draw_pitch(self.pitch_config)
                    if radar_view is not None:
                        # 1. Voronoi on radar view
                        team_0_xy = []
                        team_1_xy = []
                        for p in players:
                            if p.detection:
                                foot_xy = p.detection.points[1] # [xmax, ymax]
                                foot_on_pitch = stable_transformer.transform_points(points=np.array([foot_xy]))
                                if p.team == teams[0]: team_0_xy.append(foot_on_pitch[0])
                                else: team_1_xy.append(foot_on_pitch[0])
                        
                        if len(team_0_xy) > 0 and len(team_1_xy) > 0:
                            radar_view = draw_pitch_voronoi_diagram(
                                config=self.pitch_config,
                                team_1_xy=np.array(team_0_xy),
                                team_2_xy=np.array(team_1_xy),
                                team_1_color=sv.Color.from_hex('00BFFF'),
                                team_2_color=sv.Color.from_hex('FF1493'),
                                pitch=radar_view
                            )
                        
                        # 2. Draw ball path on radar
                        if len(ball_path_raw) > 1:
                            path = [p for p in ball_path_raw if len(p) > 0]
                            if path:
                                path_points = [p[0] for p in path]
                                radar_view = draw_paths_on_pitch(
                                    config=self.pitch_config,
                                    paths=[path_points],
                                    color=sv.Color.WHITE,
                                    pitch=radar_view
                                )
                        
                        # 3. Overlay radar view on frame (bottom right)
                        # Ensure radar_view is valid before accessing shape
                        h_radar, w_radar = radar_view.shape[:2]
                        radar_h, radar_w = 200, 300
                        small_radar = cv2.resize(radar_view, (radar_w, radar_h))
                        annotated_frame[height-radar_h-10:height-10, width-radar_w-10:width-10] = small_radar

                if video_writer and annotated_frame is not None:
                    video_writer.write(annotated_frame)

            # Frame data record
            frame_data = {
                "frame_index": i,
                "players": [],
                "ball": None,
                "possession": {
                    "team": match.team_possession.name if match.team_possession else None,
                    "player_id": int(match.closest_player.player_id) if (match.closest_player and match.closest_player.player_id is not None) else None,
                    "home_time": match.home.get_time_possession(match.fps),
                    "away_time": match.away.get_time_possession(match.fps),
                    "home_pct": int(match.home.get_percentage_possession(match.duration) * 100),
                    "away_pct": int(match.away.get_percentage_possession(match.duration) * 100)
                },
                "metrics": {
                    "home": {"passes": int(len(match.home.passes)), "tackles": 0, "interceptions": int(match.home.interceptions)},
                    "away": {"passes": int(len(match.away.passes)), "tackles": 0, "interceptions": int(match.away.interceptions)}
                }
            }
            
            for p in players:
                frame_data["players"].append({
                    "id": int(p.player_id) if p.player_id is not None else None,
                    "team": p.team.name if p.team else "unknown",
                    "position": make_serializable(p.detection.points[0]) if p.detection else None
                })
            
            if ball and ball.detection:
                frame_data["ball"] = {"position": make_serializable(ball.detection.points[0])}
                
            results["frames"].append(frame_data)
            if i > 5000: break
        
        if video_writer:
            video_writer.release()
            # Remux with ffmpeg to ensure H.264 + faststart for web playback
            if temp_output_path and os.path.exists(temp_output_path):
                try:
                    # -c:v libx264 ensures H.264
                    # -pix_fmt yuv420p is required for many players
                    # -movflags +faststart moves MooV atom to start for streaming
                    cmd = [
                        'ffmpeg', '-i', temp_output_path,
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', '-y', output_video_path
                    ]
                    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    # Cleanup temp file
                    os.remove(temp_output_path)
                except Exception as e:
                    logger.error(f"Ffmpeg remuxing failed: {e}")
                    # Fallback: just move the temp file to original if ffmpeg failed
                    shutil.move(temp_output_path, output_video_path)
        
        # Prepare final results with events
        results["tackles"] = make_serializable(match.tackles)
        results["set_pieces"] = make_serializable(match.set_pieces)
        
        # Serialize passes
        serialized_passes = []
        for p in match.passes:
            serialized_passes.append({
                "team": p.team.name,
                "start_bbox": make_serializable(p.start_ball_bbox),
                "end_bbox": make_serializable(p.end_ball_bbox),
                "successful": True
            })
        results["passes"] = serialized_passes
        
        return results
