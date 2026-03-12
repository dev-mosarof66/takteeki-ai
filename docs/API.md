# ⚽ Football Analytics API Documentation

**Base URL:** `/api/football`  
**Framework:** FastAPI  
**Interactive Docs:** `http://localhost:8000/docs` (Swagger) · `http://localhost:8000/redoc` (ReDoc)

---

## Endpoints

### `POST /api/football/upload`

Upload a football video to the server.

**Request**

| Parameter | Type | Location | Required | Description |
|-----------|------|----------|----------|-------------|
| `file` | File | multipart/form-data | ✅ | Video file to upload |

**Success Response `200`**

```json
{
  "status": "success",
  "message": "Video uploaded successfully",
  "video_id": "a4f7c8e2-1234-...",
  "filename": "match_clip.mp4"
}
```

**Error Response `500`**

```json
{ "detail": "Upload failed: <reason>" }
```

---

### `POST /api/football/tracking`

Full video analysis — player tracking, team classification (SigLIP), Voronoi radar overlay, and ball path. Returns an annotated video URL and possession statistics.

**Request**

| Parameter | Type | Location | Required | Description |
|-----------|------|----------|----------|-------------|
| `file` | File | multipart/form-data | ✅ | Football video to analyze |

**Success Response `200`**

```json
{
  "frames": [
    {
      "frame_idx": 0,
      "num_players": 14,
      "num_ball": 1,
      "possession_team": 0
    }
  ],
  "possession": {
    "team_0_frames": 420,
    "team_1_frames": 380,
    "team_0_pct": 52.5,
    "team_1_pct": 47.5
  },
  "total_frames": 800,
  "video_url": "/outputs/annotated_<uuid>.mp4",
  "ball_path_url": "/outputs/ball_path_<uuid>.png"
}
```

**Notes**
- Team classification learns from the first **200 player crops**. Teams are labeled `0` and `1`.
- Annotated video includes bounding boxes with player IDs and a mini Voronoi radar overlay.
- GPU encoding (`h264_nvenc`) is used when available; falls back to CPU (`libx264`).

**Error Response `500`**

```json
{ "detail": "Tracking failed: <reason>" }
```

---

### `POST /api/football/possession`

Fast possession-only analysis — no annotated video is generated.

**Request**

| Parameter | Type | Location | Required | Description |
|-----------|------|----------|----------|-------------|
| `file` | File | multipart/form-data | ✅ | Football video to analyze |

**Success Response `200`**

```json
{
  "status": "success",
  "possession": {
    "team_0_frames": 420,
    "team_1_frames": 380,
    "team_0_pct": 52.5,
    "team_1_pct": 47.5
  },
  "total_frames": 800
}
```

**Notes**
- Significantly faster than `/tracking` — no video encoding step.
- Best for metrics-only or analytics pipelines.

**Error Response `500`**

```json
{ "detail": "Possession analysis failed: <reason>" }
```

---

## Model & Configuration Reference

| Constant | Value | Description |
|----------|-------|-------------|
| `BALL_ID` | `0` | YOLO class ID — ball |
| `GOALKEEPER_ID` | `1` | YOLO class ID — goalkeeper |
| `PLAYER_ID` | `2` | YOLO class ID — outfield player |
| `REFEREE_ID` | `3` | YOLO class ID — referee |
| `PITCH_STRIDE` | `6` | Pitch homography computed every N frames |
| `MAX_CROPS_FIT` | `200` | Max player crops used to fit the team classifier |

**Model Files** (expected in `football_analysis/models/`):

| File | Purpose |
|------|---------|
| `player.pt` | Detects players, ball, goalkeepers, referees |
| `Pitch.pt` | Detects pitch keypoints for homography |

---

## Serving Static Output Files

Annotated videos and ball path images are served from `/outputs/`. Ensure your server exposes this directory as static files (configured in `app/main.py`).

---

## Example Usage

```bash
# 1. Upload a video
curl -X POST "http://localhost:8000/api/football/upload" \
  -F "file=@match.mp4"

# 2. Full analysis with annotated video output
curl -X POST "http://localhost:8000/api/football/tracking" \
  -F "file=@match.mp4"

# 3. Possession-only analysis (faster)
curl -X POST "http://localhost:8000/api/football/possession" \
  -F "file=@match.mp4"
```

---

## Running the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
