# ============================================================
# TAKTEEKIAI-AI — Dockerfile
# Stack: FastAPI + YOLOv8 (ultralytics) + Supervision (ByteTrack)
#        + SigLIP (HuggingFace) + PyTorch CUDA 12.1
# ============================================================

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# --- Environment ---
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # HuggingFace model cache inside container
    TRANSFORMERS_CACHE=/app/.cache/huggingface \
    HF_HOME=/app/.cache/huggingface \
    # Ultralytics settings cache
    YOLO_CONFIG_DIR=/app/.config/ultralytics \
    # CUDA: expose all GPUs, enable TF32 for faster matmul on Ampere (A10G on g5)
    CUDA_VISIBLE_DEVICES=all \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    TORCH_BACKENDS_CUDNN_BENCHMARK=1

WORKDIR /app

# ---- Step 1: System packages ----
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Python
    python3.11 \
    python3.11-dev \
    python3-pip \
    # Build tools
    build-essential \
    git \
    # OpenCV headless dependencies (libGL, GLib)
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    # FFmpeg (used for video remuxing in tracking_service.py)
    ffmpeg \
    # Network tools
    curl \
    wget \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ---- Step 2: Set python3.11 as default ----
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && python -m pip install --upgrade pip setuptools wheel

# ---- Step 3: PyTorch with CUDA 12.1 (must install BEFORE other deps) ----
RUN pip install --no-cache-dir \
    torch==2.3.1 \
    torchvision==0.18.1 \
    torchaudio==2.3.1 \
    --index-url https://download.pytorch.org/whl/cu121

# ---- Step 4: Roboflow Sports package (ViewTransformer, SoccerPitchConfig) ----
# Not on PyPI — install directly from GitHub
RUN pip install --no-cache-dir \
    "git+https://github.com/roboflow/sports.git"

# ---- Step 5: Python application dependencies ----
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- Step 6: Application code ----
COPY app/ ./app/
COPY frontend/ ./frontend/
COPY football_analysis/ ./football_analysis/

# ---- Step 7: YOLO model weights ----
# yolov8n.pt is small (6MB) — copy it; yolov5x.pt is 174MB — mount via volume
COPY football_analysis/yolov8n.pt ./football_analysis/yolov8n.pt

# ---- Step 8: Data directories ----
RUN mkdir -p data/uploads data/outputs .cache/huggingface .config/ultralytics

# ---- Step 9: Non-root user ----
RUN useradd -m -u 1000 appuser \
    && chown -R appuser:appuser /app
USER appuser

# ---- Port ----
EXPOSE 8000

# ---- Health check ----
HEALTHCHECK --interval=30s --timeout=15s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/ || exit 1

# ---- Start server ----
# workers=1 because SigLIP classifier maintains in-memory state
CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-keep-alive", "120"]
