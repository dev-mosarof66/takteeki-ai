from fastapi import APIRouter, HTTPException, UploadFile, File
import os
import shutil
import uuid
from typing import Optional
import logging
import pandas as pd
from app.config import settings
from football_analysis.tracking_service import TrackingService
from app.utils.excel_generator import generate_match_excel
from app.utils.helpers import ensure_directory

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/football", tags=["Football Analytics"])

# Initialize tracking service
tracking_service = TrackingService()

def get_skip_frames():
    """Determine how many frames to skip. Set to 1 to process every frame."""
    return 1 # Process every frame as requested by user

@router.post("/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a football video and return success status.
    """
    try:
        # Create temp directory if it doesn't exist
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_tracking")
        os.makedirs(temp_dir, exist_ok=True)
        
        # Save uploaded file to temp location
        file_ext = os.path.splitext(file.filename)[1]
        tracking_id = str(uuid.uuid4())
        temp_filename = f"{tracking_id}{file_ext}"
        temp_path = os.path.join(temp_dir, temp_filename)
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Video uploaded: {file.filename} as {temp_filename}")
        
        return {
            "status": "success",
            "message": "Video uploaded successfully",
            "video_id": tracking_id,
            "filename": file.filename
        }
    except Exception as e:
        logger.error(f"Error in upload endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@router.post("/tracking")
async def track_video(file: UploadFile = File(...), match_key: str = "chelsea_man_city"):
    """
    Process a football video and return tracking data.
    """
    try:
        # Create temp directory if it doesn't exist
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_tracking")
        os.makedirs(temp_dir, exist_ok=True)
        
        # Ensure outputs dir exists
        outputs_dir = os.path.join(settings.DATA_DIR, "outputs")
        os.makedirs(outputs_dir, exist_ok=True)
        
        # Save uploaded file to temp location
        file_ext = os.path.splitext(file.filename)[1]
        tracking_id = str(uuid.uuid4())
        temp_filename = f"{tracking_id}{file_ext}"
        temp_path = os.path.join(temp_dir, temp_filename)
        
        # Output video filename
        output_filename = f"annotated_{tracking_id}.mp4"
        output_path = os.path.join(outputs_dir, output_filename)
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Processing tracking for: {file.filename} as {match_key}")
        
        # Process video
        results = await tracking_service.process_video(
            temp_path, 
            match_key=match_key, 
            output_video_path=output_path,
            skip_frames=get_skip_frames()
        )
        
        # Add video URL to results
        results["video_url"] = f"/outputs/{output_filename}"
        
        # Clean up temp file
        os.remove(temp_path)
        
        return results
    except Exception as e:
        logger.error(f"Error in tracking endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Tracking failed: {str(e)}")

@router.post("/metrics")
async def get_metrics(file: UploadFile = File(...), match_key: str = "chelsea_man_city"):
    """
    Process a football video and return only the metrics (passes, tackles, interceptions).
    """
    try:
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_metrics")
        os.makedirs(temp_dir, exist_ok=True)
        
        file_ext = os.path.splitext(file.filename)[1]
        tracking_id = str(uuid.uuid4())
        temp_path = os.path.join(temp_dir, f"{tracking_id}{file_ext}")
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Processing metrics for: {file.filename}")
        
        # Process video without output path to speed up
        results = await tracking_service.process_video(
            temp_path, 
            match_key=match_key,
            skip_frames=get_skip_frames()
        )
        
        # Clean up
        os.remove(temp_path)
        
        # Get final metrics from last frame
        if results["frames"]:
            final_metrics = results["frames"][-1]["metrics"]
            return {
                "status": "success",
                "metrics": final_metrics,
                "total_frames": len(results["frames"])
            }
        
        return {"status": "success", "metrics": {}, "total_frames": 0}
        
    except Exception as e:
        logger.error(f"Error in metrics endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Metrics calculation failed: {str(e)}")

@router.post("/defending-set-piece")
async def detect_set_piece(file: UploadFile = File(...), match_key: str = "chelsea_man_city"):
    """
    Process a football video and return annotated video for set piece detection.
    """
    try:
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_set_piece")
        os.makedirs(temp_dir, exist_ok=True)
        outputs_dir = os.path.join(settings.DATA_DIR, "outputs")
        os.makedirs(outputs_dir, exist_ok=True)
        
        file_ext = os.path.splitext(file.filename)[1]
        tracking_id = str(uuid.uuid4())
        temp_path = os.path.join(temp_dir, f"{tracking_id}{file_ext}")
        
        output_filename = f"set_piece_{tracking_id}.mp4"
        output_path = os.path.join(outputs_dir, output_filename)
        
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Processing set piece detection for: {file.filename}")
        
        await tracking_service.process_video(
            temp_path, 
            match_key=match_key, 
            output_video_path=output_path,
            skip_frames=get_skip_frames()
        )
        
        os.remove(temp_path)
        
        return {
            "status": "success",
            "video_url": f"/outputs/{output_filename}"
        }
        
    except Exception as e:
        logger.error(f"Error in set piece endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Set piece detection failed: {str(e)}")
@router.post("/generate-report")
async def generate_report(file: UploadFile = File(...), match_key: str = "chelsea_man_city"):
    """
    Process a football video, run all analysis, and return an Excel report.
    """
    try:
        temp_dir = os.path.join(settings.UPLOADS_DIR, "temp_reports")
        ensure_directory(temp_dir)
        outputs_dir = os.path.join(settings.DATA_DIR, "outputs")
        ensure_directory(outputs_dir)
        
        file_ext = os.path.splitext(file.filename)[1]
        tracking_id = str(uuid.uuid4())
        temp_path = os.path.join(temp_dir, f"{tracking_id}{file_ext}")
        
        # Save uploaded file
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        logger.info(f"Generating full report for: {file.filename}")
        
        # We also need an output video path for the full analysis tracking call
        output_video_path = os.path.join(outputs_dir, f"report_video_{tracking_id}.mp4")
        
        # 1. Run full tracking analysis (this now includes metrics, tackles, and set pieces in results)
        results = await tracking_service.process_video(
            temp_path, 
            match_key=match_key, 
            output_video_path=output_video_path,
            skip_frames=get_skip_frames()
        )
        
        # 2. Generate Excel report
        excel_filename = f"analysis_{tracking_id}.xlsx"
        excel_path = os.path.join(outputs_dir, excel_filename)
        success = generate_match_excel(results, excel_path)
        
        if not success:
            raise Exception("Excel generation failed")
            
        # Clean up temp video file
        os.remove(temp_path)
        
        return {
            "status": "success",
            "message": "Full report generated successfully",
            "excel_url": f"/outputs/{excel_filename}",
            "video_url": f"/outputs/report_video_{tracking_id}.mp4",
            "frames": results["frames"],
            "metadata": results["metadata"],
            "metrics": results["frames"][-1]["metrics"] if results["frames"] else {}
        }
        
    except Exception as e:
        logger.error(f"Error in generate-report endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Report generation failed: {str(e)}")
