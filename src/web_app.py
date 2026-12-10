"""
MulaParse Web Application
=========================
FastAPI backend that wraps the pipeline and serves a React frontend.

Usage:
    uvicorn src.web_app:app --reload --host 0.0.0.0 --port 8000
    # or
    python -m src.web_app
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# ── Project paths ─────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw_images"
BRIDGE_DIR = PROJECT_ROOT / "outputs" / "bridge"
LINKED_DIR = DATA_DIR / "linked_outputs"
FRONTEND_BUILD = PROJECT_ROOT / "frontend" / "dist"

app = FastAPI(title="MulaParse API", version="0.1.0")

# CORS middleware for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": "MulaParse API"}


@app.get("/api/images")
async def list_images():
    """List available images in data/raw_images."""
    if not RAW_IMAGES_DIR.exists():
        return {"images": []}
    
    images = []
    for img_path in sorted(RAW_IMAGES_DIR.glob("*.jpg")):
        images.append({
            "id": img_path.stem,
            "filename": img_path.name,
            "path": str(img_path.relative_to(PROJECT_ROOT)),
        })
    
    return {"images": images}


@app.get("/api/image/{image_id}")
async def get_image(image_id: str):
    """Serve an image file."""
    img_path = RAW_IMAGES_DIR / f"{image_id}.jpg"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    
    return FileResponse(img_path, media_type="image/jpeg")


@app.post("/api/upload")
async def upload_image(file: UploadFile = File(...)):
    """Upload a new page image."""
    if not file.filename or not file.filename.lower().endswith(('.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Only JPEG images are supported")
    
    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate a unique filename
    base_name = Path(file.filename).stem
    upload_path = RAW_IMAGES_DIR / file.filename
    counter = 1
    while upload_path.exists():
        upload_path = RAW_IMAGES_DIR / f"{base_name}_{counter}.jpg"
        counter += 1
    
    with upload_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    
    return {
        "id": upload_path.stem,
        "filename": upload_path.name,
        "path": str(upload_path.relative_to(PROJECT_ROOT)),
    }


@app.post("/api/run-pipeline")
async def run_pipeline(request: dict[str, Any]):
    """
    Run the MulaParse pipeline on a specified image.
    
    Request body:
        {
            "image_id": "bhatti_001",
            "use_cached": true  // optional, default false
        }
    """
    image_id = request.get("image_id")
    use_cached = request.get("use_cached", False)
    
    if not image_id:
        raise HTTPException(status_code=400, detail="image_id is required")
    
    image_path = RAW_IMAGES_DIR / f"{image_id}.jpg"
    if not image_path.exists():
        raise HTTPException(status_code=404, detail=f"Image {image_id}.jpg not found")
    
    try:
        import sys
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        
        from src.run_pipeline import run_master_pipeline
        import argparse
        
        # Prepare arguments
        args = argparse.Namespace(
            image=image_path,
            weights=PROJECT_ROOT / "outputs" / "cv_runs" / "sanskrit_layout" / "weights" / "best.pt",
            data_yaml=PROJECT_ROOT / "data" / "yolo_dataset" / "data.yaml",
            eval_split="test",
            imgsz=1024,
            conf=0.25,
            prepare_dataset=False,
            train=False,
            epochs=100,
            batch=4,
            skip_cv_eval=True,  # Skip CV eval for faster web response
            use_cached_bridge=use_cached,
            eval_all_linked=False,
            sim_threshold=0.82,
            gap_penalty=-1.0,
            window_size=2,
            annotator_a=None,
            annotator_b=None,
            gt_ocr=None,
            gt_links=None,
        )
        
        # Run pipeline and capture output
        report = run_master_pipeline(args)
        
        # Load the generated files
        bridge_path = Path(report["artifacts"]["bridge_json"])
        linked_path = Path(report["artifacts"]["linked_json"])
        
        bridge_data = json.loads(bridge_path.read_text(encoding="utf-8"))
        linked_data = json.loads(linked_path.read_text(encoding="utf-8"))
        
        return {
            "status": "success",
            "image_id": image_id,
            "report": report,
            "bridge_data": bridge_data,
            "linked_data": linked_data,
        }
    
    except Exception as e:
        import traceback
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
        )


@app.get("/api/results/{page_id}")
async def get_results(page_id: str):
    """Get cached results for a page if available."""
    bridge_path = BRIDGE_DIR / f"{page_id}_bridge_output.json"
    linked_path = LINKED_DIR / f"{page_id}_linked.json"
    
    if not bridge_path.exists():
        raise HTTPException(status_code=404, detail="No cached results found")
    
    bridge_data = json.loads(bridge_path.read_text(encoding="utf-8"))
    
    linked_data = None
    if linked_path.exists():
        linked_data = json.loads(linked_path.read_text(encoding="utf-8"))
    
    return {
        "page_id": page_id,
        "bridge_data": bridge_data,
        "linked_data": linked_data,
    }


# Serve React frontend in production
if FRONTEND_BUILD.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_BUILD / "assets"), name="assets")
    
    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        """Serve React app for all non-API routes."""
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404)
        
        file_path = FRONTEND_BUILD / full_path
        if file_path.is_file():
            return FileResponse(file_path)
        
        return FileResponse(FRONTEND_BUILD / "index.html")


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "=" * 70)
    print("MulaParse Web Application")
    print("=" * 70)
    print(f"Frontend: http://localhost:8000")
    print(f"API Docs: http://localhost:8000/docs")
    print("=" * 70 + "\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
