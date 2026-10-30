"""
server.py - FastAPI backend for the GeoAI Flood Susceptibility Mapping system.

Endpoints:
- POST /api/report             : Computes zonal statistics and PDF report from GeoJSON polygon
- GET  /api/report/download/{id}: Downloads the generated PDF report
- GET  /api/metrics            : Returns complete model validation metrics, ablation, and AHP weights
- GET  /api/plots/{filename}   : Serves SHAP summary plots and training figures
- GET  /api/boundaries/districts: Returns districts GeoJSON
- /layers/*                    : Static mount for raster assets
"""

import os
import json
import uuid
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import FastAPI, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import CFG, PROJECT_ROOT
from src.analysis.zonal_stats import compute_zonal_report, generate_report_pdf

app = FastAPI(
    title="Flood Susceptibility Mapping API",
    description="Decision-support API for Lakhimpur and Dhemaji districts, Assam",
    version="1.0.0",
)

# Enable CORS for local development and UI integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Reports storage directory
REPORTS_DIR = CFG["models_dir"].parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/api/metrics")
def get_metrics():
    """Returns the complete model evaluation and insights metadata."""
    metrics_path = CFG["metrics_json"]
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Metrics not yet generated. Run train.py first.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/plots/{plot_name}")
def get_plot(plot_name: str):
    """Serves generated SHAP summary and training plots."""
    plot_file = CFG["plots_dir"] / plot_name
    if not plot_file.exists():
        raise HTTPException(status_code=404, detail=f"Plot '{plot_name}' not found.")
    return FileResponse(plot_file, media_type="image/png")


@app.get("/api/boundaries/districts")
def get_district_boundaries():
    """Returns the district boundary GeoJSON for Lakhimpur and Dhemaji."""
    geojson_path = CFG["public_layers_dir"] / "districts.geojson"
    if not geojson_path.exists():
        raise HTTPException(status_code=404, detail="Districts GeoJSON not found.")
    with open(geojson_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.post("/api/report")
def create_area_report(payload: Dict[str, Any] = Body(...)):
    """
    Accepts GeoJSON geometry (drawn polygon or selected district/block).
    Clips rasters, computes zonal stats, local SHAP drivers, generates PDF,
    and returns comprehensive JSON plus PDF download link.
    """
    geometry = payload.get("geometry")
    if not geometry:
        # Check if entire payload is GeoJSON feature/geometry
        if payload.get("type") in ["Polygon", "MultiPolygon"]:
            geometry = payload
        elif payload.get("type") == "Feature":
            geometry = payload.get("geometry")
        else:
            raise HTTPException(status_code=400, detail="Missing valid GeoJSON 'geometry' in request body.")

    report = compute_zonal_report(geometry, sample_limit=CFG["report_shap_sample"])
    if "error" in report:
        return JSONResponse(status_code=422, content=report)

    report_id = str(uuid.uuid4())[:8]
    pdf_filename = f"flood_report_{report_id}.pdf"
    pdf_path = REPORTS_DIR / pdf_filename

    # Build PDF server-side using the exact same JSON
    generate_report_pdf(report, pdf_path)

    return {
        "report_id": report_id,
        "pdf_download_url": f"/api/report/download/{report_id}",
        "report": report,
    }


@app.get("/api/report/download/{report_id}")
def download_pdf(report_id: str):
    """Downloads the generated PDF report."""
    pdf_path = REPORTS_DIR / f"flood_report_{report_id}.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="Report PDF not found or expired.")
    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"flood_susceptibility_report_{report_id}.pdf",
    )


# Mount static layers directory
if CFG["public_layers_dir"].exists():
    app.mount("/layers", StaticFiles(directory=str(CFG["public_layers_dir"])), name="layers")

# Mount frontend/dist for complete standalone full-stack serving
frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    print("=" * 66)
    print("  GeoAI Flood Susceptibility Mapping Server")
    print(f"  Web Dashboard: http://localhost:{CFG['server_port']}")
    print(f"  API Docs:      http://localhost:{CFG['server_port']}/docs")
    print("  Press Ctrl+C to terminate.")
    print("=" * 66)
    uvicorn.run("server:app", host=CFG["server_host"], port=CFG["server_port"], reload=False)
