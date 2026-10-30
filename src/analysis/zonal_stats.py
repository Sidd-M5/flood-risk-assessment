"""
zonal_stats.py - Zonal statistics, latitude-corrected area calculation,
feature extraction, local SHAP driver ranking, and PDF report generation.
"""

import os
import json
import base64
import io
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import rasterio
from rasterio.mask import mask
import shapely.geometry
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

import sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
from config import CFG


def pixel_area_km2_at_lat(lat_deg: float, pixel_deg: float = 0.0003) -> float:
    """
    Computes latitude-corrected area in km^2 for a square pixel in EPSG:4326.
    Formula:
      height = pixel_deg * 111.132 km
      width  = pixel_deg * 111.320 km * cos(radians(lat))
      area   = height * width
    """
    lat_rad = np.radians(lat_deg)
    h_km = pixel_deg * 111.132
    w_km = pixel_deg * 111.320 * np.cos(lat_rad)
    return float(h_km * w_km)


def compute_polygon_area_km2(geom: dict, pixel_deg: float = 0.0003) -> float:
    """Computes latitude-corrected area of a GeoJSON polygon in km^2 using central latitude."""
    shape = shapely.geometry.shape(geom)
    centroid_lat = shape.centroid.y
    px_area = pixel_area_km2_at_lat(centroid_lat, pixel_deg)
    # Area in square degrees
    deg2_area = shape.area
    # Number of equivalent pixels = deg2_area / (pixel_deg^2)
    n_pixels = deg2_area / (pixel_deg ** 2)
    return float(n_pixels * px_area)


# Cache for district background statistics
_DISTRICT_MEANS = None

def get_district_means() -> Dict[str, float]:
    """Calculates or loads baseline mean for continuous factors across the district."""
    global _DISTRICT_MEANS
    if _DISTRICT_MEANS is not None:
        return _DISTRICT_MEANS
        
    means_file = CFG["models_dir"] / "district_means.json"
    if means_file.exists():
        with open(means_file) as f:
            _DISTRICT_MEANS = json.load(f)
            return _DISTRICT_MEANS
            
    # Sample from training CSV to get honest full-district baseline
    import pandas as pd
    df = pd.read_csv(CFG["training_csv"])
    means = {
        "elevation": round(float(df["elevation"].mean()), 2),
        "slope": round(float(df["slope"].mean()), 2),
        "hand": round(float(df["hand"].mean()), 2),
        "dist_river": round(float(df["dist_river"].mean()), 2),
        "rain_jjas": round(float(df["rain_jjas"].mean()), 2),
        "rain_max1d": round(float(df["rain_max1d"].mean()), 2),
        "ndvi": round(float(df["ndvi"].mean()), 4),
    }
    with open(means_file, "w") as f:
        json.dump(means, f, indent=2)
    _DISTRICT_MEANS = means
    return _DISTRICT_MEANS


def compute_zonal_report(geojson_geom: dict, sample_limit: int = 2000) -> Dict[str, Any]:
    """
    Clips rasters to polygon geometry and computes:
    - Latitude-corrected area (km2) and pixel counts
    - Susceptibility class distribution (counts and percentages)
    - Mean of each factor in selection vs district average
    - Top 5 local drivers using SHAP on up to sample_limit valid pixels
    - Elevation / HAND histogram bins
    - Years-flooded frequency summary (0-13 years)
    """
    geom_list = [geojson_geom]
    shape = shapely.geometry.shape(geojson_geom)
    centroid_lat = shape.centroid.y
    px_area_km2 = pixel_area_km2_at_lat(centroid_lat, pixel_deg=0.0003)
    
    # 1. Clip susceptibility 5-class raster
    class_tif = CFG["models_dir"] / "susceptibility_5class.tif"
    with rasterio.open(class_tif) as src:
        cls_masked, transform = mask(src, geom_list, crop=True, nodata=0, all_touched=False)
        cls_arr = cls_masked[0]
        
    valid_mask = (cls_arr >= 1) & (cls_arr <= 5)
    total_valid_pixels = int(np.sum(valid_mask))
    
    if total_valid_pixels == 0:
        return {
            "error": "The selected area contains no valid study-area land pixels (e.g., outside district or permanent open water)."
        }
        
    total_area_km2 = round(total_valid_pixels * px_area_km2, 2)
    
    # Class distribution
    class_names = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}
    class_dist = []
    class_counts = {}
    for c_id in range(1, 6):
        c_count = int(np.sum(cls_arr == c_id))
        pct = round((c_count / total_valid_pixels) * 100.0, 1)
        area_c = round(c_count * px_area_km2, 2)
        class_counts[c_id] = c_count
        class_dist.append({
            "class_id": c_id,
            "class_name": class_names[c_id],
            "count": c_count,
            "percentage": pct,
            "area_km2": area_c,
        })
        
    # 2. Clip factor rasters & compute means
    factors_to_read = ["elevation", "slope", "hand", "dist_river", "rain_jjas", "rain_max1d", "ndvi", "lulc"]
    factor_data = {}
    for fname in factors_to_read:
        with rasterio.open(CFG["rasters"][fname]) as src:
            f_masked, _ = mask(src, geom_list, crop=True, nodata=-9999.0, all_touched=False)
            factor_data[fname] = f_masked[0]
            
    # Also clip flood_frequency
    with rasterio.open(CFG["rasters"]["flood_frequency"]) as src:
        ff_masked, _ = mask(src, geom_list, crop=True, nodata=-9999.0, all_touched=False)
        ff_arr = ff_masked[0]
        
    # Valid factor pixels in clipped window
    factor_valid = valid_mask.copy()
    for fname in factors_to_read:
        factor_valid &= (factor_data[fname] != -9999.0)
        
    dist_means = get_district_means()
    local_means = {}
    for fname in ["elevation", "slope", "hand", "dist_river", "rain_jjas", "rain_max1d", "ndvi"]:
        vals = factor_data[fname][factor_valid]
        mean_v = float(np.mean(vals)) if len(vals) > 0 else 0.0
        local_means[fname] = {
            "local_mean": round(mean_v, 2 if fname != "ndvi" else 4),
            "district_mean": dist_means.get(fname, 0.0),
            "diff_pct": round(((mean_v - dist_means.get(fname, 1.0)) / (dist_means.get(fname, 1.0) + 1e-6)) * 100.0, 1)
        }
        
    # 3. Elevation & HAND Histograms
    elev_valid = factor_data["elevation"][factor_valid]
    hand_valid = factor_data["hand"][factor_valid]
    
    e_counts, e_bins = np.histogram(elev_valid, bins=8)
    elev_hist = [{"bin": f"{int(e_bins[i])}-{int(e_bins[i+1])}m", "count": int(e_counts[i])} for i in range(len(e_counts))]
    
    h_counts, h_bins = np.histogram(hand_valid, bins=8)
    hand_hist = [{"bin": f"{round(float(h_bins[i]), 1)}-{round(float(h_bins[i+1]), 1)}m", "count": int(h_counts[i])} for i in range(len(h_counts))]
    
    # 4. Years-flooded summary from flood_frequency
    ff_valid = ff_arr[valid_mask & (ff_arr != -9999.0)]
    years_summary = []
    for yr in range(14):
        c = int(np.sum(ff_valid == yr))
        if c > 0 or yr in [0, 1, 2, 5, 8, 10, 13]:
            years_summary.append({
                "years_flooded": yr,
                "pixel_count": c,
                "percentage": round((c / max(1, len(ff_valid))) * 100.0, 1)
            })
            
    # 5. Top 5 local drivers via SHAP
    top_drivers = []
    valid_coords = np.where(factor_valid)
    n_pts = len(valid_coords[0])
    
    if n_pts > 0:
        sample_size = min(sample_limit, n_pts)
        np.random.seed(CFG["random_seed"])
        sample_idx = np.random.choice(n_pts, size=sample_size, replace=False)
        r_samp = valid_coords[0][sample_idx]
        c_samp = valid_coords[1][sample_idx]
        
        # Load best model and feature names
        best_model = joblib.load(CFG["models_dir"] / "best_model.joblib")
        with open(CFG["models_dir"] / "feature_names.json") as f:
            feat_cols = json.load(f)
            
        # Build tabular matrix
        e_s = factor_data["elevation"][r_samp, c_samp]
        s_s = factor_data["slope"][r_samp, c_samp]
        h_s = factor_data["hand"][r_samp, c_samp]
        dr_s = factor_data["dist_river"][r_samp, c_samp]
        rj_s = factor_data["rain_jjas"][r_samp, c_samp]
        rm_s = factor_data["rain_max1d"][r_samp, c_samp]
        nd_s = factor_data["ndvi"][r_samp, c_samp]
        lu_s = factor_data["lulc"][r_samp, c_samp]
        
        dummies_s = [(lu_s == c).astype(np.float32) for c in CFG["lulc_classes"]]
        X_local = np.column_stack([e_s, s_s, h_s, dr_s, rj_s, rm_s, nd_s] + dummies_s)
        
        # Fast SHAP TreeExplainer (imported on demand)
        import shap
        explainer = shap.TreeExplainer(best_model)
        shap_vals = explainer.shap_values(X_local)
        if isinstance(shap_vals, list):
            shap_vals_c1 = shap_vals[1]
        elif len(shap_vals.shape) == 3:
            shap_vals_c1 = shap_vals[:, :, 1]
        else:
            shap_vals_c1 = shap_vals
            
        mean_abs_shap = np.abs(shap_vals_c1).mean(axis=0)
        
        # Aggregate one-hot LULC into single "LULC" driver for intuitive user reporting
        driver_scores = {}
        for feat, val in zip(feat_cols, mean_abs_shap):
            if feat.startswith("lulc_"):
                driver_scores["LULC (Land Cover)"] = driver_scores.get("LULC (Land Cover)", 0.0) + float(val)
            else:
                name_map = {
                    "elevation": "Elevation",
                    "slope": "Slope",
                    "hand": "HAND (Drainage Height)",
                    "dist_river": "Distance to River",
                    "rain_jjas": "Monsoon Rainfall (JJAS)",
                    "rain_max1d": "Max 1-Day Rainfall",
                    "ndvi": "NDVI (Vegetation Index)",
                }
                driver_scores[name_map.get(feat, feat)] = float(val)
                
        sorted_drivers = sorted(driver_scores.items(), key=lambda x: x[1], reverse=True)
        top_drivers = [{"feature": k, "mean_abs_shap": round(v, 4)} for k, v in sorted_drivers[:5]]
        
    return {
        "area_km2": total_area_km2,
        "valid_pixels": total_valid_pixels,
        "class_distribution": class_dist,
        "factor_comparison": local_means,
        "top_drivers": top_drivers,
        "elevation_histogram": elev_hist,
        "hand_histogram": hand_hist,
        "years_flooded_summary": years_summary,
        "disclaimer": CFG["pdf_disclaimer"],
        "model_info": {
            "name": "Random Forest / XGBoost Ensemble",
            "version": "1.0",
            "crs": "EPSG:4326",
            "resolution": "0.0003 deg (~33 m)",
            "sources": "COP30 DEM, MERIT Hydro, HydroRIVERS, CHIRPS, Sentinel-2, ESA WorldCover, JRC Water"
        }
    }


def generate_report_pdf(report_data: Dict[str, Any], output_pdf_path: Path) -> Path:
    """Generates a downloadable publication-grade PDF report from the report JSON data."""
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#083346"),
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#4a6b82"),
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#083346"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#2d3748"),
    )
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Italic"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#718096"),
    )
    
    elements = []
    
    # 1. Header
    elements.append(Paragraph("FLOOD SUSCEPTIBILITY ASSESSMENT REPORT", title_style))
    elements.append(Paragraph("Lakhimpur & Dhemaji Districts, Assam (Upper Brahmaputra Basin)", subtitle_style))
    elements.append(Spacer(1, 10))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#083346"), spaceAfter=10))
    
    # 2. Executive Overview Cards Table
    area_km2 = report_data.get("area_km2", 0)
    high_risk_pct = sum(
        c["percentage"] for c in report_data.get("class_distribution", []) if c["class_id"] in [4, 5]
    )
    top_driver_name = report_data.get("top_drivers", [{}])[0].get("feature", "Elevation / HAND")
    
    summary_data = [
        [
            Paragraph(f"<b>Total Analyzed Area:</b><br/>{area_km2:,.2f} km² (Latitude-corrected)", body_style),
            Paragraph(f"<b>High / Very High Exposure:</b><br/>{high_risk_pct:.1f}% of selected territory", body_style),
            Paragraph(f"<b>Primary Local Driver:</b><br/>{top_driver_name}", body_style),
        ]
    ]
    summary_table = Table(summary_data, colWidths=[180, 180, 180])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f0f7f9")),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor("#cbd5e0")),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    elements.append(summary_table)
    elements.append(Spacer(1, 12))
    
    # 3. Susceptibility Class Distribution Table & Chart
    elements.append(Paragraph("1. Susceptibility Class Breakdown", heading_style))
    
    class_table_rows = [["Class", "Susceptibility Level", "Area (km²)", "% of Selection"]]
    for c in report_data.get("class_distribution", []):
        class_table_rows.append([
            str(c["class_id"]),
            c["class_name"],
            f"{c['area_km2']:.2f}",
            f"{c['percentage']:.1f}%",
        ])
        
    class_table = Table(class_table_rows, colWidths=[60, 200, 140, 140])
    class_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#083346")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ALIGN', (1, 1), (1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    elements.append(class_table)
    elements.append(Spacer(1, 12))
    
    # Generate Server-side Matplotlib charts for the PDF
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 2.8))
    
    # (a) Donut chart of classes
    labels = [c["class_name"] for c in report_data["class_distribution"]]
    sizes = [c["count"] for c in report_data["class_distribution"]]
    c_colors = ["#1b7a6b", "#8cb369", "#e9c46a", "#c97a2e", "#a63a2e"]
    
    ax1.pie(sizes, labels=labels, colors=c_colors, autopct='%1.1f%%', startangle=140,
            textprops={'fontsize': 8}, wedgeprops=dict(width=0.45, edgecolor='w'))
    ax1.set_title("Susceptibility Distribution", fontsize=10, fontweight="bold", pad=8)
    
    # (b) Top 5 local drivers bar chart
    drivers = report_data.get("top_drivers", [])
    if drivers:
        d_names = [d["feature"] for d in reversed(drivers)]
        d_vals = [d["mean_abs_shap"] for d in reversed(drivers)]
        ax2.barh(d_names, d_vals, color="#2b9da0", edgecolor="#1a6e70", height=0.55)
        ax2.set_xlabel("Mean |SHAP| (Local Impact)", fontsize=8)
        ax2.set_title("Top Local Flood Drivers", fontsize=10, fontweight="bold", pad=8)
        ax2.tick_params(axis='both', which='major', labelsize=8)
    else:
        ax2.text(0.5, 0.5, "Insufficient sample for SHAP", ha="center", va="center")
        
    plt.tight_layout()
    chart_buf = io.BytesIO()
    plt.savefig(chart_buf, format="png", dpi=200)
    plt.close(fig)
    chart_buf.seek(0)
    
    elements.append(RLImage(chart_buf, width=540, height=189))
    elements.append(Spacer(1, 12))
    
    # 4. Factor Comparison Table (Local selection vs District Average)
    elements.append(Paragraph("2. Environmental & Topographical Context (Selection vs District)", heading_style))
    f_rows = [["Factor", "Selection Mean", "District Average", "Relative Deviation"]]
    name_map = {
        "elevation": "Elevation (m)",
        "slope": "Slope (°)",
        "hand": "HAND Height (m)",
        "dist_river": "Distance to River (m)",
        "rain_jjas": "Monsoon Rainfall (mm)",
        "rain_max1d": "Max 1-Day Rain (mm)",
        "ndvi": "NDVI Index",
    }
    for k, v in report_data.get("factor_comparison", {}).items():
        diff_str = f"{v['diff_pct']:+.1f}%"
        f_rows.append([name_map.get(k, k), str(v["local_mean"]), str(v["district_mean"]), diff_str])
        
    f_table = Table(f_rows, colWidths=[180, 120, 120, 120])
    f_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#083346")),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('ALIGN', (0, 1), (0, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e0")),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
        ('PADDING', (0, 0), (-1, -1), 4),
    ]))
    elements.append(f_table)
    elements.append(Spacer(1, 14))
    
    # 5. Metadata and Mandatory Disclaimer
    elements.append(Paragraph("3. Model Specifications & Governance", heading_style))
    mod_info = report_data.get("model_info", {})
    elements.append(Paragraph(
        f"<b>Model:</b> {mod_info.get('name')} | <b>Grid Resolution:</b> {mod_info.get('resolution')} | <b>CRS:</b> {mod_info.get('crs')}<br/>"
        f"<b>Data Sources:</b> {mod_info.get('sources')}",
        body_style
    ))
    elements.append(Spacer(1, 8))
    elements.append(Paragraph(f"<b>Official Disclaimer:</b> {report_data.get('disclaimer')}", disclaimer_style))
    
    doc.build(elements)
    print(f"[generate_report_pdf] Successfully built PDF: {output_pdf_path}")
    return output_pdf_path
