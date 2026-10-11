# GeoAI Flood Risk - Technology Stack and Implementation Results

This content is prepared for the **Technology Stack** and **Implementation Results** slides of the major-project presentation. It describes the implemented Lakhimpur-Dhemaji flood-susceptibility system, not a trained flood-prediction model.

## Slide: Technology Stack

### Programming and geospatial processing

- **Python 3** - pipeline orchestration and geospatial analysis.
- **Rasterio and NumPy** - raster reading, reprojection, resampling, nodata handling, quantile classification, and raster algebra.
- **GeoPandas and Shapely** - district-boundary handling, coordinate reference system conversion, river clipping, and GeoJSON export.
- **SciPy** - Euclidean distance transform for nearest-river distance and gap filling during web-raster preparation.
- **Matplotlib and Pillow** - continuous colour ramps and compact RGBA PNG map products for the web application.

### Data and spatial inputs

- **Copernicus GLO-30 DEM** - elevation, slope, hillshade, and terrain context.
- **CHIRPS monthly precipitation** - June-September monsoon rainfall for 2019, 2022, and 2024.
- **HydroRIVERS** - river network used to derive distance-to-river exposure.
- **Lakhimpur and Dhemaji study-area boundary** - masks and clips all processing outputs.

### Web visualisation and delivery

- **React 19 + Vite** - component-based frontend, separate screens, and fast development build.
- **Leaflet** - interactive maps, raster overlays, study boundary, rivers, map click events, and comparison views.
- **OpenStreetMap** - no-key reference basemap.
- **HTML/CSS/JavaScript** - responsive dashboard UI, rainfall playback, map legends, selected-location reports, and printable downloads.

### Method

- **Five-class quantile reclassification** - converts each parameter to comparable relative-susceptibility classes.
- **MCDA weighted overlay** - rainfall **40%**, elevation **35%**, river proximity **25%**.

**Presenter note:** The current work is an explainable MCDA susceptibility model. It must not be described as Random Forest, XGBoost, accuracy-validated ML, or a real-time flood-warning system because no labelled, time-aligned flood inventory has been used for training/validation.

## Slide: Implementation Result 1 - Terrain and rainfall preprocessing

### Suggested code snippet

```python
# src/rainfall/process_rainfall.py
reproject(
    source=src_data,
    destination=destination,
    src_transform=src.transform,
    src_crs=src.crs,
    dst_transform=ref.transform,
    dst_crs=ref.crs,
    resampling=Resampling.bilinear,
)

# The DEM mask prevents rainfall values outside the district AOI.
ref_mask = ref.read(1) != ref.nodata
destination[~ref_mask] = -9999.0
```

### Explanation

All monthly CHIRPS rainfall rasters are resampled to the DEM reference grid. Using the same grid, extent, resolution, and nodata mask makes pixel-wise combination valid. The AOI mask prevents rainfall values from appearing in the rectangular bounding box outside the actual Lakhimpur-Dhemaji boundary.

### Result to show

- Monthly rainfall rasters for June, July, August, and September.
- Three monsoon-year sequences: 2019, 2022, and 2024.
- Interactive frontend timeline that lets users play month-to-month spatial variation.

## Slide: Implementation Result 2 - Five-class susceptibility mapping

### Suggested code snippet

```python
# src/export_all_web_assets.py
def classify_by_quantiles(data, mask, higher_is_risk=True, n=5):
    vals = data[mask & np.isfinite(data) & (data >= 0)]
    breaks = np.quantile(vals, np.linspace(0, 1, n + 1))
    cls = np.zeros(data.shape, dtype=np.uint8)
    for i in range(n):
        in_bin = (data >= breaks[i]) & (data < breaks[i + 1])
        cls[in_bin] = (i + 1) if higher_is_risk else (n - i)
    return cls, breaks

# Lower elevation and shorter river distance imply higher flood susceptibility.
elev_cls, _ = classify_by_quantiles(elev_clean, valid_mask, higher_is_risk=False)
rf_cls, _ = classify_by_quantiles(rf_mean_clean, valid_mask, higher_is_risk=True)
riv_cls, _ = classify_by_quantiles(river_dist_clean, valid_mask, higher_is_risk=False)
```

### Explanation

Each input uses the actual distribution within the study area to create five interpretable classes: Very Low, Low, Moderate, High, and Very High. The direction is important: higher rainfall increases susceptibility, while lower elevation and shorter river distance increase susceptibility. Continuous maps preserve original measurements; classified maps provide decision-friendly relative risk categories.

### Result to show

- Elevation continuous, hillshade, slope, and elevation-risk maps.
- Rainfall continuous/monthly maps and rainfall-risk map.
- River-distance continuous map and river-proximity-risk map.
- Map comparison view that presents the original measurement next to the classified susceptibility output.

## Slide: Implementation Result 3 - MCDA combined susceptibility

### Suggested code snippet

```python
# src/export_all_web_assets.py
mcda_score = (
    elev_cls.astype("float32") * 0.35 +
    rf_cls.astype("float32") * 0.40 +
    riv_cls.astype("float32") * 0.25
)

mcda_score_clean = np.where(valid_mask, mcda_score, np.nan)
mcda_cls, mcda_breaks = classify_by_quantiles(
    mcda_score_clean, valid_mask, higher_is_risk=True, n=5
)
save_classified_rgba(mcda_cls, valid_mask, PUBLIC_LAYERS / "combined_risk.png")
```

### Explanation

The system combines the three standardised classes using documented MCDA weights. Rainfall receives the highest weight because monsoon intensity is a direct flood-exposure signal; elevation represents ponding/terrain context; river proximity represents fluvial exposure. The combined score is then reclassified into five relative-susceptibility zones.

### Result to show

- Combined MCDA susceptibility map.
- Reported weights: rainfall 40%, elevation 35%, river proximity 25%.
- Risk-zone distribution from `project_metrics.json`:
  - Very Low: 19.8%
  - Low: 18.9%
  - Moderate: 21.3%
  - High: 19.6%
  - Very High: 20.4%

## Slide: Implementation Result 4 - Interactive decision-support dashboard

### Suggested code snippet

```jsx
// frontend/src/App.jsx
<RasterMap
  activeLayer={activeLayer}
  opacity={opacity}
  rainfallFrame={isMonthlyRainfall ? rainfallFrame : undefined}
/>

{activeLayer === "rainfall" && (
  <RainfallTimeline frame={rainfallFrame} setFrame={setRainfallFrame} />
)}
```

### Explanation

The React frontend presents the processed rasters as geographic overlays on Leaflet maps. Users can switch input parameters, change risk opacity, play a monthly rainfall sequence, compare continuous and classed maps, click locations, and download a location report. The dashboard consumes exported analysis products; it does not alter the underlying spatial model.

### Result to show

- Home dashboard with study statistics.
- Map Explorer with parameter tabs and risk legend.
- Rainfall timeline (2019/2022/2024; June-September).
- Side-by-side evidence-versus-susceptibility map comparison.
- Point Report showing selected coordinates, elevation, rainfall, river distance, MCDA class, and downloadable report.

## One-slide system flow

```text
Copernicus DEM       CHIRPS rainfall       HydroRIVERS
       |                    |                    |
Elevation + slope     Monthly/monsoon       Nearest-river distance
       \                    |                    /
        \---- 5-class relative susceptibility ----/
                         |
          MCDA: 0.35 elevation + 0.40 rainfall + 0.25 river proximity
                         |
     Combined susceptibility raster + web assets + React/Leaflet dashboard
```

## Suggested conclusion slide

The project delivers an explainable geospatial flood-susceptibility workflow for Lakhimpur and Dhemaji. It integrates elevation, monsoon rainfall, and river proximity into an interactive MCDA dashboard. The resulting maps support area prioritisation and location-level interpretation, while future work should add a verified historical flood inventory for formal model validation and predictive ML comparison.
