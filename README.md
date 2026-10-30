# Flood Susceptibility Mapping for Lakhimpur and Dhemaji Districts, Assam, India

A high-resolution Web-GIS decision-support system evaluating flood susceptibility across the flood-prone Upper Brahmaputra alluvial plains using machine learning (Random Forest, XGBoost), Multi-Criteria Decision Analysis (AHP MCDA), and 13 years of satellite flood observations (2014–2026).

---

## 1. Grid & Data Specification

All raster data share an identical reference grid:
- **Coordinate Reference System:** EPSG:4326 (WGS84 Geographic)
- **Pixel Resolution:** 0.0003° (~33 m at 27°N)
- **Dimensions:** 6,666 columns × 5,000 rows (33,330,000 pixels)
- **Top-Left Origin:** 93.60°E, 28.10°N
- **NoData Value:** -9999.0
- **Dtype:** float32

### Environmental & Terrain Factors
- `elevation.tif`: Copernicus 30m Digital Elevation Model
- `slope.tif`: Topographical slope in degrees derived from DEM
- `hand.tif`: Height Above Nearest Drainage (drainage stagnation height)
- `dist_river.tif`: Proximity to HydroRIVERS channels (metres)
- `rain_jjas.tif`: CHIRPS June–September mean monsoon rainfall (mm)
- `rain_max1d.tif`: Maximum 1-day extreme rainfall intensity (mm)
- `ndvi.tif`: Sentinel-2 seasonal Normalized Difference Vegetation Index
- `lulc.tif`: ESA WorldCover 10m land cover classes (one-hot encoded)
- `district_mask.tif`: Binary mask (1 inside Lakhimpur and Dhemaji)
- `jrc_occurrence.tif`: JRC Global Surface Water permanent water occurrence (%)
- `flood_frequency.tif`: Observed years flooded (0 to 13 years)

---

## 2. Pipeline Execution Order

Execute all commands from the project root directory.

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
```

### Step 2: Train & Evaluate Models
Trains Random Forest and XGBoost with `GroupKFold(5)` on `block`, conducts spatial and temporal validations, executes ablation studies, computes SHAP explainability, calculates the AHP MCDA baseline, and exports metrics.
```bash
python src/ml/train.py
```
Outputs saved to `Processed/models/`:
- `best_model.joblib`
- `random_forest.joblib`
- `xgboost.joblib`
- `feature_names.json`
- `metrics.json`
- `plots/shap_summary_rf.png`
- `plots/shap_summary_xgb.png`

### Step 3: Full-Grid Windowed Prediction
Performs chunked windowed reads (250 rows per window) across all 33.3M pixels without ever loading full rasters into memory. Masks out non-district areas and permanent water (`jrc_occurrence < 80`).
```bash
python src/ml/predict_raster.py
```
Outputs saved:
- Probability GeoTIFFs: `Processed/models/rf_probability.tif`, `xgboost_probability.tif`, `mcda_probability.tif`
- 5-Class Map: `Processed/models/susceptibility_5class.tif`
- Downsampled ~100m Copies: `susceptibility_5class_100m.tif`, `susceptibility_probability_100m.tif`
- Web Overlays: `frontend/public/layers/susceptibility_rf.png`, `susceptibility_xgboost.png`, `susceptibility_mcda.png`

### Step 4: Run Unit Tests
Verifies latitude-corrected cell area calculations, rasterio mask clipping, and server-side PDF generation.
```bash
python -m unittest tests/test_zonal_stats.py
```

### Step 5: Start Full-Stack Application
Starts the FastAPI server hosting both the REST API and the production React frontend on port 8000:
```bash
python server.py
```
Open [http://localhost:8000](http://localhost:8000) in your browser.

*(Optional for frontend development with live hot-reloading:)*
```bash
cd frontend
npm run dev
```

---

## 3. Modeling & Validation Architecture

### Features
1. `elevation`
2. `slope`
3. `hand`
4. `dist_river`
5. `rain_jjas`
6. `rain_max1d`
7. `ndvi`
8. `lulc` (One-hot encoded for ESA WorldCover classes 10, 20, 30, 40, 50, 60, 80, 90)

*Leakage Prevention:* `jrc_occurrence`, `flood_freq`, `freq_2014_2022`, `freq_2023_2026`, `row`, `col`, `lon`, `lat`, and `block` are strictly forbidden as input features.

### Validation Setups (Reported Side-by-Side)
1. **Spatial CV:** 5-fold cross-validation grouped by `block` (~11 km spatial blocks) to prevent spatial autocorrelation leakage.
2. **Held-Out Spatial Test:** 20% of spatial blocks held out from all tuning and training.
3. **Temporal Validation:** Trained on 2014–2022 flood occurrences, evaluated on 2023–2026 flood occurrences. Note: 2023–2026 satellite coverage was lower due to cloud obstruction and pass frequency; raw unadjusted recall is reported honestly.

### Results Summary
| Model | Spatial CV AUC | Spatial Test AUC | Temporal Test AUC | F1 Score | Cohen's Kappa |
|---|---|---|---|---|---|
| **Random Forest** | **0.8970** | **0.8761** | **0.9063** | 0.8310 | 0.5844 |
| **XGBoost** | 0.8921 | 0.8733 | 0.8965 | 0.8174 | 0.5686 |
| **AHP MCDA Baseline** | — | 0.6566 | — | 0.7429 | 0.1059 |

### Ablation Study
- **(i) Baseline 4 Factors** (Elevation, Slope, Rainfall, River Distance): AUC = 0.7583
- **(ii) Without HAND**: AUC = 0.8714 (+0.1131 over baseline)
- **(iii) All Features (with HAND + LULC)**: AUC = 0.8761 (+0.1178 over baseline)

---

## 4. API Endpoints

- `POST /api/report`: Accepts GeoJSON polygon or district selection. Clips rasters, computes latitude-corrected area, susceptibility distribution, local factor means vs district average, top 5 local drivers via SHAP, and builds a downloadable PDF.
- `GET /api/report/download/{id}`: Downloads the publication-grade PDF report.
- `GET /api/metrics`: Returns validation metrics, ablation tables, confusion matrices, and AHP weights.
- `GET /api/plots/{plot_name}`: Serves SHAP summary plots.
- `GET /api/boundaries/districts`: Returns Lakhimpur and Dhemaji boundary GeoJSON.

---

## 5. Mandatory Disclaimer

> **Susceptibility assessment for planning support only. Not a flood forecast and not a prediction of flood depth or timing.**
