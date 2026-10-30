import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend,
} from "chart.js";
import { Line, Bar, Doughnut } from "react-chartjs-2";
import { apiUrl, getLayerJson, layerUrl, fetchMetrics, postAreaReport } from "./api";

// Register Chart.js components
ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend
);

// Unified Layer Catalog
const layerSets = {
  // Machine Learning & Baseline Susceptibility Maps
  rf_model: {
    category: "susceptibility",
    label: "Random Forest (Best ML)",
    subtitle: "High-resolution multi-factor ML susceptibility model",
    risk: layerUrl("susceptibility_rf.png"),
    unit: "flood susceptibility probability",
  },
  xgb_model: {
    category: "susceptibility",
    label: "XGBoost Classifier",
    subtitle: "Gradient boosted decision tree flood susceptibility",
    risk: layerUrl("susceptibility_xgboost.png"),
    unit: "flood susceptibility probability",
  },
  mcda_model: {
    category: "susceptibility",
    label: "AHP MCDA Baseline",
    subtitle: "Saaty Analytical Hierarchy Process weighted overlay",
    risk: layerUrl("susceptibility_mcda.png"),
    unit: "AHP multi-criteria susceptibility index",
  },
  // Terrain & Environmental Factors
  elevation: {
    category: "factor",
    label: "Elevation & Terrain",
    subtitle: "Copernicus 30m Digital Elevation Model",
    risk: layerUrl("elevation_risk.png"),
    continuous: layerUrl("elevation_continuous.png"),
    hillshade: layerUrl("elevation_hillshade.png"),
    extra: layerUrl("slope_continuous.png"),
    unit: "metres above sea level",
  },
  slope: {
    category: "factor",
    label: "Terrain Slope",
    subtitle: "Topographical slope derived from DEM",
    risk: layerUrl("slope_risk.png"),
    continuous: layerUrl("slope_continuous.png"),
    unit: "slope in degrees",
  },
  hand: {
    category: "factor",
    label: "HAND (Drainage Height)",
    subtitle: "Height Above Nearest Drainage",
    risk: layerUrl("hand_continuous.png"),
    continuous: layerUrl("hand_continuous.png"),
    unit: "vertical distance to drainage (metres)",
  },
  river: {
    category: "factor",
    label: "Distance to River",
    subtitle: "HydroRIVERS proximity exposure surface",
    risk: layerUrl("river_proximity_risk.png"),
    continuous: layerUrl("river_distance_continuous.png"),
    unit: "distance from river channel (metres)",
  },
  rainfall: {
    category: "factor",
    label: "Monsoon Rainfall",
    subtitle: "CHIRPS monsoon precipitation",
    risk: layerUrl("rainfall_risk.png"),
    continuous: layerUrl("rainfall_continuous.png"),
    unit: "millimetres (June–September)",
  },
  ndvi: {
    category: "factor",
    label: "NDVI (Vegetation Index)",
    subtitle: "Sentinel-2 Normalized Difference Vegetation Index",
    risk: layerUrl("ndvi_continuous.png"),
    continuous: layerUrl("ndvi_continuous.png"),
    unit: "vegetation index (-1 to 1)",
  },
  lulc: {
    category: "factor",
    label: "LULC (Land Cover)",
    subtitle: "ESA WorldCover 10m Land Use & Land Cover",
    risk: layerUrl("lulc_discrete.png"),
    continuous: layerUrl("lulc_discrete.png"),
    unit: "discrete land use class",
  },
};

function Logo({ compact = false }) {
  return (
    <div className={`brand ${compact ? "brand--compact" : ""}`}>
      <img className="brand-mark" src={apiUrl("/geoai-logo.png")} alt="" />
      {!compact && (
        <span className="brand-copy">
          <strong>GeoAI Flood Risk</strong>
          <small>
            Lakhimpur & Dhemaji
            <br />
            Upper Brahmaputra Basin
          </small>
        </span>
      )}
    </div>
  );
}

function SplashScreen({ onFinish }) {
  return (
    <div className="splash" aria-label="Loading GeoAI Flood Risk">
      <div className="splash-orbit" />
      <Logo compact />
      <p>GeoAI Flood Risk</p>
      <span>Multi-Model Flood Susceptibility System</span>
      <button onClick={onFinish}>Skip intro</button>
    </div>
  );
}

function Header({ active, onNavigate }) {
  const nav = [
    ["home", "Home"],
    ["explorer", "Map Explorer"],
    ["report", "Area Report"],
    ["insights", "Model Insights"],
    ["about", "About & Sources"],
  ];
  return (
    <header className="site-header">
      <button className="brand-button" onClick={() => onNavigate("home")} aria-label="Go to home">
        <Logo />
      </button>
      <nav aria-label="Main navigation">
        {nav.map(([key, label]) => (
          <button
            key={key}
            className={active === key ? "active" : ""}
            onClick={() => onNavigate(key)}
          >
            {label}
          </button>
        ))}
      </nav>
    </header>
  );
}

function Footer({ onNavigate }) {
  return (
    <footer className="site-footer">
      <button onClick={() => onNavigate("about")}>About & Sources</button>
      <p>© {new Date().getFullYear()} <strong>GeoAI Decision-Support System</strong></p>
      <span>Lakhimpur & Dhemaji, Assam</span>
    </footer>
  );
}

function RiskLegend() {
  return (
    <div className="legend risk-legend">
      <span><i className="risk-1" />Very Low (&lt;20%)</span>
      <span><i className="risk-2" />Low (20-40%)</span>
      <span><i className="risk-3" />Moderate (40-60%)</span>
      <span><i className="risk-4" />High (60-80%)</span>
      <span><i className="risk-5" />Very High (&gt;80%)</span>
    </div>
  );
}

function ContinuousLegend({ layer, context }) {
  const legend = {
    elevation: context === "hillshade"
      ? { className: "legend-hillshade", low: "Shadowed", high: "Illuminated" }
      : context === "slope"
        ? { className: "legend-slope", low: "Gentle (0°)", high: "Steep (45°+)" }
        : { className: "legend-elevation", low: "Low (~50m)", high: "High (~500m+)" },
    slope: { className: "legend-slope", low: "0° (Flat)", high: "45°+ (Steep)" },
    hand: { className: "legend-elevation", low: "0m (At drainage)", high: "30m+ (Upland)" },
    rainfall: { className: "legend-rainfall", low: "Lower rainfall", high: "Higher rainfall" },
    river: { className: "legend-river", low: "Near channel (0m)", high: "Far (5km+)" },
    ndvi: { className: "legend-elevation", low: "Low vegetation / water", high: "Dense canopy" },
    lulc: { className: "legend-combined", low: "Water / Wetland", high: "Cropland / Forest" },
  }[layer] || { className: "legend-combined", low: "Low", high: "High" };

  return (
    <div className="continuous-key">
      <span>{legend.low}</span>
      <i className={legend.className} />
      <span>{legend.high}</span>
    </div>
  );
}

function RasterMap({
  activeLayer,
  opacity = 0.75,
  onPoint,
  rainfallFrame,
  rainfallMode = "risk",
  showBoundary = true,
  showRivers = true,
  historicalYear = null,
  polygonGeoJSON = null,
  onMapClick = null,
}) {
  const element = useRef(null);
  const map = useRef(null);
  const raster = useRef(null);
  const contextRaster = useRef(null);
  const histRaster = useRef(null);
  const boundaryLayer = useRef(null);
  const riversLayer = useRef(null);
  const drawnPolygonLayer = useRef(null);
  const bounds = useRef(null);
  const pointMarker = useRef(null);
  const [mapReady, setMapReady] = useState(false);

  useEffect(() => {
    let alive = true;
    if (!element.current || map.current) return undefined;
    const instance = L.map(element.current, {
      zoomControl: true,
      scrollWheelZoom: true,
      attributionControl: true,
    });
    map.current = instance;

    // Basemap: CartoDB Positron for clean cartographic contrast
    L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors &copy; CARTO",
    }).addTo(instance);

    Promise.all([
      getLayerJson("unified_bounds.json"),
      getLayerJson("districts.geojson").catch(() => getLayerJson("boundary.geojson")),
      getLayerJson("rivers.geojson"),
    ])
      .then(([extent, boundary, rivers]) => {
        if (!alive) return;
        bounds.current = [
          [extent.south, extent.west],
          [extent.north, extent.east],
        ];
        instance.fitBounds(bounds.current, { padding: [12, 12] });

        riversLayer.current = L.geoJSON(rivers, {
          style: { color: "#238d9a", weight: 1.2, opacity: 0.75 },
        }).addTo(instance);

        boundaryLayer.current = L.geoJSON(boundary, {
          style: { color: "#083346", weight: 2.2, fillOpacity: 0.04, fillColor: "#103b4d" },
        }).addTo(instance);

        setMapReady(true);
      })
      .catch(() => instance.setView([27.45, 94.38], 9));

    instance.on("click", (e) => {
      if (onMapClick) {
        onMapClick(e.latlng);
      } else {
        if (pointMarker.current) pointMarker.current.remove();
        pointMarker.current = L.marker(e.latlng, {
          icon: L.divIcon({
            className: "location-pin",
            html: "<span>⌖</span>",
            iconSize: [34, 42],
            iconAnchor: [17, 40],
          }),
        }).addTo(instance);
        onPoint?.(e.latlng);
      }
    });

    return () => {
      alive = false;
      instance.remove();
      map.current = null;
    };
  }, [onPoint, onMapClick]);

  // Update vectors visibility
  useEffect(() => {
    if (!map.current) return;
    if (boundaryLayer.current) {
      if (showBoundary) boundaryLayer.current.addTo(map.current);
      else boundaryLayer.current.remove();
    }
    if (riversLayer.current) {
      if (showRivers) riversLayer.current.addTo(map.current);
      else riversLayer.current.remove();
    }
  }, [showBoundary, showRivers, mapReady]);

  // Update Drawn Polygon
  useEffect(() => {
    if (!map.current) return;
    if (drawnPolygonLayer.current) {
      drawnPolygonLayer.current.remove();
      drawnPolygonLayer.current = null;
    }
    if (polygonGeoJSON) {
      drawnPolygonLayer.current = L.geoJSON(polygonGeoJSON, {
        style: {
          color: "#e63946",
          weight: 3,
          fillColor: "#e63946",
          fillOpacity: 0.25,
          dashArray: "4, 6",
        },
      }).addTo(map.current);
      try {
        map.current.fitBounds(drawnPolygonLayer.current.getBounds(), { padding: [25, 25] });
      } catch (err) {}
    }
  }, [polygonGeoJSON, mapReady]);

  // Update Raster Layers
  useEffect(() => {
    if (!map.current || !bounds.current) return;
    if (raster.current) raster.current.remove();
    if (contextRaster.current) contextRaster.current.remove();
    if (histRaster.current) histRaster.current.remove();

    const item = layerSets[activeLayer];
    if (!item) return;

    if (activeLayer === "rainfall" && rainfallFrame && rainfallMode === "continuous") {
      const rainfallSurface = layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}_continuous.png`);
      contextRaster.current = L.imageOverlay(rainfallSurface, bounds.current, {
        opacity: Math.min(opacity, 0.85),
      }).addTo(map.current);
    } else {
      const riskSurface =
        activeLayer === "rainfall" && rainfallFrame
          ? layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}.png`)
          : item.risk;
      raster.current = L.imageOverlay(riskSurface, bounds.current, { opacity }).addTo(map.current);
    }

    // Historical flood mask overlay
    if (historicalYear) {
      const histUrl = layerUrl(`flood_masks/mask_${historicalYear}.png`);
      histRaster.current = L.imageOverlay(histUrl, bounds.current, { opacity: 0.7 }).addTo(map.current);
    }

    raster.current?.bringToBack();
    contextRaster.current?.bringToBack();
  }, [activeLayer, opacity, mapReady, rainfallFrame, rainfallMode, historicalYear]);

  return (
    <div
      ref={element}
      className="leaflet-map"
      aria-label={`${layerSets[activeLayer]?.label || "Flood"} interactive map`}
    />
  );
}

function RainfallTimeline({ frame, setFrame, compact = false }) {
  const months = [
    { value: "06", label: "Jun" },
    { value: "07", label: "Jul" },
    { value: "08", label: "Aug" },
    { value: "09", label: "Sep" },
  ];
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return undefined;
    const timer = setInterval(() => {
      setFrame((current) => ({
        ...current,
        month: months[(months.findIndex((item) => item.value === current.month) + 1) % months.length].value,
      }));
    }, 900);
    return () => clearInterval(timer);
  }, [playing, setFrame]);

  return (
    <div className={`rainfall-timeline ${compact ? "rainfall-timeline--compact" : ""}`}>
      <span>Monsoon timeline</span>
      <div className="year-pills">
        {["2019", "2022", "2024"].map((year) => (
          <button
            className={frame.year === year ? "chosen" : ""}
            key={year}
            onClick={() => setFrame((current) => ({ ...current, year }))}
          >
            {year}
          </button>
        ))}
      </div>
      <button
        className="play-button"
        onClick={() => setPlaying((value) => !value)}
        aria-label={playing ? "Pause" : "Play"}
      >
        {playing ? "Ⅱ" : "▶"}
      </button>
      <input
        aria-label="Rainfall month"
        type="range"
        min="6"
        max="9"
        value={Number(frame.month)}
        onChange={(event) =>
          setFrame((current) => ({
            ...current,
            month: String(event.target.value).padStart(2, "0"),
          }))
        }
      />
      <b>{months.find((item) => item.value === frame.month)?.label}</b>
    </div>
  );
}

// ==========================================
// SCREEN 1: HOME
// ==========================================
function HomeScreen({ metrics, onNavigate }) {
  const bestModel = metrics?.best_model || "Random Forest";
  const spatialAuc = metrics?.comparison_table?.spatial_test?.["Random Forest"]?.auc || "0.876";
  const highRiskPct = metrics?.comparison_table?.spatial_test?.["Random Forest"]?.f1 || "0.831";

  return (
    <section className="home-screen">
      <div className="topography" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
      <div className="hero-content">
        <p className="eyebrow">GeoAI Decision-Support System</p>
        <h1>
          Flood Susceptibility Mapping
          <br />
          Lakhimpur & Dhemaji, Assam
        </h1>
        <p className="hero-copy">
          High-resolution machine learning flood susceptibility mapping across the flood-prone Upper
          Brahmaputra alluvial plains using Copernicus DEM, HydroRIVERS, CHIRPS, and Sentinel-2.
        </p>
        <div className="stat-row">
          <article className="stat-card">
            <span className="stat-icon">★</span>
            <div>
              <strong>{spatialAuc} AUC</strong>
              <p>Held-out spatial test AUC ({bestModel})</p>
            </div>
          </article>
          <article className="stat-card">
            <span className="stat-icon">☁</span>
            <div>
              <strong>33 m Grid</strong>
              <p>0.0003° resolution across 33+ million pixels</p>
            </div>
          </article>
          <article className="stat-card">
            <span className="stat-icon">≋</span>
            <div>
              <strong>13 Years</strong>
              <p>2014–2026 satellite historical flood inventory</p>
            </div>
          </article>
        </div>
        <div style={{ display: "flex", gap: "14px", marginTop: "10px" }}>
          <button className="primary-action" onClick={() => onNavigate("explorer")}>
            Explore Map Layers <span>→</span>
          </button>
          <button className="secondary-action" onClick={() => onNavigate("report")}>
            Custom Area Report <span>↗</span>
          </button>
        </div>
      </div>
      <aside className="home-note">
        <span>i</span> Multi-model outputs (Random Forest, XGBoost, AHP MCDA), factor layers, and custom polygon reports are available.
      </aside>
    </section>
  );
}

// ==========================================
// SCREEN 2: MAP EXPLORER
// ==========================================
function ExplorerScreen({ metrics }) {
  const [activeLayer, setActiveLayer] = useState("rf_model");
  const [opacity, setOpacity] = useState(0.75);
  const [rainfallFrame, setRainfallFrame] = useState({ year: "2024", month: "06" });
  const [rainfallView, setRainfallView] = useState("risk");
  const [showBoundary, setShowBoundary] = useState(true);
  const [showRivers, setShowRivers] = useState(true);
  const [historicalYear, setHistoricalYear] = useState(null);
  const [selectedPoint, setSelectedPoint] = useState(null);

  const item = layerSets[activeLayer];

  return (
    <section className="screen explorer-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Interactive Geo-Viewer</p>
          <h1>Multi-Model Flood Evidence</h1>
          <p>
            Toggle between trained ML models (Random Forest, XGBoost), AHP MCDA baseline, individual environmental
            factors, and 13 years of historical flood masks (2014–2026).
          </p>
        </div>
      </div>

      <div className="explorer-layout">
        <aside className="layer-panel">
          <p className="panel-kicker">SUSCEPTIBILITY MODELS</p>
          {["rf_model", "xgb_model", "mcda_model"].map((key) => {
            const l = layerSets[key];
            return (
              <button
                key={key}
                className={activeLayer === key ? "layer-tab selected" : "layer-tab"}
                onClick={() => {
                  setActiveLayer(key);
                  setHistoricalYear(null);
                }}
              >
                <strong>{l.label}</strong>
                <small>{l.subtitle}</small>
              </button>
            );
          })}

          <p className="panel-kicker" style={{ marginTop: "18px" }}>
            ENVIRONMENTAL & TERRAIN FACTORS
          </p>
          {["elevation", "slope", "hand", "river", "rainfall", "ndvi", "lulc"].map((key) => {
            const l = layerSets[key];
            return (
              <button
                key={key}
                className={activeLayer === key ? "layer-tab selected" : "layer-tab"}
                onClick={() => {
                  setActiveLayer(key);
                  setHistoricalYear(null);
                }}
              >
                <strong>{l.label}</strong>
                <small>{l.subtitle}</small>
              </button>
            );
          })}

          <p className="panel-kicker" style={{ marginTop: "18px" }}>
            HISTORICAL FLOOD INVENTORY
          </p>
          <div style={{ padding: "0 6px" }}>
            <label style={{ fontSize: "12px", color: "#365361", fontWeight: "600", display: "block", marginBottom: "6px" }}>
              Yearly Flood Mask (2014–2026)
            </label>
            <select
              value={historicalYear || ""}
              onChange={(e) => setHistoricalYear(e.target.value ? Number(e.target.value) : null)}
              style={{ width: "100%", padding: "7px", borderRadius: "5px", border: "1px solid #b9d2cf" }}
            >
              <option value="">None (Turn off historical mask)</option>
              {Array.from({ length: 13 }, (_, i) => 2014 + i).map((yr) => (
                <option key={yr} value={yr}>
                  {yr} Flood Inundation Map
                </option>
              ))}
            </select>
          </div>

          <p className="panel-kicker" style={{ marginTop: "18px" }}>
            LAYER CONTROLS
          </p>
          <div className="control-block" style={{ border: 0, padding: 0, margin: "0 4px" }}>
            <label htmlFor="opacity">
              Layer Opacity <output>{Math.round(opacity * 100)}%</output>
            </label>
            <input
              id="opacity"
              type="range"
              min="15"
              max="95"
              value={opacity * 100}
              onChange={(e) => setOpacity(Number(e.target.value) / 100)}
            />
          </div>

          <div style={{ marginTop: "14px", display: "flex", flexDirection: "column", gap: "8px" }}>
            <label style={{ fontSize: "12px", display: "flex", alignItems: "center", gap: "6px", color: "#365361", cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={showBoundary}
                onChange={(e) => setShowBoundary(e.target.checked)}
              />
              Show District Boundaries
            </label>
            <label style={{ fontSize: "12px", display: "flex", alignItems: "center", gap: "6px", color: "#365361", cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={showRivers}
                onChange={(e) => setShowRivers(e.target.checked)}
              />
              Show River Network
            </label>
          </div>

          {activeLayer === "rainfall" && (
            <div className="control-block">
              <div className="view-switch">
                <button
                  className={rainfallView === "risk" ? "chosen" : ""}
                  onClick={() => setRainfallView("risk")}
                >
                  Risk Classes
                </button>
                <button
                  className={rainfallView === "monthly" ? "chosen" : ""}
                  onClick={() => setRainfallView("monthly")}
                >
                  Monthly Surface
                </button>
              </div>
              <RainfallTimeline frame={rainfallFrame} setFrame={setRainfallFrame} />
            </div>
          )}

          <div className="map-key">
            <b>{item.category === "susceptibility" ? "Susceptibility Classes" : `${item.label} Legend`}</b>
            {item.category === "susceptibility" ? (
              <RiskLegend />
            ) : (
              <ContinuousLegend layer={activeLayer} />
            )}
            {historicalYear && (
              <div style={{ marginTop: "10px", fontSize: "11px", color: "#0066cc", display: "flex", alignItems: "center", gap: "6px" }}>
                <span style={{ display: "inline-block", width: "12px", height: "12px", background: "#1e90ff", borderRadius: "2px" }} />
                <span>Observed Flooded ({historicalYear})</span>
              </div>
            )}
          </div>
        </aside>

        <div className="map-frame">
          <div className="map-title">
            <div>
              <p>{item.label}</p>
              <span>{item.subtitle}</span>
            </div>
            <span className="live-dot">Active Surface</span>
          </div>
          <RasterMap
            activeLayer={activeLayer}
            opacity={opacity}
            rainfallFrame={activeLayer === "rainfall" ? rainfallFrame : undefined}
            rainfallMode={rainfallView === "monthly" ? "continuous" : "risk"}
            showBoundary={showBoundary}
            showRivers={showRivers}
            historicalYear={historicalYear}
            onPoint={setSelectedPoint}
          />
          <div className="map-caption">
            Use the left parameter panel to toggle between models, terrain variables, and yearly flood maps.
            {selectedPoint && (
              <span style={{ marginLeft: "12px", fontWeight: "600", color: "#166a70" }}>
                Clicked: {selectedPoint.lat.toFixed(4)}°N, {selectedPoint.lng.toFixed(4)}°E
              </span>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

// ==========================================
// SCREEN 3: AREA REPORT (POLYGON QUERY + PDF)
// ==========================================
function AreaReportScreen() {
  const [drawingMode, setDrawingMode] = useState(false);
  const [drawnPoints, setDrawnPoints] = useState([]);
  const [districtsGeo, setDistrictsGeo] = useState(null);
  const [activeGeoJSON, setActiveGeoJSON] = useState(null);
  const [reportResult, setReportResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);

  // Load district boundaries for quick selection
  useEffect(() => {
    getLayerJson("districts.geojson")
      .then(setDistrictsGeo)
      .catch(() => setDistrictsGeo(null));
  }, []);

  const handleMapClick = (latlng) => {
    if (!drawingMode) return;
    const newPt = [Number(latlng.lng.toFixed(5)), Number(latlng.lat.toFixed(5))];
    const updated = [...drawnPoints, newPt];
    setDrawnPoints(updated);

    if (updated.length >= 3) {
      // Form closed polygon for preview
      setActiveGeoJSON({
        type: "Polygon",
        coordinates: [[...updated, updated[0]]],
      });
    }
  };

  const handleSelectDistrict = (districtName) => {
    if (!districtsGeo) return;
    const feat = districtsGeo.features.find(
      (f) =>
        f.properties?.ADM2_NAME?.toLowerCase() === districtName.toLowerCase() ||
        f.properties?.DISTRICT?.toLowerCase() === districtName.toLowerCase()
    );
    if (feat) {
      setDrawnPoints([]);
      setDrawingMode(false);
      setActiveGeoJSON(feat.geometry);
      triggerReport(feat.geometry, districtName);
    }
  };

  const finishPolygon = () => {
    if (drawnPoints.length < 3) {
      alert("A polygon requires at least 3 points. Click on the map to add vertices.");
      return;
    }
    const closedGeom = {
      type: "Polygon",
      coordinates: [[...drawnPoints, drawnPoints[0]]],
    };
    setActiveGeoJSON(closedGeom);
    setDrawingMode(false);
    triggerReport(closedGeom, "Custom Drawn Polygon");
  };

  const resetSelection = () => {
    setDrawnPoints([]);
    setDrawingMode(false);
    setActiveGeoJSON(null);
    setReportResult(null);
    setErrorMsg(null);
  };

  const triggerReport = async (geom, name) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await postAreaReport(geom, name);
      setReportResult(res);
    } catch (err) {
      setErrorMsg(err.message);
    } finally {
      setLoading(false);
    }
  };

  // Prepare Chart.js data
  const classDonutData = useMemo(() => {
    if (!reportResult?.report?.class_distribution) return null;
    const dist = reportResult.report.class_distribution;
    return {
      labels: dist.map((d) => d.class_name),
      datasets: [
        {
          data: dist.map((d) => d.percentage),
          backgroundColor: ["#1b7a6b", "#8cb369", "#e9c46a", "#c97a2e", "#a63a2e"],
          borderWidth: 1,
        },
      ],
    };
  }, [reportResult]);

  const topDriversBarData = useMemo(() => {
    if (!reportResult?.report?.top_drivers) return null;
    const drivers = [...reportResult.report.top_drivers].reverse();
    return {
      labels: drivers.map((d) => d.feature),
      datasets: [
        {
          label: "Mean |SHAP| (Local Impact)",
          data: drivers.map((d) => d.mean_abs_shap),
          backgroundColor: "#2b9da0",
          borderRadius: 4,
        },
      ],
    };
  }, [reportResult]);

  const elevationHistData = useMemo(() => {
    if (!reportResult?.report?.elevation_histogram) return null;
    const hist = reportResult.report.elevation_histogram;
    return {
      labels: hist.map((h) => h.bin),
      datasets: [
        {
          label: "Pixel Count",
          data: hist.map((h) => h.count),
          backgroundColor: "#5593bf",
          borderRadius: 3,
        },
      ],
    };
  }, [reportResult]);

  return (
    <section className="screen report-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Zonal Statistics & Decision Support</p>
          <h1>Area Assessment Report</h1>
          <p>
            Draw a custom polygon or select an administrative district to extract zonal statistics,
            latitude-corrected area, local SHAP drivers, terrain histograms, and download a publication-grade PDF.
          </p>
        </div>
      </div>

      <div className="report-tools-bar">
        <button
          className={`tool-btn ${drawingMode ? "active" : ""}`}
          onClick={() => {
            setDrawingMode(!drawingMode);
            if (!drawingMode) setDrawnPoints([]);
          }}
        >
          {drawingMode ? "Drawing Active (Click Map)..." : "✎ Draw Custom Polygon"}
        </button>

        {drawingMode && (
          <button className="tool-btn" onClick={finishPolygon}>
            ✓ Finish Polygon ({drawnPoints.length} pts)
          </button>
        )}

        <button className="tool-btn" onClick={() => handleSelectDistrict("Lakhimpur")}>
          ⌖ Select All Lakhimpur
        </button>
        <button className="tool-btn" onClick={() => handleSelectDistrict("Dhemaji")}>
          ⌖ Select All Dhemaji
        </button>

        {(activeGeoJSON || drawnPoints.length > 0) && (
          <button className="tool-btn tool-btn-danger" onClick={resetSelection}>
            ✕ Clear Selection
          </button>
        )}
      </div>

      <div className="report-layout">
        <div className="map-frame report-map">
          <RasterMap
            activeLayer="rf_model"
            opacity={0.65}
            polygonGeoJSON={activeGeoJSON}
            onMapClick={drawingMode ? handleMapClick : null}
          />
          <div className="map-caption">
            {drawingMode
              ? `Click on the map to place vertices (${drawnPoints.length} points placed). When finished, click 'Finish Polygon'.`
              : "Active Susceptibility Map overlay. Click 'Draw Custom Polygon' or pick a district above to generate an analysis."}
          </div>
        </div>

        <aside className="report-card" style={{ overflowY: "auto", maxHeight: "680px" }}>
          {loading && (
            <div style={{ padding: "40px 10px", textAlign: "center" }}>
              <div className="splash-orbit" style={{ margin: "0 auto", position: "relative" }} />
              <p style={{ marginTop: "18px", fontWeight: "700" }}>Processing raster zonal statistics...</p>
              <small style={{ color: "#607c87" }}>
                Clipping 5,000x6,666 domain and computing local SHAP on sampled pixels.
              </small>
            </div>
          )}

          {errorMsg && (
            <div className="insights-callout" style={{ borderColor: "#c94a3d", background: "#fdf3f2" }}>
              <strong>Error Processing Area</strong>
              {errorMsg}
            </div>
          )}

          {!loading && !reportResult && !errorMsg && (
            <div style={{ textAlign: "center", padding: "40px 20px" }}>
              <span className="empty-icon">⌖</span>
              <h2>Select an Area</h2>
              <p>
                Click <b>Draw Custom Polygon</b> to click arbitrary boundaries on the map, or click{" "}
                <b>Select All Lakhimpur</b> or <b>Select All Dhemaji</b> to evaluate a full district.
              </p>
            </div>
          )}

          {!loading && reportResult?.report && (
            <div>
              <p className="eyebrow" style={{ margin: "0 0 10px" }}>Area Assessment</p>
              <h2>Zonal Summary</h2>

              <div className="area-kpis">
                <div className="kpi-card">
                  <span>Analyzed Area</span>
                  <strong>{reportResult.report.area_km2} km²</strong>
                </div>
                <div className="kpi-card">
                  <span>High / V.High %</span>
                  <strong>
                    {(
                      reportResult.report.class_distribution
                        .filter((c) => c.class_id >= 4)
                        .reduce((acc, c) => acc + c.percentage, 0)
                    ).toFixed(1)}
                    %
                  </strong>
                </div>
                <div className="kpi-card">
                  <span>Top Driver</span>
                  <strong style={{ fontSize: "14px" }}>
                    {reportResult.report.top_drivers?.[0]?.feature || "HAND"}
                  </strong>
                </div>
              </div>

              {/* Susceptibility Donut Chart */}
              <div style={{ marginTop: "18px" }}>
                <b style={{ fontSize: "13px", display: "block", marginBottom: "8px" }}>
                  Susceptibility Distribution
                </b>
                <div style={{ height: "200px", position: "relative" }}>
                  {classDonutData && (
                    <Doughnut
                      data={classDonutData}
                      options={{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: {
                          legend: { position: "right", labels: { boxWidth: 10, font: { size: 10 } } },
                        },
                      }}
                    />
                  )}
                </div>
              </div>

              {/* Top Local Drivers Bar Chart */}
              <div style={{ marginTop: "22px" }}>
                <b style={{ fontSize: "13px", display: "block", marginBottom: "8px" }}>
                  Top 5 Local Drivers (Local SHAP)
                </b>
                <div style={{ height: "180px", position: "relative" }}>
                  {topDriversBarData && (
                    <Bar
                      data={topDriversBarData}
                      options={{
                        indexAxis: "y",
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { display: false } },
                        scales: {
                          x: { grid: { display: false }, ticks: { font: { size: 9 } } },
                          y: { grid: { display: false }, ticks: { font: { size: 9 } } },
                        },
                      }}
                    />
                  )}
                </div>
              </div>

              {/* Factor comparison table */}
              <div style={{ marginTop: "22px" }}>
                <b style={{ fontSize: "13px", display: "block", marginBottom: "8px" }}>
                  Local Means vs District Baseline
                </b>
                <table className="data-table" style={{ fontSize: "11px" }}>
                  <thead>
                    <tr>
                      <th>Factor</th>
                      <th>Local</th>
                      <th>District</th>
                      <th>Diff</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(reportResult.report.factor_comparison || {}).map(([k, v]) => (
                      <tr key={k}>
                        <td style={{ textTransform: "capitalize" }}>{k.replace("_", " ")}</td>
                        <td>{v.local_mean}</td>
                        <td>{v.district_mean}</td>
                        <td className={v.diff_pct > 0 ? "factor-delta-pos" : "factor-delta-neg"}>
                          {v.diff_pct > 0 ? `+${v.diff_pct}%` : `${v.diff_pct}%`}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Elevation Histogram */}
              <div style={{ marginTop: "22px" }}>
                <b style={{ fontSize: "13px", display: "block", marginBottom: "8px" }}>
                  Elevation Distribution (Copernicus DEM)
                </b>
                <div style={{ height: "150px", position: "relative" }}>
                  {elevationHistData && (
                    <Bar
                      data={elevationHistData}
                      options={{
                        responsive: true,
                        maintainAspectRatio: false,
                        plugins: { legend: { display: false } },
                        scales: {
                          x: { ticks: { font: { size: 8 } } },
                          y: { ticks: { font: { size: 8 } } },
                        },
                      }}
                    />
                  )}
                </div>
              </div>

              {/* Download PDF button */}
              <div className="download-banner">
                <div>
                  <p><b>Download Formal Assessment PDF</b></p>
                  <small style={{ color: "#a5d8d3" }}>Contains maps, donut charts & driver ranking.</small>
                </div>
                <a
                  href={apiUrl(reportResult.pdf_download_url)}
                  target="_blank"
                  rel="noreferrer"
                  download
                >
                  Download PDF ↓
                </a>
              </div>

              <p className="report-disclaimer" style={{ marginTop: "14px" }}>
                <b>Notice:</b> {reportResult.report.disclaimer}
              </p>
            </div>
          )}
        </aside>
      </div>
    </section>
  );
}

// ==========================================
// SCREEN 4: MODEL INSIGHTS (EVALUATION & BENCHMARKS)
// ==========================================
function InsightsScreen({ metrics }) {
  const [activeShapModel, setActiveShapModel] = useState("rf");

  // Format ROC Curves for Chart.js
  const rocChartData = useMemo(() => {
    if (!metrics?.comparison_table?.spatial_test) return null;
    const rfCurve = metrics.comparison_table.spatial_test["Random Forest"]?.roc_curve || [];
    const xgbCurve = metrics.comparison_table.spatial_test["XGBoost"]?.roc_curve || [];
    const mcdaCurve = metrics.comparison_table.spatial_test["MCDA"]?.roc_curve || [];

    return {
      datasets: [
        {
          label: `Random Forest (AUC = ${metrics.comparison_table.spatial_test["Random Forest"]?.auc})`,
          data: rfCurve,
          borderColor: "#1b7a6b",
          backgroundColor: "#1b7a6b",
          borderWidth: 2.2,
          pointRadius: 0,
          tension: 0.1,
        },
        {
          label: `XGBoost (AUC = ${metrics.comparison_table.spatial_test["XGBoost"]?.auc})`,
          data: xgbCurve,
          borderColor: "#e76f51",
          backgroundColor: "#e76f51",
          borderWidth: 2.2,
          pointRadius: 0,
          tension: 0.1,
        },
        {
          label: `AHP MCDA Baseline (AUC = ${metrics.comparison_table.spatial_test["MCDA"]?.auc})`,
          data: mcdaCurve,
          borderColor: "#4a6b82",
          backgroundColor: "#4a6b82",
          borderDash: [5, 5],
          borderWidth: 1.8,
          pointRadius: 0,
        },
        {
          label: "Random Chance (AUC = 0.50)",
          data: [
            { x: 0, y: 0 },
            { x: 1, y: 1 },
          ],
          borderColor: "#cbd5e0",
          borderDash: [3, 3],
          borderWidth: 1.5,
          pointRadius: 0,
        },
      ],
    };
  }, [metrics]);

  // Format Feature Importance Bar Chart
  const featImportanceData = useMemo(() => {
    if (!metrics?.feature_importance?.random_forest) return null;
    const rfImp = metrics.feature_importance.random_forest.impurity;
    const rfPerm = metrics.feature_importance.random_forest.permutation;
    const labels = Object.keys(rfImp);

    return {
      labels: labels.map((l) => l.replace("lulc_", "LULC ").replace("_", " ")),
      datasets: [
        {
          label: "RF Impurity Importance (MDI)",
          data: labels.map((l) => rfImp[l]),
          backgroundColor: "#2b9da0",
          borderRadius: 3,
        },
        {
          label: "RF Permutation Importance (Test)",
          data: labels.map((l) => rfPerm[l]),
          backgroundColor: "#f4a261",
          borderRadius: 3,
        },
      ],
    };
  }, [metrics]);

  const compTable = metrics?.comparison_table;
  const ablation = metrics?.ablation_study;
  const ahp = metrics?.ahp_mcda;

  return (
    <section className="screen insights-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Academic Rigour & Validation</p>
          <h1>Model Insights & Benchmarking</h1>
          <p>
            Side-by-side performance comparison across Spatial CV (GroupKFold), 20% Held-out Spatial Blocks,
            and Temporal Validation (2014–2022 train $\rightarrow$ 2023–2026 test).
          </p>
        </div>
      </div>

      <div className="insights-full-layout">
        {/* 1. MODEL COMPARISON TABLE */}
        <article className="insight-section">
          <div className="insight-section-header">
            <h2>Model Performance Comparison (All Three Validations)</h2>
            <span className="badge badge-success">GroupKFold Block Split (Seed 42)</span>
          </div>

          <p style={{ fontSize: "13px", color: "#4f6b76", marginBottom: "14px" }}>
            Validation is reported side-by-side across: (a) 5-fold Spatial CV on <code>block</code>,
            (b) 20% Held-out spatial test blocks never seen in tuning, and (c) Temporal generalization.
          </p>

          <div className="data-table-container">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Validation Scheme</th>
                  <th>Model</th>
                  <th>AUC-ROC</th>
                  <th>F1 Score</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>Cohen's Kappa</th>
                  <th>Accuracy</th>
                </tr>
              </thead>
              <tbody>
                {/* Spatial CV */}
                <tr>
                  <td rowSpan="3" style={{ fontWeight: "700", background: "#f8fbfa" }}>
                    Spatial CV (5-Fold Block)
                  </td>
                  <td>Random Forest</td>
                  <td className="highlight-col">{compTable?.spatial_cv?.["Random Forest"]?.auc}</td>
                  <td>{compTable?.spatial_cv?.["Random Forest"]?.f1}</td>
                  <td>{compTable?.spatial_cv?.["Random Forest"]?.precision}</td>
                  <td>{compTable?.spatial_cv?.["Random Forest"]?.recall}</td>
                  <td>{compTable?.spatial_cv?.["Random Forest"]?.cohen_kappa}</td>
                  <td>{compTable?.spatial_cv?.["Random Forest"]?.accuracy}</td>
                </tr>
                <tr>
                  <td>XGBoost</td>
                  <td className="highlight-col">{compTable?.spatial_cv?.["XGBoost"]?.auc}</td>
                  <td>{compTable?.spatial_cv?.["XGBoost"]?.f1}</td>
                  <td>{compTable?.spatial_cv?.["XGBoost"]?.precision}</td>
                  <td>{compTable?.spatial_cv?.["XGBoost"]?.recall}</td>
                  <td>{compTable?.spatial_cv?.["XGBoost"]?.cohen_kappa}</td>
                  <td>{compTable?.spatial_cv?.["XGBoost"]?.accuracy}</td>
                </tr>
                <tr>
                  <td>AHP MCDA Baseline</td>
                  <td className="highlight-col">{compTable?.spatial_cv?.MCDA?.auc}</td>
                  <td colSpan="5" style={{ color: "#7a949f", fontStyle: "italic" }}>
                    Evaluated on spatial test set
                  </td>
                </tr>

                {/* Held-Out Spatial Test */}
                <tr>
                  <td rowSpan="3" style={{ fontWeight: "700", background: "#f8fbfa" }}>
                    Held-out Spatial Test (20%)
                  </td>
                  <td>Random Forest</td>
                  <td className="highlight-col">{compTable?.spatial_test?.["Random Forest"]?.auc}</td>
                  <td>{compTable?.spatial_test?.["Random Forest"]?.f1}</td>
                  <td>{compTable?.spatial_test?.["Random Forest"]?.precision}</td>
                  <td>{compTable?.spatial_test?.["Random Forest"]?.recall}</td>
                  <td>{compTable?.spatial_test?.["Random Forest"]?.cohen_kappa}</td>
                  <td>{compTable?.spatial_test?.["Random Forest"]?.accuracy}</td>
                </tr>
                <tr>
                  <td>XGBoost</td>
                  <td className="highlight-col">{compTable?.spatial_test?.["XGBoost"]?.auc}</td>
                  <td>{compTable?.spatial_test?.["XGBoost"]?.f1}</td>
                  <td>{compTable?.spatial_test?.["XGBoost"]?.precision}</td>
                  <td>{compTable?.spatial_test?.["XGBoost"]?.recall}</td>
                  <td>{compTable?.spatial_test?.["XGBoost"]?.cohen_kappa}</td>
                  <td>{compTable?.spatial_test?.["XGBoost"]?.accuracy}</td>
                </tr>
                <tr>
                  <td>AHP MCDA Baseline</td>
                  <td className="highlight-col">{compTable?.spatial_test?.MCDA?.auc}</td>
                  <td>{compTable?.spatial_test?.MCDA?.f1}</td>
                  <td>{compTable?.spatial_test?.MCDA?.precision}</td>
                  <td>{compTable?.spatial_test?.MCDA?.recall}</td>
                  <td>{compTable?.spatial_test?.MCDA?.cohen_kappa}</td>
                  <td>{compTable?.spatial_test?.MCDA?.accuracy}</td>
                </tr>

                {/* Temporal Test */}
                <tr>
                  <td rowSpan="2" style={{ fontWeight: "700", background: "#f8fbfa" }}>
                    Temporal Test (2014-22 → 2023-26)
                  </td>
                  <td>Random Forest</td>
                  <td className="highlight-col">{compTable?.temporal_test?.["Random Forest"]?.auc}</td>
                  <td>{compTable?.temporal_test?.["Random Forest"]?.f1}</td>
                  <td>{compTable?.temporal_test?.["Random Forest"]?.precision}</td>
                  <td>{compTable?.temporal_test?.["Random Forest"]?.recall}</td>
                  <td>{compTable?.temporal_test?.["Random Forest"]?.cohen_kappa}</td>
                  <td>{compTable?.temporal_test?.["Random Forest"]?.accuracy}</td>
                </tr>
                <tr>
                  <td>XGBoost</td>
                  <td className="highlight-col">{compTable?.temporal_test?.["XGBoost"]?.auc}</td>
                  <td>{compTable?.temporal_test?.["XGBoost"]?.f1}</td>
                  <td>{compTable?.temporal_test?.["XGBoost"]?.precision}</td>
                  <td>{compTable?.temporal_test?.["XGBoost"]?.recall}</td>
                  <td>{compTable?.temporal_test?.["XGBoost"]?.cohen_kappa}</td>
                  <td>{compTable?.temporal_test?.["XGBoost"]?.accuracy}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="insights-callout">
            <strong>Temporal Test Methodology & Satellite Coverage:</strong>
            {metrics?.insights_notes?.temporal_test_explanation ||
              "Trained on 2014-2022 observations and evaluated on 2023-2026. 2023-2026 flood maps had lower satellite observation coverage, causing lower recall without artificial threshold tuning."}
          </div>
        </article>

        {/* 2. ROC CURVES & CONFUSION MATRIX */}
        <article className="insight-section">
          <div className="insight-section-header">
            <h2>ROC Curves & Confusion Matrices (Held-out Spatial Test)</h2>
            <span className="badge badge-info">Chart.js Visualizer</span>
          </div>

          <div className="charts-row">
            <div className="chart-box">
              <h3>ROC Curves Comparison</h3>
              <div className="chart-canvas-wrap">
                {rocChartData && (
                  <Line
                    data={rocChartData}
                    options={{
                      responsive: true,
                      maintainAspectRatio: false,
                      scales: {
                        x: { type: "linear", min: 0, max: 1, title: { display: true, text: "False Positive Rate (1 - Specificity)" } },
                        y: { type: "linear", min: 0, max: 1, title: { display: true, text: "True Positive Rate (Sensitivity)" } },
                      },
                      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 10 } } } },
                    }}
                  />
                )}
              </div>
            </div>

            <div className="chart-box">
              <h3>Confusion Matrices (Threshold = 0.50)</h3>
              <div className="cm-container">
                {/* RF CM */}
                <div className="cm-card">
                  <h4>Random Forest (Best)</h4>
                  <table className="cm-table">
                    <thead>
                      <tr>
                        <th>Actual \ Pred</th>
                        <th>Non-Flood (0)</th>
                        <th>Flood (1)</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <th>Non-Flood</th>
                        <td className="cm-cell-hit">{compTable?.spatial_test?.["Random Forest"]?.confusion_matrix?.[0]?.[0]}</td>
                        <td className="cm-cell-miss">{compTable?.spatial_test?.["Random Forest"]?.confusion_matrix?.[0]?.[1]}</td>
                      </tr>
                      <tr>
                        <th>Flood</th>
                        <td className="cm-cell-miss">{compTable?.spatial_test?.["Random Forest"]?.confusion_matrix?.[1]?.[0]}</td>
                        <td className="cm-cell-hit">{compTable?.spatial_test?.["Random Forest"]?.confusion_matrix?.[1]?.[1]}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                {/* XGB CM */}
                <div className="cm-card">
                  <h4>XGBoost</h4>
                  <table className="cm-table">
                    <thead>
                      <tr>
                        <th>Actual \ Pred</th>
                        <th>Non-Flood (0)</th>
                        <th>Flood (1)</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <th>Non-Flood</th>
                        <td className="cm-cell-hit">{compTable?.spatial_test?.["XGBoost"]?.confusion_matrix?.[0]?.[0]}</td>
                        <td className="cm-cell-miss">{compTable?.spatial_test?.["XGBoost"]?.confusion_matrix?.[0]?.[1]}</td>
                      </tr>
                      <tr>
                        <th>Flood</th>
                        <td className="cm-cell-miss">{compTable?.spatial_test?.["XGBoost"]?.confusion_matrix?.[1]?.[0]}</td>
                        <td className="cm-cell-hit">{compTable?.spatial_test?.["XGBoost"]?.confusion_matrix?.[1]?.[1]}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                {/* MCDA CM */}
                <div className="cm-card">
                  <h4>AHP MCDA Baseline</h4>
                  <table className="cm-table">
                    <thead>
                      <tr>
                        <th>Actual \ Pred</th>
                        <th>Non-Flood (0)</th>
                        <th>Flood (1)</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <th>Non-Flood</th>
                        <td className="cm-cell-hit">{compTable?.spatial_test?.MCDA?.confusion_matrix?.[0]?.[0]}</td>
                        <td className="cm-cell-miss">{compTable?.spatial_test?.MCDA?.confusion_matrix?.[0]?.[1]}</td>
                      </tr>
                      <tr>
                        <th>Flood</th>
                        <td className="cm-cell-miss">{compTable?.spatial_test?.MCDA?.confusion_matrix?.[1]?.[0]}</td>
                        <td className="cm-cell-hit">{compTable?.spatial_test?.MCDA?.confusion_matrix?.[1]?.[1]}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </article>

        {/* 3. ABLATION STUDY TABLE */}
        <article className="insight-section">
          <div className="insight-section-header">
            <h2>Feature Ablation Study (Factor Contribution)</h2>
            <span className="badge badge-warning">Ablation Experiments</span>
          </div>

          <div className="data-table-container">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Ablation Setup</th>
                  <th>Included Factors</th>
                  <th>RF AUC</th>
                  <th>RF ΔAUC</th>
                  <th>XGB AUC</th>
                  <th>XGB ΔAUC</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><b>(i) Baseline 4 Factors</b></td>
                  <td>Elevation, Slope, Rainfall (JJAS), Distance to River</td>
                  <td>{ablation?.baseline_4?.rf_auc}</td>
                  <td>0.000</td>
                  <td>{ablation?.baseline_4?.xgb_auc}</td>
                  <td>0.000</td>
                </tr>
                <tr>
                  <td><b>(ii) Without HAND</b></td>
                  <td>Elevation, Slope, Dist River, Rainfall JJAS, Max 1D, NDVI, LULC</td>
                  <td>{ablation?.no_hand?.rf_auc}</td>
                  <td style={{ color: "#1b7a6b", fontWeight: "700" }}>+{ablation?.no_hand?.rf_auc_delta}</td>
                  <td>{ablation?.no_hand?.xgb_auc}</td>
                  <td style={{ color: "#1b7a6b", fontWeight: "700" }}>+{ablation?.no_hand?.xgb_auc_delta}</td>
                </tr>
                <tr style={{ background: "#eef6f4" }}>
                  <td><b>(iii) All Features (Full Model)</b></td>
                  <td>All factors + HAND (Drainage Height) + LULC One-Hot</td>
                  <td className="highlight-col">{ablation?.all_features?.rf_auc}</td>
                  <td style={{ color: "#1b7a6b", fontWeight: "700" }}>+{ablation?.all_features?.rf_auc_delta}</td>
                  <td className="highlight-col">{ablation?.all_features?.xgb_auc}</td>
                  <td style={{ color: "#1b7a6b", fontWeight: "700" }}>+{ablation?.all_features?.xgb_auc_delta}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="insights-callout">
            <strong>Ablation Interpretation:</strong>
            {metrics?.insights_notes?.terrain_importance ||
              "Adding HAND produces a noticeable boost in discrimination, confirming that localized relative drainage height is more predictive of prolonged water stagnation than raw elevation alone."}
          </div>
        </article>

        {/* 4. FEATURE IMPORTANCE & SHAP VIEWER */}
        <article className="insight-section">
          <div className="insight-section-header">
            <h2>Feature Importance & SHAP Interpretability</h2>
            <span className="badge badge-info">Explainable AI</span>
          </div>

          <div className="charts-row">
            <div className="chart-box">
              <h3>Impurity vs Permutation Importance</h3>
              <div className="chart-canvas-wrap">
                {featImportanceData && (
                  <Bar
                    data={featImportanceData}
                    options={{
                      responsive: true,
                      maintainAspectRatio: false,
                      scales: {
                        x: { ticks: { font: { size: 9 }, maxRotation: 45 } },
                        y: { title: { display: true, text: "Relative Importance" } },
                      },
                      plugins: { legend: { position: "bottom", labels: { boxWidth: 12, font: { size: 10 } } } },
                    }}
                  />
                )}
              </div>
            </div>

            <div className="chart-box">
              <h3>SHAP TreeExplainer Summary Plot</h3>
              <div className="shap-viewer">
                <div className="shap-nav">
                  <button
                    className={activeShapModel === "rf" ? "active" : ""}
                    onClick={() => setActiveShapModel("rf")}
                  >
                    Random Forest SHAP
                  </button>
                  <button
                    className={activeShapModel === "xgb" ? "active" : ""}
                    onClick={() => setActiveShapModel("xgb")}
                  >
                    XGBoost SHAP
                  </button>
                </div>
                <div className="shap-img-box">
                  <img
                    src={apiUrl(`/api/plots/shap_summary_${activeShapModel}.png`)}
                    alt={`${activeShapModel.toUpperCase()} SHAP Summary`}
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="insights-callout">
            <strong>Rainfall & NDVI Sensitivity Note:</strong>
            {metrics?.insights_notes?.climate_ndvi_note ||
              "Seasonal rainfall and NDVI exhibit minimal spatial variance across the adjoining valley districts of Lakhimpur and Dhemaji, resulting in lower relative importance compared to high-resolution topography."}
          </div>
        </article>

        {/* 5. AHP MCDA PAIRWISE WEIGHTS */}
        <article className="insight-section">
          <div className="insight-section-header">
            <h2>AHP MCDA Analytical Hierarchy Process Benchmark</h2>
            <span className={`badge ${ahp?.consistent ? "badge-success" : "badge-warning"}`}>
              Consistency Ratio CR = {ahp?.consistency_ratio} ({ahp?.consistent ? "CR < 0.1 Consistent" : "Inconsistent"})
            </span>
          </div>

          <p style={{ fontSize: "13px", color: "#4f6b76" }}>
            The AHP baseline uses Saaty's pairwise comparison matrix evaluated with principal eigenvector weighting
            across the 7 standard literature criteria:
          </p>

          <div className="weight-list">
            {Object.entries(ahp?.weights || {}).map(([f, w]) => (
              <div key={f}>
                <span style={{ textTransform: "capitalize" }}>{f.replace("_", " ")}</span>
                <div>
                  <i style={{ width: `${w * 100}%`, background: "#2b9da0" }} />
                </div>
                <b>{(w * 100).toFixed(1)}%</b>
              </div>
            ))}
          </div>
        </article>
      </div>
    </section>
  );
}

// ==========================================
// SCREEN 5: ABOUT & SOURCES
// ==========================================
function AboutScreen() {
  return (
    <section className="screen about-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Project Documentation</p>
          <h1>About & Data Sources</h1>
          <p>
            An academic Web-GIS decision-support system evaluating flood susceptibility across Lakhimpur
            and Dhemaji districts in Assam, India.
          </p>
        </div>
      </div>

      <div className="about-grid">
        <article>
          <h2>Data Sources</h2>
          <p>
            <b>Copernicus DEM (30m):</b> Global elevation & slope.<br />
            <b>MERIT Hydro:</b> Height Above Nearest Drainage (HAND).<br />
            <b>HydroRIVERS (v1.0):</b> Brahmaputra basin river network.<br />
            <b>CHIRPS Monsoon Precipitation:</b> 0.05° rainfall.<br />
            <b>Sentinel-2:</b> Cloud-masked seasonal NDVI composite.<br />
            <b>ESA WorldCover:</b> 10m Land Use / Land Cover.<br />
            <b>JRC Global Surface Water:</b> 1984–2021 water occurrence.
          </p>
        </article>
        <article>
          <h2>Methodology</h2>
          <p>
            The project pairs machine learning (Random Forest, XGBoost) with multi-criteria decision analysis (AHP MCDA).
            Models are validated via Spatial CV, 20% held-out spatial block generalization, and temporal forecasting
            from 2014–2022 to 2023–2026.
          </p>
        </article>
        <article>
          <h2>Responsible Use & Disclaimer</h2>
          <p>
            Susceptibility assessment for planning support only. Not a flood forecast and not a prediction
            of flood depth or timing. Built for regional planners and civil protection decision support.
          </p>
        </article>
      </div>
    </section>
  );
}

// ==========================================
// MAIN APP COMPONENT
// ==========================================
export default function App() {
  const [active, setActive] = useState("home");
  const [splash, setSplash] = useState(true);
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    const timer = setTimeout(() => setSplash(false), 1200);
    return () => clearTimeout(timer);
  }, []);

  useEffect(() => {
    fetchMetrics()
      .then(setMetrics)
      .catch((err) => console.warn("Could not load metrics:", err));
  }, []);

  const navigate = (screen) => {
    setActive(screen);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const screens = {
    home: <HomeScreen metrics={metrics} onNavigate={navigate} />,
    explorer: <ExplorerScreen metrics={metrics} />,
    report: <AreaReportScreen />,
    insights: <InsightsScreen metrics={metrics} />,
    about: <AboutScreen />,
  };

  return (
    <>
      <div className="app-shell">
        <Header active={active} onNavigate={navigate} />
        <main>{screens[active]}</main>
        <Footer onNavigate={navigate} />
      </div>
      {splash && <SplashScreen onFinish={() => setSplash(false)} />}
    </>
  );
}
