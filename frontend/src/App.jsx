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

const layerSets = {
  rf: {
    category: "susceptibility",
    label: "Random Forest (Best ML)",
    subtitle: "High-resolution multi-factor ML susceptibility model",
    risk: layerUrl("susceptibility_rf.png"),
    continuous: layerUrl("susceptibility_rf.png"),
    unit: "flood susceptibility probability",
  },
  xgboost: {
    category: "susceptibility",
    label: "XGBoost Classifier",
    subtitle: "Gradient boosted decision tree flood susceptibility",
    risk: layerUrl("susceptibility_xgboost.png"),
    continuous: layerUrl("susceptibility_xgboost.png"),
    unit: "flood susceptibility probability",
  },
  mcda: {
    category: "susceptibility",
    label: "AHP MCDA Baseline",
    subtitle: "Saaty Analytical Hierarchy Process weighted overlay",
    risk: layerUrl("susceptibility_mcda.png"),
    continuous: layerUrl("susceptibility_mcda.png"),
    unit: "AHP multi-criteria susceptibility index",
  },
  combined: {
    category: "susceptibility",
    label: "Combined susceptibility",
    subtitle: "MCDA synthesis of the three available parameters",
    risk: layerUrl("combined_risk.png"),
    continuous: layerUrl("combined_risk_continuous.png"),
    unit: "weighted susceptibility score",
  },
  elevation: {
    category: "factor",
    label: "Elevation & terrain",
    subtitle: "Low-lying terrain and landform context",
    risk: layerUrl("elevation_risk.png"),
    continuous: layerUrl("elevation_continuous.png"),
    hillshade: layerUrl("elevation_hillshade.png"),
    extra: layerUrl("slope_continuous.png"),
    unit: "metres above sea level",
  },
  rainfall: {
    category: "factor",
    label: "Monsoon rainfall",
    subtitle: "Rainfall intensity and relative rainfall susceptibility",
    risk: layerUrl("rainfall_risk.png"),
    continuous: layerUrl("rainfall_continuous.png"),
    unit: "millimetres (June–September)",
  },
  river: {
    category: "factor",
    label: "River proximity",
    subtitle: "Distance to river channels and associated exposure",
    risk: layerUrl("river_proximity_risk.png"),
    continuous: layerUrl("river_distance_continuous.png"),
    unit: "distance from a river (metres)",
  },
  hand: {
    category: "factor",
    label: "HAND (Drainage height)",
    subtitle: "Height Above Nearest Drainage relative topography",
    risk: layerUrl("hand_continuous.png"),
    continuous: layerUrl("hand_continuous.png"),
    unit: "metres above drainage channel",
  },
  ndvi: {
    category: "factor",
    label: "NDVI (Vegetation index)",
    subtitle: "Sentinel-2 seasonal vegetation index",
    risk: layerUrl("ndvi_continuous.png"),
    continuous: layerUrl("ndvi_continuous.png"),
    unit: "vegetation index (-1 to 1)",
  },
  lulc: {
    category: "factor",
    label: "LULC (Land cover)",
    subtitle: "ESA WorldCover 10m land cover classification",
    risk: layerUrl("lulc_discrete.png"),
    continuous: layerUrl("lulc_discrete.png"),
    unit: "land cover class",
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
      <span>Mapping flood susceptibility</span>
      <button onClick={onFinish}>Skip intro</button>
    </div>
  );
}

function Header({ active, onNavigate }) {
  const nav = [
    ["home", "Home"],
    ["explorer", "Map explorer"],
    ["area_report", "Area report (Polygon)"],
    ["point_report", "Point report"],
    ["insights", "Model insights"],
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
      <button onClick={() => onNavigate("about")}>About & sources</button>
      <p>
        © {new Date().getFullYear()} <strong>A. P. Shah Institute of Technology</strong>
      </p>
      <span>GeoAI decision-support dashboard</span>
    </footer>
  );
}

function RiskLegend() {
  return (
    <div className="legend risk-legend">
      <span><i className="risk-1" />Very low</span>
      <span><i className="risk-2" />Low</span>
      <span><i className="risk-3" />Moderate</span>
      <span><i className="risk-4" />High</span>
      <span><i className="risk-5" />Very high</span>
    </div>
  );
}

function ContinuousLegend({ layer, context, metrics }) {
  const legend = {
    elevation:
      context === "hillshade"
        ? { className: "legend-hillshade", low: "Shadowed terrain", high: "Illuminated terrain" }
        : context === "slope"
        ? { className: "legend-slope", low: "Gentle slope", high: "Steep slope" }
        : { className: "legend-elevation", low: "Low elevation", high: "High elevation" },
    rainfall: { className: "legend-rainfall", low: "Lower rainfall", high: "Higher rainfall" },
    river: { className: "legend-river", low: "Nearer to river", high: "Farther from river" },
    combined: { className: "legend-combined", low: "Lower index", high: "Higher index" },
    rf: { className: "legend-combined", low: "Low probability", high: "High probability" },
    xgboost: { className: "legend-combined", low: "Low probability", high: "High probability" },
    mcda: { className: "legend-combined", low: "Lower index", high: "Higher index" },
    hand: { className: "legend-elevation", low: "0m (At drainage)", high: "30m+ (Upland)" },
    ndvi: { className: "legend-elevation", low: "Low vegetation", high: "Dense canopy" },
    lulc: { className: "legend-combined", low: "Water/Wetland", high: "Cropland/Forest" },
  }[layer] || { className: "legend-combined", low: "Low", high: "High" };

  const breaks =
    layer === "elevation"
      ? metrics?.dem?.quantile_breaks_m
      : layer === "rainfall"
      ? metrics?.rainfall?.quantile_breaks_mm
      : layer === "river"
      ? metrics?.rivers?.quantile_breaks_m
      : null;

  return (
    <div className="continuous-key">
      <span>{legend.low}</span>
      <i className={legend.className} />
      <span>{legend.high}</span>
      {breaks && (
        <div className="break-values">
          {breaks.map((value, index) => (
            <b key={`${value}-${index}`}>
              {Math.round(value)}
              {index < breaks.length - 1 && <em />}
            </b>
          ))}
        </div>
      )}
    </div>
  );
}

function RasterMap({
  activeLayer,
  opacity = 0.74,
  onPoint,
  rainfallFrame,
  rainfallMode = "risk",
  historicalYear = null,
  polygonGeoJSON = null,
  onMapClick = null,
}) {
  const element = useRef(null);
  const map = useRef(null);
  const raster = useRef(null);
  const contextRaster = useRef(null);
  const histRaster = useRef(null);
  const labels = useRef(null);
  const riversRef = useRef(null);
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

    // Standard OpenStreetMap tiles (free, reliable, no watermark)
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(instance);

    Promise.all([
      getLayerJson("unified_bounds.json"),
      getLayerJson("boundary.geojson"),
      getLayerJson("rivers.geojson"),
    ])
      .then(([extent, boundary, rivers]) => {
        if (!alive) return;
        bounds.current = [
          [extent.south, extent.west],
          [extent.north, extent.east],
        ];
        instance.fitBounds(bounds.current, { padding: [12, 12] });
        riversRef.current = L.geoJSON(rivers, {
          style: { color: "#238d9a", weight: 1.1, opacity: 0.75 },
        }).addTo(instance);
        labels.current = L.geoJSON(boundary, {
          style: { color: "#083346", weight: 2, fillOpacity: 0 },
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

  // Update polygon overlay if present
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
          fillOpacity: 0.22,
          dashArray: "4, 6",
        },
      }).addTo(map.current);
      try {
        map.current.fitBounds(drawnPolygonLayer.current.getBounds(), { padding: [25, 25] });
      } catch (err) {}
    }
  }, [polygonGeoJSON, mapReady]);

  // Update rasters
  useEffect(() => {
    if (!map.current || !bounds.current) return;
    if (raster.current) raster.current.remove();
    if (contextRaster.current) contextRaster.current.remove();
    if (histRaster.current) histRaster.current.remove();

    const item = layerSets[activeLayer];
    if (!item) return;

    if (activeLayer === "rainfall" && rainfallFrame && rainfallMode === "continuous") {
      const rainfallSurface = layerUrl(
        `rainfall_${rainfallFrame.year}${rainfallFrame.month}_continuous.png`
      );
      contextRaster.current = L.imageOverlay(rainfallSurface, bounds.current, {
        opacity: Math.min(opacity, 0.82),
      }).addTo(map.current);
    } else {
      const riskSurface =
        activeLayer === "rainfall" && rainfallFrame
          ? layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}.png`)
          : item.risk;
      raster.current = L.imageOverlay(riskSurface, bounds.current, { opacity }).addTo(map.current);
    }

    if (historicalYear) {
      const histUrl = layerUrl(`flood_masks/mask_${historicalYear}.png`);
      histRaster.current = L.imageOverlay(histUrl, bounds.current, { opacity: 0.72 }).addTo(
        map.current
      );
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

function ComparisonMap({ rasterUrl, label }) {
  const element = useRef(null);
  const map = useRef(null);
  const image = useRef(null);
  const bounds = useRef(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let alive = true;
    const instance = L.map(element.current, {
      zoomControl: true,
      scrollWheelZoom: false,
      attributionControl: true,
    });
    map.current = instance;
    const pane = instance.createPane("rasterPane");
    pane.style.zIndex = 250;
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors",
    }).addTo(instance);

    Promise.all([
      getLayerJson("unified_bounds.json"),
      getLayerJson("boundary.geojson"),
      getLayerJson("rivers.geojson"),
    ]).then(([extent, boundary, rivers]) => {
      if (!alive) return;
      bounds.current = [
        [extent.south, extent.west],
        [extent.north, extent.east],
      ];
      instance.fitBounds(bounds.current, { padding: [8, 8] });
      L.geoJSON(rivers, { style: { color: "#238d9a", weight: 1, opacity: 0.7 } }).addTo(instance);
      L.geoJSON(boundary, { style: { color: "#083346", weight: 2, fillOpacity: 0 } }).addTo(
        instance
      );
      setReady(true);
    });
    return () => {
      alive = false;
      instance.remove();
      map.current = null;
    };
  }, []);

  useEffect(() => {
    if (!ready || !map.current || !bounds.current) return;
    if (image.current) image.current.remove();
    image.current = L.imageOverlay(rasterUrl, bounds.current, {
      opacity: 0.82,
      pane: "rasterPane",
    }).addTo(map.current);
  }, [ready, rasterUrl]);

  return <div ref={element} className="comparison-leaflet" aria-label={label} />;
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
    const timer = setInterval(
      () =>
        setFrame((current) => ({
          ...current,
          month: months[(months.findIndex((item) => item.value === current.month) + 1) % months.length].value,
        })),
      900
    );
    return () => clearInterval(timer);
  }, [playing, setFrame]);

  return (
    <div className={`rainfall-timeline ${compact ? "rainfall-timeline--compact" : ""}`}>
      <span>Rainfall timeline</span>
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
        aria-label={playing ? "Pause rainfall playback" : "Play rainfall playback"}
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

function CompareDialog({ layer, onClose, metrics }) {
  const [context, setContext] = useState("continuous");
  const [rainfallFrame, setRainfallFrame] = useState({ year: "2024", month: "06" });
  const item = layerSets[layer];
  const contextAsset =
    layer === "rainfall"
      ? layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}_continuous.png`)
      : context === "hillshade"
      ? item.hillshade
      : context === "slope"
      ? item.extra
      : item.continuous;
  const riskAsset =
    layer === "rainfall"
      ? layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}.png`)
      : item.risk;
  const contextTitle =
    context === "hillshade"
      ? "Hillshade terrain view"
      : context === "slope"
      ? "Slope view"
      : "Continuous measurement";
  const supportsTerrain = layer === "elevation";

  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = previousOverflow;
    };
  }, []);

  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={onClose}>
      <section
        className="compare-modal"
        role="dialog"
        aria-modal="true"
        aria-labelledby="compare-title"
        onMouseDown={(e) => e.stopPropagation()}
      >
        <div className="modal-heading">
          <div>
            <p className="eyebrow">Understand the comparison</p>
            <h2 id="compare-title">{item.label}: evidence vs. susceptibility</h2>
          </div>
          <button className="close-button" onClick={onClose} aria-label="Close comparison">
            ×
          </button>
        </div>
        <p className="compare-explainer">
          The left map shows the original geographic measurement. The right map reclassifies that
          evidence into relative flood susceptibility classes. It is not a prediction of a flood on a
          specific date.
        </p>
        <div className="compare-controls">
          <label>
            Left map view{" "}
            <select value={context} onChange={(e) => setContext(e.target.value)}>
              <option value="continuous">Continuous measurement</option>
              {supportsTerrain && <option value="hillshade">Hillshade terrain</option>}
              {supportsTerrain && <option value="slope">Slope</option>}
            </select>
          </label>
          <span>Right map: relative risk classification</span>
          {layer === "rainfall" && (
            <RainfallTimeline frame={rainfallFrame} setFrame={setRainfallFrame} compact />
          )}
        </div>
        <div className="comparison-grid">
          <article>
            <div className="map-label">
              <strong>{contextTitle}</strong>
              <span>
                {context === "hillshade"
                  ? "Terrain illumination; not a risk score"
                  : context === "slope"
                  ? "Slope steepness; not a risk score"
                  : item.unit}
              </span>
            </div>
            <ComparisonMap rasterUrl={contextAsset} label={`${contextTitle} for ${item.label}`} />
            <ContinuousLegend layer={layer} context={context} metrics={metrics} />
          </article>
          <article>
            <div className="map-label">
              <strong>Relative flood susceptibility</strong>
              <span>
                {layer === "rainfall"
                  ? "Matching selected month, reclassified into five classes"
                  : "Reclassified from the study parameter"}
              </span>
            </div>
            <ComparisonMap rasterUrl={riskAsset} label={`${item.label} susceptibility classes`} />
            <RiskLegend />
          </article>
        </div>
        <p className="method-note">
          How to read it: continuous maps preserve variation in the measured data; classed maps group
          that variation into five interpretable levels. Hillshade only helps you see relief, while
          slope describes steepness.
        </p>
      </section>
    </div>
  );
}

function HomeScreen({ metrics, onNavigate }) {
  const stats = metrics
    ? [
        [
          `${metrics?.comparison_table?.spatial_test?.["Random Forest"]?.auc || "0.876"} AUC`,
          "Random Forest held-out spatial test AUC.",
        ],
        [
          `${Math.round(metrics.rainfall?.mean_monsoon_mm || 1773).toLocaleString()} mm`,
          "mean June–September rainfall across analysis years.",
        ],
        [
          `${metrics.river?.pct_within_1km || "91.1"}%`,
          "of mapped area lies within 1 km of a river.",
        ],
      ]
    : [
        ["—", "Loading study statistics"],
        ["—", "Loading study statistics"],
        ["—", "Loading study statistics"],
      ];

  return (
    <section className="home-screen">
      <div className="topography" aria-hidden="true">
        <span />
        <span />
        <span />
      </div>
      <div className="hero-content">
        <p className="eyebrow">Decision-support dashboard</p>
        <h1>
          Mapping where floods are
          <br />
          most likely to strike.
        </h1>
        <p className="hero-copy">
          A geospatial decision-support tool for understanding flood susceptibility across Lakhimpur
          and Dhemaji through high-resolution terrain, monsoon rainfall, and river proximity.
        </p>
        <div className="stat-row">
          {stats.map(([value, caption], index) => (
            <article className="stat-card" key={caption}>
              <span className="stat-icon">{["★", "☂", "≋"][index]}</span>
              <div>
                <strong>{value}</strong>
                <p>{caption}</p>
              </div>
            </article>
          ))}
        </div>
        <div style={{ display: "flex", gap: "14px", marginTop: "10px" }}>
          <button className="primary-action" onClick={() => onNavigate("explorer")}>
            Explore the flood maps <span>→</span>
          </button>
          <button className="secondary-action" onClick={() => onNavigate("area_report")}>
            Custom Area Report <span>↗</span>
          </button>
        </div>
      </div>
      <aside className="home-note">
        <span>i</span> Machine Learning models (Random Forest, XGBoost), AHP MCDA baseline, and 13
        years of historical satellite flood maps are available.
      </aside>
    </section>
  );
}

function ExplorerScreen({ metrics }) {
  const [activeLayer, setActiveLayer] = useState("rf");
  const [opacity, setOpacity] = useState(0.74);
  const [compare, setCompare] = useState(false);
  const [rainfallFrame, setRainfallFrame] = useState({ year: "2024", month: "06" });
  const [rainfallView, setRainfallView] = useState("risk");
  const [historicalYear, setHistoricalYear] = useState(null);
  const [selectedPoint, setSelectedPoint] = useState(null);
  const [pointGrid, setPointGrid] = useState(null);

  useEffect(() => {
    getLayerJson("point_data_grid.json")
      .then(setPointGrid)
      .catch(() => setPointGrid(null));
  }, []);

  const item = layerSets[activeLayer];
  const isMonthlyRainfall = activeLayer === "rainfall" && rainfallView === "monthly";

  const pointValues = useMemo(() => {
    if (!selectedPoint || !pointGrid) return null;
    const { south, west, north, east } = pointGrid.bounds;
    const col = Math.max(
      0,
      Math.min(
        pointGrid.sampleWidth - 1,
        Math.round(((selectedPoint.lng - west) / (east - west)) * (pointGrid.sampleWidth - 1))
      )
    );
    const row = Math.max(
      0,
      Math.min(
        pointGrid.sampleHeight - 1,
        Math.round(((north - selectedPoint.lat) / (north - south)) * (pointGrid.sampleHeight - 1))
      )
    );
    const values = pointGrid.data[row]?.[col];
    return values && !values.every((value) => value === null || value === 0) ? values : null;
  }, [selectedPoint, pointGrid]);

  return (
    <section className="screen explorer-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Interactive layers</p>
          <h1>Explore the flood evidence</h1>
          <p>
            Compare machine learning susceptibility maps (Random Forest, XGBoost), AHP MCDA baseline,
            and individual environmental factors. Use the comparison modal to inspect continuous
            measurements against risk classes.
          </p>
        </div>
        <button className="secondary-action" onClick={() => setCompare(true)}>
          Compare map views <span>↗</span>
        </button>
      </div>

      <div className="explorer-layout">
        <aside className="layer-panel">
          <p className="panel-kicker">SUSCEPTIBILITY MODELS</p>
          {["rf", "xgboost", "mcda", "combined"].map((key) => {
            const val = layerSets[key];
            return (
              <button
                key={key}
                className={activeLayer === key ? "layer-tab selected" : "layer-tab"}
                onClick={() => {
                  setActiveLayer(key);
                  setHistoricalYear(null);
                }}
              >
                <strong>{val.label}</strong>
                <small>{val.subtitle}</small>
              </button>
            );
          })}

          <p className="panel-kicker" style={{ marginTop: "16px" }}>
            TERRAIN & ENVIRONMENTAL FACTORS
          </p>
          {["elevation", "rainfall", "river", "hand", "ndvi", "lulc"].map((key) => {
            const val = layerSets[key];
            return (
              <button
                key={key}
                className={activeLayer === key ? "layer-tab selected" : "layer-tab"}
                onClick={() => {
                  setActiveLayer(key);
                  setHistoricalYear(null);
                }}
              >
                <strong>{val.label}</strong>
                <small>{val.subtitle}</small>
              </button>
            );
          })}

          <p className="panel-kicker" style={{ marginTop: "16px" }}>
            YEARLY FLOOD MAPS (2014–2026)
          </p>
          <div style={{ padding: "0 4px" }}>
            <select
              value={historicalYear || ""}
              onChange={(e) => setHistoricalYear(e.target.value ? Number(e.target.value) : null)}
              style={{
                width: "100%",
                padding: "8px",
                borderRadius: "5px",
                border: "1px solid #b9d2cf",
                fontSize: "12px",
              }}
            >
              <option value="">Off (No historical flood mask)</option>
              {Array.from({ length: 13 }, (_, i) => 2014 + i).map((yr) => (
                <option key={yr} value={yr}>
                  {yr} Satellite Inundation Mask
                </option>
              ))}
            </select>
          </div>

          <div className="control-block">
            <label htmlFor="opacity">
              {isMonthlyRainfall ? "Monthly surface opacity" : "Risk layer opacity"}
              <output>{Math.round(opacity * 100)}%</output>
            </label>
            <input
              id="opacity"
              type="range"
              min="20"
              max="95"
              value={opacity * 100}
              onChange={(e) => setOpacity(Number(e.target.value) / 100)}
            />
          </div>

          {activeLayer === "rainfall" && (
            <div className="control-block">
              <div className="view-switch">
                <button
                  className={rainfallView === "risk" ? "chosen" : ""}
                  onClick={() => setRainfallView("risk")}
                >
                  Risk classes
                </button>
                <button
                  className={rainfallView === "monthly" ? "chosen" : ""}
                  onClick={() => setRainfallView("monthly")}
                >
                  Monthly rainfall
                </button>
              </div>
              <RainfallTimeline frame={rainfallFrame} setFrame={setRainfallFrame} />
              <small>
                {isMonthlyRainfall
                  ? "Monthly CHIRPS rainfall surface: dark blue represents higher rainfall."
                  : "The matching monthly five-class susceptibility layer plays with the timeline."}
              </small>
            </div>
          )}

          <div className="map-key">
            {isMonthlyRainfall ? (
              <>
                <b>Rainfall intensity</b>
                <ContinuousLegend layer="rainfall" metrics={metrics} />
              </>
            ) : (
              <>
                <b>Risk index — relative susceptibility</b>
                <RiskLegend />
              </>
            )}
            {historicalYear && (
              <div
                style={{
                  marginTop: "8px",
                  fontSize: "11px",
                  color: "#0066cc",
                  display: "flex",
                  alignItems: "center",
                  gap: "6px",
                }}
              >
                <span
                  style={{
                    display: "inline-block",
                    width: "12px",
                    height: "12px",
                    background: "#1e90ff",
                    borderRadius: "2px",
                  }}
                />
                <span>Observed Flooded ({historicalYear})</span>
              </div>
            )}
          </div>

          {selectedPoint && (
            <div className="selection-summary">
              <b>Selected location</b>
              <span>
                {selectedPoint.lat.toFixed(4)}° N, {selectedPoint.lng.toFixed(4)}° E
              </span>
              {pointValues ? (
                <>
                  <span>{Number(pointValues[0]).toFixed(1)} m elevation</span>
                  <span>{Math.round(pointValues[2]).toLocaleString()} mm rainfall</span>
                  <span>{Math.round(pointValues[6]).toLocaleString()} m from river</span>
                </>
              ) : (
                <span>Inside study grid</span>
              )}
            </div>
          )}
        </aside>

        <div className="map-frame">
          <div className="map-title">
            <div>
              <p>{isMonthlyRainfall ? `Monthly rainfall — ${rainfallFrame.year}` : item.label}</p>
              <span>
                {isMonthlyRainfall
                  ? "CHIRPS rainfall surface; use the timeline to change month"
                  : item.subtitle}
              </span>
            </div>
            <span className="live-dot">Interactive layer</span>
          </div>
          <RasterMap
            activeLayer={activeLayer}
            opacity={opacity}
            rainfallFrame={activeLayer === "rainfall" ? rainfallFrame : undefined}
            rainfallMode={rainfallView === "monthly" ? "continuous" : "risk"}
            historicalYear={historicalYear}
            onPoint={setSelectedPoint}
          />
          <div className="map-caption">
            Click a map location to read its processed values. Open comparison to inspect the
            continuous source surface, hillshade, or slope where applicable.
          </div>
        </div>
      </div>

      {compare && (
        <CompareDialog
          layer={activeLayer}
          onClose={() => setCompare(false)}
          metrics={metrics}
        />
      )}
    </section>
  );
}

function PointReportScreen() {
  const [point, setPoint] = useState(null);
  const [grid, setGrid] = useState(null);

  useEffect(() => {
    getLayerJson("point_data_grid.json")
      .then(setGrid)
      .catch(() => setGrid(null));
  }, []);

  const report = useMemo(() => {
    if (!point || !grid) return null;
    const { south, west, north, east } = grid.bounds;
    const col = Math.max(
      0,
      Math.min(
        grid.sampleWidth - 1,
        Math.round(((point.lng - west) / (east - west)) * (grid.sampleWidth - 1))
      )
    );
    const row = Math.max(
      0,
      Math.min(
        grid.sampleHeight - 1,
        Math.round(((north - point.lat) / (north - south)) * (grid.sampleHeight - 1))
      )
    );
    const values = grid.data[row]?.[col];
    if (!values || values.every((value) => value === null || value === 0)) return null;
    return {
      elevation: values[0],
      rainfall: values[2],
      proximity: values[6],
      riskClass: values[11],
      score: values[12],
    };
  }, [point, grid]);

  const downloadReport = () => {
    if (!point || !report) return;
    const risks = ["Very low", "Low", "Moderate", "High", "Very high"];
    const risk = risks[Math.max(0, Math.min(4, Math.round(report.riskClass) - 1))];
    const html = `<!doctype html><html><head><title>GeoAI Location Report</title><style>body{font:15px Arial;color:#123342;margin:44px;max-width:800px}header{border-bottom:4px solid #168584;padding-bottom:18px}h1{font:32px Georgia;margin:0;color:#0b3445}h2{font:20px Georgia;color:#0b3445;margin-top:32px}.tag{display:inline-block;background:#e4f5f2;color:#127573;padding:7px 10px;border-radius:14px;font-weight:bold}.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}.item{border:1px solid #cbdcda;padding:15px;border-radius:7px}.label{display:block;color:#607a83;font-size:12px;text-transform:uppercase}.value{font-size:22px;font-weight:bold;margin-top:5px}footer{margin-top:38px;border-top:1px solid #cbdcda;padding-top:14px;color:#607a83;font-size:12px}</style></head><body><header><h1>GeoAI Flood Susceptibility</h1><p>Lakhimpur & Dhemaji · Upper Brahmaputra Basin</p><span class="tag">Relative susceptibility: ${risk}</span></header><h2>Selected location</h2><p>${point.lat.toFixed(5)}° N, ${point.lng.toFixed(5)}° E</p><div class="grid"><div class="item"><span class="label">Elevation</span><div class="value">${Number(report.elevation).toFixed(1)} m</div></div><div class="item"><span class="label">Monsoon rainfall</span><div class="value">${Math.round(report.rainfall).toLocaleString()} mm</div></div><div class="item"><span class="label">Nearest river</span><div class="value">${Math.round(report.proximity).toLocaleString()} m</div></div><div class="item"><span class="label">MCDA score</span><div class="value">${Number(report.score).toFixed(3)}</div></div></div><h2>Interpretation</h2><p>This location-level result is sampled from the processed project grid. It communicates relative susceptibility from elevation, monsoon rainfall and river proximity, and is not an official flood warning or a prediction of event timing.</p><footer>Prepared by GeoAI Flood Risk dashboard · ${new Date().toLocaleDateString()}<br>North Lakhimpur College (Autonomous)</footer></body></html>`;
    const anchor = document.createElement("a");
    anchor.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
    anchor.download = "geoai-location-report.html";
    anchor.click();
    URL.revokeObjectURL(anchor.href);
  };

  return (
    <section className="screen report-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Location query</p>
          <h1>Point report</h1>
          <p>
            Click an area on the combined susceptibility map. The report reads the actual processed
            grid cell for terrain, rainfall, river distance, and MCDA class.
          </p>
        </div>
      </div>
      <div className="report-layout">
        <div className="map-frame report-map">
          <RasterMap activeLayer="combined" opacity={0.68} onPoint={setPoint} />
          <div className="map-caption">
            Click a location within the study boundary. A red location marker will remain visible
            while you review the report.
          </div>
        </div>
        <aside className="report-card">
          {report ? (
            <>
              <p className="eyebrow">Selected area</p>
              <h2>Local flood context</h2>
              <p className="coordinates">
                {point.lat.toFixed(5)}° N, {point.lng.toFixed(5)}° E
              </p>
              <dl>
                <div>
                  <dt>Terrain context</dt>
                  <dd>{Number(report.elevation).toFixed(1)} m elevation</dd>
                </div>
                <div>
                  <dt>Rainfall context</dt>
                  <dd>{Math.round(report.rainfall).toLocaleString()} mm monsoon rainfall</dd>
                </div>
                <div>
                  <dt>River context</dt>
                  <dd>{Math.round(report.proximity).toLocaleString()} m to nearest river</dd>
                </div>
                <div>
                  <dt>Combined class</dt>
                  <dd>
                    {
                      ["Very low", "Low", "Moderate", "High", "Very high"][
                        Math.max(0, Math.min(4, Math.round(report.riskClass) - 1))
                      ]
                    }
                  </dd>
                </div>
              </dl>
              <p className="report-disclaimer">
                Values come from the project’s processed sample grid. They are decision-support
                context, not field measurements or an official warning.
              </p>
              <button className="primary-action" onClick={downloadReport}>
                Download report
              </button>
            </>
          ) : (
            <>
              <span className="empty-icon">⌖</span>
              <h2>Select an area</h2>
              <p>
                {grid
                  ? "Click within the study boundary to read the processed values at that location."
                  : "Loading processed point-grid values…"}
              </p>
            </>
          )}
        </aside>
      </div>
    </section>
  );
}

function AreaReportScreen() {
  const [drawingMode, setDrawingMode] = useState(false);
  const [drawnPoints, setDrawnPoints] = useState([]);
  const [districtsGeo, setDistrictsGeo] = useState(null);
  const [activeGeoJSON, setActiveGeoJSON] = useState(null);
  const [reportResult, setReportResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);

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

  const classDonutData = useMemo(() => {
    if (!reportResult?.report?.class_distribution) return null;
    const dist = reportResult.report.class_distribution;
    return {
      labels: dist.map((d) => d.class_name),
      datasets: [
        {
          data: dist.map((d) => d.percentage),
          backgroundColor: ["#187267", "#87ae69", "#e9c66b", "#d38a30", "#bb4b3b"],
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

  return (
    <section className="screen report-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Zonal Statistics & Decision Support</p>
          <h1>Area Assessment Report</h1>
          <p>
            Draw a custom polygon on the map or choose an administrative district to extract zonal
            statistics, latitude-corrected area, local SHAP drivers, and download a publication-grade PDF.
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
            activeLayer="rf"
            opacity={0.72}
            polygonGeoJSON={activeGeoJSON}
            onMapClick={drawingMode ? handleMapClick : null}
          />
          <div className="map-caption">
            {drawingMode
              ? `Click on the map to add vertices (${drawnPoints.length} points placed). When finished, click 'Finish Polygon'.`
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

              <div style={{ marginTop: "18px" }}>
                <b style={{ fontSize: "13px", display: "block", marginBottom: "8px" }}>
                  Susceptibility Distribution
                </b>
                <div style={{ height: "190px", position: "relative" }}>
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

              <div style={{ marginTop: "22px" }}>
                <b style={{ fontSize: "13px", display: "block", marginBottom: "8px" }}>
                  Top 5 Local Drivers (Local SHAP)
                </b>
                <div style={{ height: "170px", position: "relative" }}>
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

function InsightsScreen({ metrics }) {
  const [activeShapModel, setActiveShapModel] = useState("rf");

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
          borderColor: "#187267",
          backgroundColor: "#187267",
          borderWidth: 2.2,
          pointRadius: 0,
          tension: 0.1,
        },
        {
          label: `XGBoost (AUC = ${metrics.comparison_table.spatial_test["XGBoost"]?.auc})`,
          data: xgbCurve,
          borderColor: "#d38a30",
          backgroundColor: "#d38a30",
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
            {metrics?.insights_notes?.temporal_test_explanation}
          </div>
        </article>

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
                  <td style={{ color: "#187267", fontWeight: "700" }}>+{ablation?.no_hand?.rf_auc_delta}</td>
                  <td>{ablation?.no_hand?.xgb_auc}</td>
                  <td style={{ color: "#187267", fontWeight: "700" }}>+{ablation?.no_hand?.xgb_auc_delta}</td>
                </tr>
                <tr style={{ background: "#eef6f4" }}>
                  <td><b>(iii) All Features (Full Model)</b></td>
                  <td>All factors + HAND (Drainage Height) + LULC One-Hot</td>
                  <td className="highlight-col">{ablation?.all_features?.rf_auc}</td>
                  <td style={{ color: "#187267", fontWeight: "700" }}>+{ablation?.all_features?.rf_auc_delta}</td>
                  <td className="highlight-col">{ablation?.all_features?.xgb_auc}</td>
                  <td style={{ color: "#187267", fontWeight: "700" }}>+{ablation?.all_features?.xgb_auc_delta}</td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="insights-callout">
            <strong>Ablation Interpretation:</strong>
            {metrics?.insights_notes?.terrain_importance}
          </div>
        </article>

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
            {metrics?.insights_notes?.climate_ndvi_note}
          </div>
        </article>

        <article className="insight-section">
          <div className="insight-section-header">
            <h2>AHP MCDA Analytical Hierarchy Process Benchmark</h2>
            <span className={`badge ${ahp?.consistent ? "badge-success" : "badge-warning"}`}>
              Consistency Ratio CR = {ahp?.consistency_ratio} ({ahp?.consistent ? "Consistent" : "Inconsistent"})
            </span>
          </div>

          <p style={{ fontSize: "13px", color: "#4f6b76" }}>
            The AHP baseline uses Saaty's pairwise comparison matrix evaluated with principal eigenvector weighting:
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

function AboutScreen() {
  return (
    <section className="screen about-screen">
      <div className="screen-intro">
        <div>
          <p className="eyebrow">Project documentation</p>
          <h1>About & sources</h1>
          <p>
            GeoAI Flood Risk is an academic geospatial decision-support dashboard for exploring flood
            susceptibility in Lakhimpur and Dhemaji, Assam.
          </p>
        </div>
      </div>
      <div className="about-grid">
        <article>
          <h2>Study inputs</h2>
          <p>
            The project uses digital elevation, monsoon rainfall, river-proximity, HAND, NDVI, and
            ESA WorldCover rasters, combined through Machine Learning (Random Forest, XGBoost) and
            AHP MCDA.
          </p>
          <a href={apiUrl("/layers/project_metrics.json")} target="_blank" rel="noreferrer">
            Open project metrics →
          </a>
        </article>
        <article>
          <h2>Map conventions</h2>
          <p>
            Continuous maps show original parameter variation. Risk maps classify that variation into
            five relative classes. Hillshade is visual terrain context, not a flood-risk output.
          </p>
          <a href="/method_comparison.html">Read method comparison →</a>
        </article>
        <article>
          <h2>Responsible use</h2>
          <p>
            This academic prototype communicates spatial patterns and should not be treated as an
            official warning system or a substitute for local authority guidance.
          </p>
          <a href="/paper_benchmark.html">View paper benchmark →</a>
        </article>
      </div>
    </section>
  );
}

export default function App() {
  const [active, setActive] = useState("home");
  const [splash, setSplash] = useState(true);
  const [metrics, setMetrics] = useState(null);

  useEffect(() => {
    const timer = setTimeout(() => setSplash(false), 1400);
    return () => clearTimeout(timer);
  }, []);

  useEffect(() => {
    fetchMetrics()
      .then(setMetrics)
      .catch(() =>
        getLayerJson("project_metrics.json")
          .then(setMetrics)
          .catch(() => setMetrics(null))
      );
  }, []);

  const navigate = (screen) => {
    setActive(screen);
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  const screens = {
    home: <HomeScreen metrics={metrics} onNavigate={navigate} />,
    explorer: <ExplorerScreen metrics={metrics} />,
    area_report: <AreaReportScreen />,
    point_report: <PointReportScreen />,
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
