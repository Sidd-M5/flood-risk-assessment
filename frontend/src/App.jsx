import { useEffect, useMemo, useRef, useState } from "react";
import L from "leaflet";
import { apiUrl, getLayerJson, layerUrl } from "./api";

const layerSets = {
  elevation: {
    label: "Elevation & terrain",
    subtitle: "Low-lying terrain and landform context",
    risk: layerUrl("elevation_risk.png"),
    continuous: layerUrl("elevation_continuous.png"),
    hillshade: layerUrl("elevation_hillshade.png"),
    extra: layerUrl("slope_continuous.png"),
    unit: "metres above sea level",
  },
  rainfall: {
    label: "Monsoon rainfall",
    subtitle: "Rainfall intensity and relative rainfall susceptibility",
    risk: layerUrl("rainfall_risk.png"),
    continuous: layerUrl("rainfall_continuous.png"),
    unit: "millimetres (June–September)",
  },
  river: {
    label: "River proximity",
    subtitle: "Distance to river channels and associated exposure",
    risk: layerUrl("river_proximity_risk.png"),
    continuous: layerUrl("river_distance_continuous.png"),
    unit: "distance from a river (metres)",
  },
  combined: {
    label: "Combined susceptibility",
    subtitle: "MCDA synthesis of the three available parameters",
    risk: layerUrl("combined_risk.png"),
    continuous: layerUrl("combined_risk_continuous.png"),
    unit: "weighted susceptibility score",
  },
};

function Logo({ compact = false }) {
  return <div className={`brand ${compact ? "brand--compact" : ""}`}>
    <img className="brand-mark" src={apiUrl("/geoai-logo.png")} alt="" />
    {!compact && <span className="brand-copy"><strong>GeoAI Flood Risk</strong><small>Lakhimpur & Dhemaji<br />Upper Brahmaputra Basin</small></span>}
  </div>;
}

function SplashScreen({ onFinish }) {
  return <div className="splash" aria-label="Loading GeoAI Flood Risk">
    <div className="splash-orbit" />
    <Logo compact />
    <p>GeoAI Flood Risk</p>
    <span>Mapping flood susceptibility</span>
    <button onClick={onFinish}>Skip intro</button>
  </div>;
}

function Header({ active, onNavigate }) {
  const nav = [["home", "Home"], ["explorer", "Map explorer"], ["report", "Point report"], ["insights", "Model insights"]];
  return <header className="site-header">
    <button className="brand-button" onClick={() => onNavigate("home")} aria-label="Go to home"><Logo /></button>
    <nav aria-label="Main navigation">
      {nav.map(([key, label]) => <button key={key} className={active === key ? "active" : ""} onClick={() => onNavigate(key)}>{label}</button>)}
    </nav>
  </header>;
}

function Footer({ onNavigate }) {
  return <footer className="site-footer">
    <button onClick={() => onNavigate("about")}>About & sources</button>
    <p>© {new Date().getFullYear()} <strong>A. P. Shah Institute of Technology </strong></p>
    <span>GeoAI decision-support dashboard</span>
  </footer>;
}

function RiskLegend() {
  return <div className="legend risk-legend"><span><i className="risk-1" />Very low</span><span><i className="risk-2" />Low</span><span><i className="risk-3" />Moderate</span><span><i className="risk-4" />High</span><span><i className="risk-5" />Very high</span></div>;
}

function ContinuousLegend({ layer, context, metrics }) {
  const legend = {
    elevation: context === "hillshade"
      ? { className: "legend-hillshade", low: "Shadowed terrain", high: "Illuminated terrain" }
      : context === "slope"
        ? { className: "legend-slope", low: "Gentle slope", high: "Steep slope" }
        : { className: "legend-elevation", low: "Low elevation", high: "High elevation" },
    rainfall: { className: "legend-rainfall", low: "Lower rainfall", high: "Higher rainfall" },
    river: { className: "legend-river", low: "Nearer to river", high: "Farther from river" },
    combined: { className: "legend-combined", low: "Lower index", high: "Higher index" },
  }[layer];
  const breaks = layer === "elevation" ? metrics?.dem?.quantile_breaks_m : layer === "rainfall" ? metrics?.rainfall?.quantile_breaks_mm : layer === "river" ? metrics?.rivers?.quantile_breaks_m : null;
  return <div className="continuous-key"><span>{legend.low}</span><i className={legend.className} /><span>{legend.high}</span>{breaks && <div className="break-values">{breaks.map((value, index) => <b key={`${value}-${index}`}>{Math.round(value)}{index < breaks.length - 1 && <em />}</b>)}</div>}</div>;
}

function RasterMap({ activeLayer, opacity = 0.74, onPoint, rainfallFrame, rainfallMode = "risk" }) {
  const element = useRef(null);
  const map = useRef(null);
  const raster = useRef(null);
  const contextRaster = useRef(null);
  const labels = useRef(null);
  const bounds = useRef(null);
  const pointMarker = useRef(null);
  const [mapReady, setMapReady] = useState(false);

  useEffect(() => {
    let alive = true;
    if (!element.current || map.current) return undefined;
    const instance = L.map(element.current, { zoomControl: true, scrollWheelZoom: true, attributionControl: true });
    map.current = instance;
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
      bounds.current = [[extent.south, extent.west], [extent.north, extent.east]];
      instance.fitBounds(bounds.current, { padding: [12, 12] });
      L.geoJSON(rivers, { style: { color: "#238d9a", weight: 1.1, opacity: .75 } }).addTo(instance);
      labels.current = L.geoJSON(boundary, { style: { color: "#083346", weight: 2, fillOpacity: 0 } }).addTo(instance);
      setMapReady(true);
    }).catch(() => instance.setView([27.45, 94.38], 9));
    instance.on("click", e => {
      if (pointMarker.current) pointMarker.current.remove();
      pointMarker.current = L.marker(e.latlng, { icon: L.divIcon({ className: "location-pin", html: "<span>⌖</span>", iconSize: [34, 42], iconAnchor: [17, 40] }) }).addTo(instance);
      onPoint?.(e.latlng);
    });
    return () => { alive = false; instance.remove(); map.current = null; };
  }, [onPoint]);

  useEffect(() => {
    if (!map.current || !bounds.current) return;
    if (raster.current) raster.current.remove();
    if (contextRaster.current) contextRaster.current.remove();
    const item = layerSets[activeLayer];
    if (activeLayer === "rainfall" && rainfallFrame && rainfallMode === "continuous") {
      const rainfallSurface = layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}_continuous.png`);
      contextRaster.current = L.imageOverlay(rainfallSurface, bounds.current, { opacity: Math.min(opacity, .82) }).addTo(map.current);
    } else {
      const riskSurface = activeLayer === "rainfall" && rainfallFrame ? layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}.png`) : item.risk;
      raster.current = L.imageOverlay(riskSurface, bounds.current, { opacity }).addTo(map.current);
    }
    raster.current.bringToBack();
    contextRaster.current?.bringToBack();
  }, [activeLayer, opacity, mapReady, rainfallFrame, rainfallMode]);

  return <div ref={element} className="leaflet-map" aria-label={`${layerSets[activeLayer].label} interactive map`} />;
}

function ComparisonMap({ rasterUrl, label }) {
  const element = useRef(null);
  const map = useRef(null);
  const image = useRef(null);
  const bounds = useRef(null);
  const [ready, setReady] = useState(false);
  useEffect(() => {
    let alive = true;
    const instance = L.map(element.current, { zoomControl: true, scrollWheelZoom: false, attributionControl: true });
    map.current = instance;
    // Create a dedicated pane between tiles (200) and overlays (400) so the
    // raster always sits above the basemap but below rivers + boundary GeoJSON.
    const pane = instance.createPane("rasterPane");
    pane.style.zIndex = 250;
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "&copy; OpenStreetMap contributors" }).addTo(instance);
    Promise.all([getLayerJson("unified_bounds.json"), getLayerJson("boundary.geojson"), getLayerJson("rivers.geojson")]).then(([extent, boundary, rivers]) => {
      if (!alive) return;
      bounds.current = [[extent.south, extent.west], [extent.north, extent.east]];
      instance.fitBounds(bounds.current, { padding: [8, 8] });
      // Rivers and boundary go into the default overlay pane (400) so they
      // always render on top of the raster image.
      L.geoJSON(rivers, { style: { color: "#238d9a", weight: 1, opacity: .7 } }).addTo(instance);
      L.geoJSON(boundary, { style: { color: "#083346", weight: 2, fillOpacity: 0 } }).addTo(instance);
      setReady(true);
    });
    return () => { alive = false; instance.remove(); map.current = null; };
  }, []);
  useEffect(() => {
    if (!ready || !map.current || !bounds.current) return;
    if (image.current) image.current.remove();
    // Place the image in the dedicated raster pane — no bringToBack() needed.
    image.current = L.imageOverlay(rasterUrl, bounds.current, {
      opacity: .82,
      pane: "rasterPane",
    }).addTo(map.current);
  }, [ready, rasterUrl]);
  return <div ref={element} className="comparison-leaflet" aria-label={label} />;
}

function RainfallTimeline({ frame, setFrame, compact = false }) {
  const months = [{ value: "06", label: "Jun" }, { value: "07", label: "Jul" }, { value: "08", label: "Aug" }, { value: "09", label: "Sep" }];
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return undefined;
    const timer = setInterval(() => setFrame(current => ({ ...current, month: months[(months.findIndex(item => item.value === current.month) + 1) % months.length].value })), 900);
    return () => clearInterval(timer);
  }, [playing, setFrame]);
  return <div className={`rainfall-timeline ${compact ? "rainfall-timeline--compact" : ""}`}><span>Rainfall timeline</span><div className="year-pills">{["2019", "2022", "2024"].map(year => <button className={frame.year === year ? "chosen" : ""} key={year} onClick={() => setFrame(current => ({ ...current, year }))}>{year}</button>)}</div><button className="play-button" onClick={() => setPlaying(value => !value)} aria-label={playing ? "Pause rainfall playback" : "Play rainfall playback"}>{playing ? "Ⅱ" : "▶"}</button><input aria-label="Rainfall month" type="range" min="6" max="9" value={Number(frame.month)} onChange={event => setFrame(current => ({ ...current, month: String(event.target.value).padStart(2, "0") }))} /><b>{months.find(item => item.value === frame.month)?.label}</b></div>;
}

function CompareDialog({ layer, onClose, metrics }) {
  const [context, setContext] = useState("continuous");
  const [rainfallFrame, setRainfallFrame] = useState({ year: "2024", month: "06" });
  const item = layerSets[layer];
  const contextAsset = layer === "rainfall" ? layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}_continuous.png`) : context === "hillshade" ? item.hillshade : context === "slope" ? item.extra : item.continuous;
  const riskAsset = layer === "rainfall" ? layerUrl(`rainfall_${rainfallFrame.year}${rainfallFrame.month}.png`) : item.risk;
  const contextTitle = context === "hillshade" ? "Hillshade terrain view" : context === "slope" ? "Slope view" : "Continuous measurement";
  const supportsTerrain = layer === "elevation";
  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { document.body.style.overflow = previousOverflow; };
  }, []);
  return <div className="modal-backdrop" role="presentation" onMouseDown={onClose}>
    <section className="compare-modal" role="dialog" aria-modal="true" aria-labelledby="compare-title" onMouseDown={e => e.stopPropagation()}>
      <div className="modal-heading"><div><p className="eyebrow">Understand the comparison</p><h2 id="compare-title">{item.label}: evidence vs. susceptibility</h2></div><button className="close-button" onClick={onClose} aria-label="Close comparison">×</button></div>
      <p className="compare-explainer">The left map shows the original geographic measurement. The right map reclassifies that evidence into relative flood susceptibility classes. It is not a prediction of a flood on a specific date.</p>
      <div className="compare-controls"><label>Left map view <select value={context} onChange={e => setContext(e.target.value)}><option value="continuous">Continuous measurement</option>{supportsTerrain && <option value="hillshade">Hillshade terrain</option>}{supportsTerrain && <option value="slope">Slope</option>}</select></label><span>Right map: relative risk classification</span>{layer === "rainfall" && <RainfallTimeline frame={rainfallFrame} setFrame={setRainfallFrame} compact />}</div>
      <div className="comparison-grid"><article><div className="map-label"><strong>{contextTitle}</strong><span>{context === "hillshade" ? "Terrain illumination; not a risk score" : context === "slope" ? "Slope steepness; not a risk score" : item.unit}</span></div><ComparisonMap rasterUrl={contextAsset} label={`${contextTitle} for ${item.label}`} /><ContinuousLegend layer={layer} context={context} metrics={metrics} /></article><article><div className="map-label"><strong>Relative flood susceptibility</strong><span>{layer === "rainfall" ? "Matching selected month, reclassified into five classes" : "Reclassified from the study parameter"}</span></div><ComparisonMap rasterUrl={riskAsset} label={`${item.label} susceptibility classes`} /><RiskLegend /></article></div>
      <p className="method-note">How to read it: continuous maps preserve variation in the measured data; classed maps group that variation into five interpretable levels. Hillshade only helps you see relief, while slope describes steepness.</p>
    </section>
  </div>;
}

function HomeScreen({ metrics, onNavigate }) {
  const stats = metrics ? [
    ["40.0%", "of the study area classified High / Very High by MCDA."],
    [`${Math.round(metrics.rainfall?.mean_monsoon_mm || 1773).toLocaleString()} mm`, "mean June–September rainfall across the analysis years."],
    [`${metrics.river?.pct_within_1km || "91.1"}%`, "of mapped area lies within 1 km of a river."],
  ] : [["—", "Loading study statistics"], ["—", "Loading study statistics"], ["—", "Loading study statistics"]];
  return <section className="home-screen">
    <div className="topography" aria-hidden="true"><span /><span /><span /></div>
    <div className="hero-content"><p className="eyebrow">Decision-support dashboard</p><h1>Mapping where floods are<br />most likely to strike.</h1><p className="hero-copy">A geospatial decision-support tool for understanding flood susceptibility across Lakhimpur and Dhemaji through terrain, monsoon rainfall, and river proximity.</p><div className="stat-row">{stats.map(([value, caption], index) => <article className="stat-card" key={caption}><span className="stat-icon">{["⌖", "☂", "≋"][index]}</span><div><strong>{value}</strong><p>{caption}</p></div></article>)}</div><button className="primary-action" onClick={() => onNavigate("explorer")}>Explore the flood maps <span>→</span></button></div>
    <aside className="home-note"><span>i</span> Elevation, rainfall, and river proximity layers are available. Use Map explorer to view each parameter and its flood-risk interpretation.</aside>
  </section>;
}

function ExplorerScreen({ metrics }) {
  const [activeLayer, setActiveLayer] = useState("elevation");
  const [opacity, setOpacity] = useState(.74);
  const [compare, setCompare] = useState(false);
  const [rainfallFrame, setRainfallFrame] = useState({ year: "2024", month: "06" });
  const [rainfallView, setRainfallView] = useState("risk");
  const [selectedPoint, setSelectedPoint] = useState(null);
  const [pointGrid, setPointGrid] = useState(null);
  useEffect(() => { getLayerJson("point_data_grid.json").then(setPointGrid).catch(() => setPointGrid(null)); }, []);
  const item = layerSets[activeLayer];
  const isMonthlyRainfall = activeLayer === "rainfall" && rainfallView === "monthly";
  const pointValues = useMemo(() => {
    if (!selectedPoint || !pointGrid) return null;
    const { south, west, north, east } = pointGrid.bounds;
    const col = Math.max(0, Math.min(pointGrid.sampleWidth - 1, Math.round(((selectedPoint.lng - west) / (east - west)) * (pointGrid.sampleWidth - 1))));
    const row = Math.max(0, Math.min(pointGrid.sampleHeight - 1, Math.round(((north - selectedPoint.lat) / (north - south)) * (pointGrid.sampleHeight - 1))));
    const values = pointGrid.data[row]?.[col];
    return values && !values.every(value => value === null || value === 0) ? values : null;
  }, [selectedPoint, pointGrid]);
  return <section className="screen explorer-screen"><div className="screen-intro"><div><p className="eyebrow">Interactive layers</p><h1>Explore the flood evidence</h1><p>Start with a parameter to understand its geographic pattern, then compare the source measurement with its susceptibility class. The combined map brings all three inputs together.</p></div><button className="secondary-action" onClick={() => setCompare(true)}>Compare map views <span>↗</span></button></div><div className="explorer-layout"><aside className="layer-panel"><p className="panel-kicker">MAP PARAMETERS</p>{Object.entries(layerSets).map(([key, value]) => <button className={activeLayer === key ? "layer-tab selected" : "layer-tab"} key={key} onClick={() => setActiveLayer(key)}><strong>{value.label}</strong><small>{value.subtitle}</small></button>)}<div className="control-block"><label htmlFor="opacity">{isMonthlyRainfall ? "Monthly surface opacity" : "Risk layer opacity"}<output>{Math.round(opacity * 100)}%</output></label><input id="opacity" type="range" min="20" max="95" value={opacity * 100} onChange={e => setOpacity(Number(e.target.value) / 100)} /></div>{activeLayer === "rainfall" && <div className="control-block"><div className="view-switch"><button className={rainfallView === "risk" ? "chosen" : ""} onClick={() => setRainfallView("risk")}>Risk classes</button><button className={rainfallView === "monthly" ? "chosen" : ""} onClick={() => setRainfallView("monthly")}>Monthly rainfall</button></div><RainfallTimeline frame={rainfallFrame} setFrame={setRainfallFrame} /><small>{isMonthlyRainfall ? "Monthly CHIRPS rainfall surface: dark blue represents higher rainfall." : "The matching monthly five-class susceptibility layer plays with the timeline."}</small></div>}<div className="map-key">{isMonthlyRainfall ? <><b>Rainfall intensity</b><ContinuousLegend layer="rainfall" metrics={metrics} /></> : <><b>Risk index — monthly relative susceptibility</b><RiskLegend /></>}</div>{selectedPoint && <div className="selection-summary"><b>Selected location</b><span>{selectedPoint.lat.toFixed(4)}° N, {selectedPoint.lng.toFixed(4)}° E</span>{pointValues ? <><span>{Number(pointValues[0]).toFixed(1)} m elevation</span><span>{Math.round(pointValues[2]).toLocaleString()} mm rainfall</span><span>{Math.round(pointValues[6]).toLocaleString()} m from river</span></> : <span>Outside sampled study grid</span>}</div>}</aside><div className="map-frame"><div className="map-title"><div><p>{isMonthlyRainfall ? `Monthly rainfall — ${rainfallFrame.year}` : item.label}</p><span>{isMonthlyRainfall ? "CHIRPS rainfall surface; use the timeline to change month" : item.subtitle}</span></div><span className="live-dot">Interactive layer</span></div><RasterMap activeLayer={activeLayer} opacity={opacity} rainfallFrame={activeLayer === "rainfall" ? rainfallFrame : undefined} rainfallMode={rainfallView === "monthly" ? "continuous" : "risk"} onPoint={setSelectedPoint} /><div className="map-caption">Click a map location to read its processed values. Open comparison to inspect the continuous source surface, hillshade, or slope where applicable.</div></div></div>{compare && <CompareDialog layer={activeLayer} onClose={() => setCompare(false)} metrics={metrics} />}</section>;
}

function PointReportScreen() {
  const [point, setPoint] = useState(null);
  const [grid, setGrid] = useState(null);
  useEffect(() => { getLayerJson("point_data_grid.json").then(setGrid).catch(() => setGrid(null)); }, []);
  const report = useMemo(() => {
    if (!point || !grid) return null;
    const { south, west, north, east } = grid.bounds;
    const col = Math.max(0, Math.min(grid.sampleWidth - 1, Math.round(((point.lng - west) / (east - west)) * (grid.sampleWidth - 1))));
    const row = Math.max(0, Math.min(grid.sampleHeight - 1, Math.round(((north - point.lat) / (north - south)) * (grid.sampleHeight - 1))));
    const values = grid.data[row]?.[col];
    if (!values || values.every(value => value === null || value === 0)) return null;
    return { elevation: values[0], rainfall: values[2], proximity: values[6], riskClass: values[11], score: values[12] };
  }, [point, grid]);
  const downloadReport = () => {
    if (!point || !report) return;
    const risks = ["Very low", "Low", "Moderate", "High", "Very high"];
    const risk = risks[Math.max(0, Math.min(4, Math.round(report.riskClass) - 1))];
    const html = `<!doctype html><html><head><title>GeoAI Location Report</title><style>body{font:15px Arial;color:#123342;margin:44px;max-width:800px}header{border-bottom:4px solid #168584;padding-bottom:18px}h1{font:32px Georgia;margin:0;color:#0b3445}h2{font:20px Georgia;color:#0b3445;margin-top:32px}.tag{display:inline-block;background:#e4f5f2;color:#127573;padding:7px 10px;border-radius:14px;font-weight:bold}.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:14px}.item{border:1px solid #cbdcda;padding:15px;border-radius:7px}.label{display:block;color:#607a83;font-size:12px;text-transform:uppercase}.value{font-size:22px;font-weight:bold;margin-top:5px}footer{margin-top:38px;border-top:1px solid #cbdcda;padding-top:14px;color:#607a83;font-size:12px}</style></head><body><header><h1>GeoAI Flood Susceptibility</h1><p>Lakhimpur & Dhemaji · Upper Brahmaputra Basin</p><span class="tag">Relative susceptibility: ${risk}</span></header><h2>Selected location</h2><p>${point.lat.toFixed(5)}° N, ${point.lng.toFixed(5)}° E</p><div class="grid"><div class="item"><span class="label">Elevation</span><div class="value">${Number(report.elevation).toFixed(1)} m</div></div><div class="item"><span class="label">Monsoon rainfall</span><div class="value">${Math.round(report.rainfall).toLocaleString()} mm</div></div><div class="item"><span class="label">Nearest river</span><div class="value">${Math.round(report.proximity).toLocaleString()} m</div></div><div class="item"><span class="label">MCDA score</span><div class="value">${Number(report.score).toFixed(3)}</div></div></div><h2>Interpretation</h2><p>This location-level result is sampled from the processed project grid. It communicates relative susceptibility from elevation, monsoon rainfall and river proximity, and is not an official flood warning or a prediction of event timing.</p><footer>Prepared by GeoAI Flood Risk dashboard · ${new Date().toLocaleDateString()}<br>North Lakhimpur College (Autonomous)</footer></body></html>`;
    const anchor = document.createElement("a"); anchor.href = URL.createObjectURL(new Blob([html], { type: "text/html" })); anchor.download = "geoai-location-report.html"; anchor.click(); URL.revokeObjectURL(anchor.href);
  };
  return <section className="screen report-screen"><div className="screen-intro"><div><p className="eyebrow">Location query</p><h1>Point report</h1><p>Click an area on the combined susceptibility map. The report reads the actual processed grid cell for terrain, rainfall, river distance, and MCDA class.</p></div></div><div className="report-layout"><div className="map-frame report-map"><RasterMap activeLayer="combined" opacity={.68} onPoint={setPoint} /><div className="map-caption">Click a location within the study boundary. A red location marker will remain visible while you review the report.</div></div><aside className="report-card">{report ? <><p className="eyebrow">Selected area</p><h2>Local flood context</h2><p className="coordinates">{point.lat.toFixed(5)}° N, {point.lng.toFixed(5)}° E</p><dl><div><dt>Terrain context</dt><dd>{Number(report.elevation).toFixed(1)} m elevation</dd></div><div><dt>Rainfall context</dt><dd>{Math.round(report.rainfall).toLocaleString()} mm monsoon rainfall</dd></div><div><dt>River context</dt><dd>{Math.round(report.proximity).toLocaleString()} m to nearest river</dd></div><div><dt>Combined class</dt><dd>{["Very low", "Low", "Moderate", "High", "Very high"][Math.max(0, Math.min(4, Math.round(report.riskClass) - 1))]}</dd></div></dl><p className="report-disclaimer">Values come from the project’s processed sample grid. They are decision-support context, not field measurements or an official warning.</p><button className="primary-action" onClick={downloadReport}>Download report</button></> : <><span className="empty-icon">⌖</span><h2>Select an area</h2><p>{grid ? "Click within the study boundary to read the processed values at that location." : "Loading processed point-grid values…"}</p></>}</aside></div></section>;
}

function InsightsScreen({ metrics }) {
  const weights = metrics?.mcda?.weights || { rainfall: .4, elevation: .35, river_proximity: .25 };
  const distribution = metrics?.mcda?.risk_distribution_pct || { very_low: 19.8, low: 18.9, moderate: 21.3, high: 19.6, very_high: 20.4 };
  const zones = [["Very low", distribution.very_low, "#43a9d1"], ["Low", distribution.low, "#80c8a4"], ["Moderate", distribution.moderate, "#f1d36b"], ["High", distribution.high, "#ee9455"], ["Very high", distribution.very_high, "#d6534d"]];
  return <section className="screen insights-screen"><div className="screen-intro"><div><p className="eyebrow">Study interpretation</p><h1>Model insights</h1><p>Explore how the three mapped factors combine into relative flood susceptibility across the study area.</p></div></div><div className="insights-dashboard"><article className="method-card weights-card"><div className="card-heading"><div><p className="panel-kicker">MCDA WEIGHTING</p><h2>How the index is made</h2></div><span className="method-chip">Explainable method</span></div><p>Each raster is standardised into comparable susceptibility classes, then combined using documented weights. Higher values indicate comparatively greater susceptibility within this study area.</p><div className="weight-list">{[["Rainfall", weights.rainfall, "#2b9da0"], ["Elevation", weights.elevation, "#5593bf"], ["River proximity", weights.river_proximity, "#805cc8"]].map(([name, weight, colour]) => <div key={name}><span>{name}</span><div><i style={{ width: `${Number(weight) * 100}%`, background: colour }} /></div><b>{Math.round(Number(weight) * 100)}%</b></div>)}</div><p className="small-note">Combined MCDA map = rainfall × {weights.rainfall} + elevation × {weights.elevation} + river proximity × {weights.river_proximity}.</p></article><article className="method-card distribution-card"><p className="panel-kicker">RISK-ZONE DISTRIBUTION</p><h2>Mapped area by class</h2><div className="zone-chart">{zones.map(([label, value, colour]) => <div className="zone-row" key={label}><span>{label}</span><div className="zone-track"><i style={{ width: `${value}%`, background: colour }} /></div><b>{Number(value).toFixed(1)}%</b></div>)}</div><p className="small-note">Calculated from the classified MCDA raster; totals can vary slightly because of rounding.</p></article><article className="method-card validation-card"><p className="panel-kicker">VALIDATION CONTEXT</p><h2>What this model does—and does not—say</h2><div className="validation-state"><span>i</span><p>This study currently communicates relative susceptibility. It does not yet use a labelled historical flood inventory to claim predictive accuracy.</p></div><p>Historical flood observations can later be used to evaluate how closely the susceptibility pattern aligns with observed events.</p><div className="recommendation"><b>Recommended use</b><span>Use map patterns and point reports as decision-support context, alongside verified local and field information.</span></div></article><article className="method-card interpretation-card"><p className="panel-kicker">INTERPRET THE RESULT</p><h2>Read the combined map responsibly</h2><div className="class-matrix">{zones.map(([label,,colour]) => <span key={label}><i style={{ background: colour }} />{label}</span>)}</div><p><b>High / Very High</b> means comparatively greater susceptibility from the three available MCDA inputs. It does not confirm that a flood event has occurred or predict its timing.</p><ul><li>Rainfall captures analysed monsoon patterns, not a live forecast.</li><li>Terrain and river distance provide geographic exposure context.</li></ul></article></div></section>;
}

function AboutScreen() {
  return <section className="screen about-screen"><div className="screen-intro"><div><p className="eyebrow">Project documentation</p><h1>About & sources</h1><p>GeoAI Flood Risk is an academic geospatial decision-support dashboard for exploring flood susceptibility in Lakhimpur and Dhemaji, Assam.</p></div></div><div className="about-grid"><article><h2>Study inputs</h2><p>The project uses digital elevation, monsoon rainfall, and river-proximity rasters. These three sources are normalised and weighted to produce the combined MCDA map.</p><a href={apiUrl("/layers/project_metrics.json")} target="_blank" rel="noreferrer">Open project metrics →</a></article><article><h2>Map conventions</h2><p>Continuous maps show original parameter variation. Risk maps classify that variation into five relative classes. Hillshade is visual terrain context, not a flood-risk output.</p><a href="/method_comparison.html">Read method comparison →</a></article><article><h2>Responsible use</h2><p>This academic prototype communicates spatial patterns and should not be treated as an official warning system or a substitute for local authority guidance.</p><a href="/paper_benchmark.html">View paper benchmark →</a></article></div></section>;
}

export default function App() {
  const [active, setActive] = useState("home");
  const [splash, setSplash] = useState(true);
  const [metrics, setMetrics] = useState(null);
  useEffect(() => { const timer = setTimeout(() => setSplash(false), 1800); return () => clearTimeout(timer); }, []);
  useEffect(() => { getLayerJson("project_metrics.json").then(setMetrics).catch(() => setMetrics(null)); }, []);
  const navigate = (screen) => { setActive(screen); window.scrollTo({ top: 0, behavior: "smooth" }); };
  const screens = { home: <HomeScreen metrics={metrics} onNavigate={navigate} />, explorer: <ExplorerScreen metrics={metrics} />, report: <PointReportScreen />, insights: <InsightsScreen metrics={metrics} />, about: <AboutScreen /> };
  return <><div className="app-shell"><Header active={active} onNavigate={navigate} /><main>{screens[active]}</main><Footer onNavigate={navigate} /></div>{splash && <SplashScreen onFinish={() => setSplash(false)} />}</>;
}
