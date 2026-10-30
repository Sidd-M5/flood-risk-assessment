// Frontend API client for GeoAI Flood Susceptibility dashboard.
const baseUrl = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
const layerVersion = "20261031-ml";

export function apiUrl(path) {
  return `${baseUrl}${path.startsWith("/") ? path : `/${path}`}`;
}

export function layerUrl(fileName) {
  return `${apiUrl(`/layers/${fileName}`)}?v=${layerVersion}`;
}

export async function getLayerJson(fileName, signal) {
  const response = await fetch(layerUrl(fileName), { signal });
  if (!response.ok) throw new Error(`Unable to load layer metadata: ${fileName}`);
  return response.json();
}

export async function fetchMetrics(signal) {
  try {
    const res = await fetch(apiUrl("/api/metrics"), { signal });
    if (res.ok) return await res.json();
  } catch (err) {
    console.warn("Backend /api/metrics unavailable, falling back to static layer:", err);
  }
  // Fallback to static project_metrics.json
  const res = await fetch(layerUrl("project_metrics.json"), { signal });
  return res.json();
}

export async function postAreaReport(geometry, name = "Custom Selection", signal) {
  const res = await fetch(apiUrl("/api/report"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ geometry, name }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || err.error || "Failed to generate area report.");
  }
  return res.json();
}
