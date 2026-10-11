// The existing Python analysis pipeline exports web-ready assets into public/layers.
// Leave VITE_API_BASE_URL empty for local/static hosting, or point it at a server
// that exposes the same /layers/* paths when the backend is deployed separately.
const baseUrl = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");
// Increment when exported web rasters are regenerated so stale browser-cached
// images cannot remain misaligned after a spatial-export correction.
const layerVersion = "aoi-bounds-20261012";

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
