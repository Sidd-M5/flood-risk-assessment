// =====================================================================
// Flood susceptibility: Lakhimpur + Dhemaji (Assam)
// All factor layers exported on the SAME grid as the Bhuvan flood masks
// =====================================================================

// ---- 1. Grid (must match build_masks.py output) ----
var RES = 0.0003, W = 93.6, N = 28.1;
var NX = 6666, NY = 5000;                    // <- set to your mask's width, height
var region = ee.Geometry.Rectangle([W, N - NY * RES, W + NX * RES, N], 'EPSG:4326', false);
var GRID = [RES, 0, W, 0, -RES, N];
Map.centerObject(region, 8);

// ---- 2. District boundaries (check the names printed in the Console) ----
var districts = ee.FeatureCollection('FAO/GAUL/2015/level2')
  .filter(ee.Filter.eq('ADM1_NAME', 'Assam'))
  .filter(ee.Filter.inList('ADM2_NAME', ['Lakhimpur', 'Dhemaji']));
print('Districts found (expect 2):', districts.size(), districts.aggregate_array('ADM2_NAME'));
Map.addLayer(districts.style({color: 'red', fillColor: '00000000'}), {}, 'districts');
var districtMask = ee.Image(1).clip(districts.geometry()).unmask(0).rename('district_mask');

// ---- 3. Rainfall (CHIRPS daily), complete monsoon seasons 2014 to latest ----
var chirps = ee.ImageCollection('UCSB-CHG/CHIRPS/DAILY');
var latest = ee.Date(chirps.aggregate_max('system:time_start'));
var endYear = ee.Number(ee.Algorithms.If(
  latest.get('month').gte(10), latest.get('year'), ee.Number(latest.get('year')).subtract(1)));
print('CHIRPS latest date:', latest.format('YYYY-MM-dd'));
print('Last complete monsoon (Jun-Sep) year used:', endYear);

var years = ee.List.sequence(2014, endYear);
var seasonal = ee.ImageCollection.fromImages(years.map(function (y) {
  var d = chirps.filterDate(ee.Date.fromYMD(y, 6, 1), ee.Date.fromYMD(y, 10, 1))
                .select('precipitation');
  return d.sum().rename('total').addBands(d.max().rename('maxday')).set('year', y);
}));
var rain_jjas  = seasonal.select('total').mean().resample('bilinear').rename('rain_jjas_mm');
var rain_max1d = seasonal.select('maxday').mean().resample('bilinear').rename('rain_max1d_mm');

// ---- 4. Elevation and slope (Copernicus DEM GLO-30) ----
var copCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM');
var dem = copCol.mosaic().setDefaultProjection(copCol.first().projection());
var elevation = dem.resample('bilinear').rename('elevation_m');
var slope = ee.Terrain.slope(dem).resample('bilinear').rename('slope_deg');

// ---- 5. Drainage: HAND, river density, distance to river (MERIT Hydro + JRC) ----
var merit = ee.Image('MERIT/Hydro/v1_0_1');
var upa = merit.select('upa').unmask(0);                        // upstream area, km2
var hand = merit.select('hnd').resample('bilinear').rename('hand_m');

var jrcOcc = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0);

// Work on MERIT's native grid (about 93 m) so neighbourhood kernels stay small
var proj = merit.select('upa').projection();
var PIX_M = 92.8;                                   // approx. native pixel size in metres

// Distance to rivers = permanent water (JRC > 80%) or streams draining > 100 km2
var riverNet = jrcOcc.gt(80).or(upa.gt(100)).reproject(proj);
var dist_river = riverNet.fastDistanceTransform(256, 'pixels', 'squared_euclidean')
  .sqrt().multiply(PIX_M)                           // metres, capped at about 24 km
  .reproject(proj).rename('dist_river_m');

// River density = km of stream (> 10 km2 drainage) per km2, circle of about 1 km radius
var streams = upa.gt(10).reproject(proj);
var river_density = streams
  .reduceNeighborhood({reducer: ee.Reducer.sum(), kernel: ee.Kernel.circle(11, 'pixels')})
  .multiply(PIX_M / 1000)                           // stream cells to km of stream
  .divide(Math.PI * Math.pow(11 * PIX_M / 1000, 2)) // divide by circle area in km2
  .reproject(proj).rename('river_density_km_km2');
  
// ---- 6. Land cover and vegetation ----
var lulc = ee.Image('ESA/WorldCover/v200/2021').select('Map').rename('lulc_class');
var ndvi = ee.ImageCollection('MODIS/061/MOD13Q1')
  .filterDate('2014-01-01', ee.Date.fromYMD(endYear.add(1), 1, 1))
  .filter(ee.Filter.calendarRange(6, 9, 'month'))
  .select('NDVI').mean().multiply(0.0001)
  .resample('bilinear').rename('ndvi_jjas');

// ---- 7. Permanent-water occurrence (to exclude rivers from non-flood samples) ----
var jrc_occurrence = jrcOcc.rename('jrc_occurrence');

// ---- 8. Quick visual checks ----
Map.addLayer(elevation, {min: 50, max: 300}, 'elevation', false);
Map.addLayer(hand, {min: 0, max: 20}, 'HAND', false);
Map.addLayer(dist_river, {min: 0, max: 15000}, 'dist river', false);
Map.addLayer(river_density, {min: 0, max: 3}, 'river density', false);
Map.addLayer(rain_jjas, {min: 1000, max: 4000}, 'rain JJAS', false);

// ---- 9. Print region statistics for sanity checks ----
var stats = ee.Image.cat([elevation, slope, hand, dist_river, river_density, rain_jjas, rain_max1d, ndvi])
  .reduceRegion({reducer: ee.Reducer.minMax().combine(ee.Reducer.mean(), '', true),
                 geometry: districts.geometry(), scale: 500, maxPixels: 1e9});
print('Layer statistics over the two districts:', stats);

// ---- 10. Exports (nodata = -9999), one GeoTIFF per layer ----
var layers = {
  elevation: elevation, slope: slope, hand: hand,
  dist_river: dist_river, river_density: river_density,
  rain_jjas: rain_jjas, rain_max1d: rain_max1d,
  ndvi: ndvi, lulc: lulc, jrc_occurrence: jrc_occurrence,
  district_mask: districtMask
};
Object.keys(layers).forEach(function (k) {
  Export.image.toDrive({
    image: layers[k].unmask(-9999).toFloat(),
    description: k,
    folder: 'flood_factors',
    fileNamePrefix: k,
    region: region,
    crs: 'EPSG:4326',
    crsTransform: GRID,
    maxPixels: 1e10
  });
});

Export.table.toDrive({
  collection: districts,
  description: 'districts',
  folder: 'flood_factors',
  fileFormat: 'SHP'
});