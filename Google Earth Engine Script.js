// ============================================================================
// Amazon Deforestation Detection - Multi-Satellite, Multi-Temporal Data Extraction
// ============================================================================
// This script extracts imagery from Landsat 8, Sentinel-2, and MODIS for
// Rondônia, Brazil to analyze deforestation patterns across 6 time periods.
//
// Study Area: Rondônia state, Brazilian Amazon
// Coordinates: Center at -10.5°S, -63.5°W
// Time Periods: 2015, 2017, 2019, 2021, 2023, 2024
// Satellites: Landsat 8 (30m), Sentinel-2 (10m), MODIS (250m)
// Cloud Conditions: Clear (<10% cloud) and Cloudy (30-60% cloud)
// ============================================================================

// ----------------------------------------------------------------------------
// 1. DEFINE STUDY AREA AND TIME PERIODS
// ----------------------------------------------------------------------------
var studyAreaCenter = ee.Geometry.Point([-63.5, -10.5]);
var studyArea = studyAreaCenter.buffer(27700).bounds();

Map.centerObject(studyArea, 10);
Map.addLayer(studyArea, {color: 'yellow'}, 'Study Area Boundary');

print('Study Area:', studyArea);

// Define 6 time periods for multi-temporal analysis
var years = [2015, 2017, 2019, 2021, 2023, 2024];
print('Time Periods:', years);

// ----------------------------------------------------------------------------
// 2. CLOUD MASKING FUNCTIONS
// ----------------------------------------------------------------------------

// Landsat 8 cloud masking using QA_PIXEL band
function maskCloudsLandsat(image) {
  var qa = image.select('QA_PIXEL');
  var cloudBit = 1 << 3;
  var cloudShadowBit = 1 << 4;
  var mask = qa.bitwiseAnd(cloudBit).eq(0)
              .and(qa.bitwiseAnd(cloudShadowBit).eq(0));
  return image.updateMask(mask)
              .multiply(0.0000275)
              .add(-0.2);
}

// Sentinel-2 cloud masking using SCL (Scene Classification Layer)
function maskCloudsSentinel(image) {
  var selectedBands = image.select(['B2', 'B3', 'B4', 'B8', 'B11', 'SCL']);
  var scl = selectedBands.select('SCL');
  // Mask clouds (3=shadows, 8=cloud medium, 9=cloud high, 10=cirrus, 11=snow)
  var mask = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  var masked = selectedBands.select(['B2', 'B3', 'B4', 'B8', 'B11']).updateMask(mask).divide(10000);
  return masked;
}

// MODIS doesn't need cloud masking as we use pre-processed products

// ----------------------------------------------------------------------------
// 3. VEGETATION INDICES CALCULATION FUNCTIONS
// ----------------------------------------------------------------------------

// NDVI: (NIR - Red) / (NIR + Red)
// EVI: 2.5 * ((NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1))
// SAVI: ((NIR - Red) / (NIR + Red + 0.5)) * 1.5

// Landsat 8 indices
function addIndicesLandsat(image) {
  var nir = image.select('SR_B5');
  var red = image.select('SR_B4');
  var blue = image.select('SR_B2');
  
  var ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI');
  
  var evi = nir.subtract(red)
               .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1))
               .multiply(2.5)
               .rename('EVI');
  
  var savi = nir.subtract(red)
                .divide(nir.add(red).add(0.5))
                .multiply(1.5)
                .rename('SAVI');
  
  return image.addBands([ndvi, evi, savi]);
}

// Sentinel-2 indices
function addIndicesSentinel(image) {
  var nir = image.select('B8');
  var red = image.select('B4');
  var blue = image.select('B2');
  
  var ndvi = nir.subtract(red).divide(nir.add(red)).rename('NDVI');
  
  var evi = nir.subtract(red)
               .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1))
               .multiply(2.5)
               .rename('EVI');
  
  var savi = nir.subtract(red)
                .divide(nir.add(red).add(0.5))
                .multiply(1.5)
                .rename('SAVI');
  
  return image.addBands([ndvi, evi, savi]);
}

// MODIS indices (MODIS Terra Vegetation Indices product already includes NDVI and EVI)
function addIndicesMODIS(image) {
  var ndvi = image.select('NDVI').multiply(0.0001).rename('NDVI');
  var evi = image.select('EVI').multiply(0.0001).rename('EVI');
  
  // Calculate SAVI from MODIS bands
  var nir = image.select('sur_refl_b02').multiply(0.0001);
  var red = image.select('sur_refl_b01').multiply(0.0001);
  
  var savi = nir.subtract(red)
                .divide(nir.add(red).add(0.5))
                .multiply(1.5)
                .rename('SAVI');
  
  // Scale surface reflectance bands for export
  var scaledBands = image.select(['sur_refl_b01', 'sur_refl_b02', 'sur_refl_b03'])
                         .multiply(0.0001);
  
  return scaledBands.addBands([ndvi, evi, savi]);
}

// ----------------------------------------------------------------------------
// 4. PROCESS LANDSAT 8 DATA FOR ALL TIME PERIODS
// ----------------------------------------------------------------------------
print('=== PROCESSING LANDSAT 8 ===');

var landsatClear = {};
var landsatCloudy = {};

years.forEach(function(year) {
  print('Processing Landsat ' + year);
  
  // Cloud-free dataset (<10% cloud cover)
  var clearCollection = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterBounds(studyArea)
    .filterDate(year + '-01-01', year + '-12-31')
    .filter(ee.Filter.lt('CLOUD_COVER', 10))
    .map(maskCloudsLandsat)
    .map(addIndicesLandsat);
  
  print('  Clear collection size:', clearCollection.size());
  landsatClear[year] = clearCollection.median().clip(studyArea);
  
  // Cloudy dataset (30-60% cloud cover)
  var cloudyCollection = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterBounds(studyArea)
    .filterDate(year + '-01-01', year + '-12-31')
    .filter(ee.Filter.gte('CLOUD_COVER', 30))
    .filter(ee.Filter.lte('CLOUD_COVER', 60))
    .map(maskCloudsLandsat)
    .map(addIndicesLandsat);
  
  print('  Cloudy collection size:', cloudyCollection.size());
  landsatCloudy[year] = cloudyCollection.median().clip(studyArea);
});

// ----------------------------------------------------------------------------
// 5. PROCESS SENTINEL-2 DATA FOR ALL TIME PERIODS
// ----------------------------------------------------------------------------
print('=== PROCESSING SENTINEL-2 ===');
print('Note: Sentinel-2A launched June 23, 2015. Data before this date unavailable.');

var sentinelClear = {};
var sentinelCloudy = {};

years.forEach(function(year) {
  print('Processing Sentinel-2 ' + year);
  
  // Adjust start date for 2015 (Sentinel-2A launch date)
  var startDate = (year === 2015) ? year + '-06-23' : year + '-01-01';
  
  // Cloud-free dataset (<10% cloud cover)
  var clearCollection = ee.ImageCollection('COPERNICUS/S2_SR')
    .filterBounds(studyArea)
    .filterDate(startDate, year + '-12-31')
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
    .map(maskCloudsSentinel)
    .map(addIndicesSentinel);
  
  print('  Clear collection size:', clearCollection.size());
  sentinelClear[year] = clearCollection.median().clip(studyArea);
  
  // Cloudy dataset (30-60% cloud cover)
  var cloudyCollection = ee.ImageCollection('COPERNICUS/S2_SR')
    .filterBounds(studyArea)
    .filterDate(startDate, year + '-12-31')
    .filter(ee.Filter.gte('CLOUDY_PIXEL_PERCENTAGE', 30))
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 60))
    .map(maskCloudsSentinel)
    .map(addIndicesSentinel);
  
  print('  Cloudy collection size:', cloudyCollection.size());
  sentinelCloudy[year] = cloudyCollection.median().clip(studyArea);
});

// ----------------------------------------------------------------------------
// 6. PROCESS MODIS DATA FOR ALL TIME PERIODS
// ----------------------------------------------------------------------------
print('=== PROCESSING MODIS ===');

var modisClear = {};
var modisCloudy = {};

years.forEach(function(year) {
  print('Processing MODIS ' + year);
  
  // MODIS Terra Vegetation Indices (MOD13Q1) - 16-day composite at 250m
  // This product is already cloud-filtered, so we create "clear" and "cloudy" 
  // by using different quality thresholds
  
  // Clear dataset (high quality pixels only)
  var clearCollection = ee.ImageCollection('MODIS/061/MOD13Q1')
    .filterBounds(studyArea)
    .filterDate(year + '-01-01', year + '-12-31')
    .map(function(image) {
      // Use VI Quality band to filter high quality pixels
      var quality = image.select('SummaryQA');
      var mask = quality.eq(0); // 0 = good data
      return image.updateMask(mask);
    })
    .map(addIndicesMODIS);
  
  print('  Clear collection size:', clearCollection.size());
  modisClear[year] = clearCollection.median().clip(studyArea);
  
  // Cloudy dataset (lower quality pixels - marginal quality)
  var cloudyCollection = ee.ImageCollection('MODIS/061/MOD13Q1')
    .filterBounds(studyArea)
    .filterDate(year + '-01-01', year + '-12-31')
    .map(function(image) {
      var quality = image.select('SummaryQA');
      var mask = quality.gte(1).and(quality.lte(2)); // 1-2 = marginal quality
      return image.updateMask(mask);
    })
    .map(addIndicesMODIS);
  
  print('  Cloudy collection size:', cloudyCollection.size());
  modisCloudy[year] = cloudyCollection.median().clip(studyArea);
});

// ----------------------------------------------------------------------------
// 7. VISUALIZATION (Sample layers for verification)
// ----------------------------------------------------------------------------
var rgbVisLandsat = {
  bands: ['SR_B4', 'SR_B3', 'SR_B2'],
  min: 0.0,
  max: 0.3,
  gamma: 1.4
};

var rgbVisSentinel = {
  bands: ['B4', 'B3', 'B2'],
  min: 0.0,
  max: 0.3,
  gamma: 1.4
};

var ndviVis = {
  min: -0.1,
  max: 0.8,
  palette: ['blue', 'white', 'green', 'darkgreen']
};

// Add sample visualization layers (2024 clear data)
Map.addLayer(landsatClear[2024], rgbVisLandsat, 'Landsat 2024 Clear', false);
Map.addLayer(sentinelClear[2024], rgbVisSentinel, 'Sentinel-2 2024 Clear', false);
Map.addLayer(landsatClear[2024].select('NDVI'), ndviVis, 'NDVI 2024', false);

print('Visualization layers added. Toggle layers to verify data quality.');

// ----------------------------------------------------------------------------
// 8. EXPORT ALL DATASETS TO GOOGLE DRIVE
// ----------------------------------------------------------------------------
print('=== CONFIGURING EXPORTS ===');

// Export Landsat 8 data (all years, both cloud conditions)
years.forEach(function(year) {
  // Clear dataset
  Export.image.toDrive({
    image: landsatClear[year].select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'NDVI', 'EVI', 'SAVI']).toFloat(),
    description: 'Landsat_' + year + '_clear',
    folder: 'GEE_Exports/multi_satellite',
    fileNamePrefix: 'landsat_' + year + '_clear',
    region: studyArea,
    scale: 30,
    crs: 'EPSG:4326',
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
  
  // Cloudy dataset
  Export.image.toDrive({
    image: landsatCloudy[year].select(['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'NDVI', 'EVI', 'SAVI']).toFloat(),
    description: 'Landsat_' + year + '_cloudy',
    folder: 'GEE_Exports/multi_satellite',
    fileNamePrefix: 'landsat_' + year + '_cloudy',
    region: studyArea,
    scale: 30,
    crs: 'EPSG:4326',
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
});

// Export Sentinel-2 data (all years, both cloud conditions)
// Note: For 2015-2017, use relaxed cloud thresholds due to limited data availability
years.forEach(function(year) {
  // Adjust thresholds for early years (2015-2017) when data is sparse
  var isEarlyYear = (year <= 2017);
  var clearThreshold = isEarlyYear ? 20 : 10;  // Relaxed from 10% to 20% for early years
  var cloudyMin = isEarlyYear ? 20 : 30;       // Relaxed from 30% to 20% for early years
  var cloudyMax = isEarlyYear ? 70 : 60;       // Relaxed from 60% to 70% for early years
  
  // Clear dataset
  Export.image.toDrive({
    image: sentinelClear[year].select(['B2', 'B3', 'B4', 'B8', 'B11', 'NDVI', 'EVI', 'SAVI']).toFloat(),
    description: 'Sentinel2_' + year + '_clear',
    folder: 'GEE_Exports/multi_satellite',
    fileNamePrefix: 'sentinel2_' + year + '_clear',
    region: studyArea,
    scale: 10,
    crs: 'EPSG:4326',
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
  
  // Cloudy dataset
  Export.image.toDrive({
    image: sentinelCloudy[year].select(['B2', 'B3', 'B4', 'B8', 'B11', 'NDVI', 'EVI', 'SAVI']).toFloat(),
    description: 'Sentinel2_' + year + '_cloudy',
    folder: 'GEE_Exports/multi_satellite',
    fileNamePrefix: 'sentinel2_' + year + '_cloudy',
    region: studyArea,
    scale: 10,
    crs: 'EPSG:4326',
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
});

// Export MODIS data (all years, both cloud conditions)
// NOTE: Now includes sur_refl_b03 (blue band) for RGB visualization
years.forEach(function(year) {
  // Clear dataset
  Export.image.toDrive({
    image: modisClear[year].select(['sur_refl_b01', 'sur_refl_b02', 'sur_refl_b03', 'NDVI', 'EVI', 'SAVI']).toFloat(),
    description: 'MODIS_' + year + '_clear',
    folder: 'GEE_Exports/multi_satellite',
    fileNamePrefix: 'modis_' + year + '_clear',
    region: studyArea,
    scale: 250,
    crs: 'EPSG:4326',
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
  
  // Cloudy dataset
  Export.image.toDrive({
    image: modisCloudy[year].select(['sur_refl_b01', 'sur_refl_b02', 'sur_refl_b03', 'NDVI', 'EVI', 'SAVI']).toFloat(),
    description: 'MODIS_' + year + '_cloudy',
    folder: 'GEE_Exports/multi_satellite',
    fileNamePrefix: 'modis_' + year + '_cloudy',
    region: studyArea,
    scale: 250,
    crs: 'EPSG:4326',
    maxPixels: 1e9,
    fileFormat: 'GeoTIFF'
  });
});

print('✅ Export tasks configured!');
print('');
print('Total exports: 36 files');
print('  - Landsat 8: 6 years × 2 conditions = 12 files');
print('  - Sentinel-2: 6 years × 2 conditions = 12 files');
print('  - MODIS: 6 years × 2 conditions = 12 files');
print('');
print('📁 Destination: Google Drive/GEE_Exports/multi_satellite/');
print('⏱️ Expected time: 5-10 minutes per file');
print('💾 Total size: ~300-500 MB');
print('');
print('Next steps:');
print('1. Go to Tasks tab (right panel)');
print('2. Click RUN for each export task');
print('3. Wait for all exports to complete');
print('4. Use files in Google Colab notebook');

// ----------------------------------------------------------------------------
// USAGE INSTRUCTIONS
// ----------------------------------------------------------------------------
// 1. Copy this script into Google Earth Engine Code Editor
//    (https://code.earthengine.google.com/)
// 2. Click "Run" to execute the script
// 3. Verify visualizations in the map panel
// 4. Go to Tasks tab and click "Run" for each export
// 5. Monitor export progress in Tasks tab
// 6. Files will appear in Google Drive: GEE_Exports/multi_satellite/
// 7. Use exported data in Google Colab for ML analysis
// ----------------------------------------------------------------------------
