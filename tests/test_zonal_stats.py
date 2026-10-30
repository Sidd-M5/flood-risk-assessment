"""
test_zonal_stats.py - Unit tests for area calculation and zonal statistics.
"""

import unittest
import numpy as np
import shapely.geometry
from pathlib import Path
import tempfile
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))
from src.analysis.zonal_stats import (
    pixel_area_km2_at_lat,
    compute_polygon_area_km2,
    compute_zonal_report,
    generate_report_pdf,
)


class TestZonalStats(unittest.TestCase):
    
    def test_pixel_area_latitude_correction(self):
        """
        Verify that pixel area scales with cosine of latitude.
        At equator (0 deg), cos(0) = 1.0.
        At 60 deg, cos(60) = 0.5 (area should be ~half of equator).
        At Lakhimpur (~27.3 deg N), cos(27.3) ~ 0.8886.
        """
        area_eq = pixel_area_km2_at_lat(0.0, pixel_deg=0.0003)
        area_60 = pixel_area_km2_at_lat(60.0, pixel_deg=0.0003)
        area_assam = pixel_area_km2_at_lat(27.3, pixel_deg=0.0003)
        
        self.assertAlmostEqual(area_60 / area_eq, 0.5, places=2)
        self.assertAlmostEqual(area_assam / area_eq, np.cos(np.radians(27.3)), places=4)
        
        # Verify 1 pixel area in Assam: ~33.34m x ~29.69m = ~990 m^2 = ~0.00099 km^2
        self.assertGreater(area_assam, 0.00095)
        self.assertLess(area_assam, 0.00105)
        
    def test_polygon_area_calculation(self):
        """
        Verify polygon area calculation for a 0.03 x 0.03 deg test box (100 x 100 pixels).
        Expected area = 10,000 * pixel_area_assam.
        """
        min_lon, min_lat = 94.2, 27.2
        max_lon, max_lat = 94.23, 27.23
        poly_geom = {
            "type": "Polygon",
            "coordinates": [[
                [min_lon, min_lat],
                [max_lon, min_lat],
                [max_lon, max_lat],
                [min_lon, max_lat],
                [min_lon, min_lat]
            ]]
        }
        computed_area = compute_polygon_area_km2(poly_geom, pixel_deg=0.0003)
        
        expected_px_area = pixel_area_km2_at_lat(27.215, pixel_deg=0.0003)
        expected_total = 10000.0 * expected_px_area
        self.assertAlmostEqual(computed_area, expected_total, delta=0.05)
        
    def test_zonal_report_and_pdf(self):
        """
        Test compute_zonal_report and PDF generation on a small sample box in Lakhimpur.
        """
        test_geom = {
            "type": "Polygon",
            "coordinates": [[
                [94.20, 27.20],
                [94.25, 27.20],
                [94.25, 27.25],
                [94.20, 27.25],
                [94.20, 27.20]
            ]]
        }
        report = compute_zonal_report(test_geom, sample_limit=200)
        
        self.assertNotIn("error", report)
        self.assertIn("area_km2", report)
        self.assertGreater(report["area_km2"], 0)
        self.assertEqual(len(report["class_distribution"]), 5)
        self.assertIn("top_drivers", report)
        self.assertIn("factor_comparison", report)
        
        # Test PDF generation
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            
        try:
            built_path = generate_report_pdf(report, tmp_path)
            self.assertTrue(built_path.exists())
            self.assertGreater(built_path.stat().st_size, 5000)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


if __name__ == "__main__":
    unittest.main()
