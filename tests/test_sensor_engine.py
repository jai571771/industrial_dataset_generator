"""Unit tests for the SensorEngine.

Validates that sensor initialization, tracking, and scaling behave correctly.
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from config.config import config
from src.loader import ConfigLoader
from src.state_engine import StateEngine
from src.sensor_engine import SensorEngine


class TestSensorEngine(unittest.TestCase):
    """Test suite for the Physical Sensor Engine."""

    @classmethod
    def setUpClass(cls) -> None:
        """Loads configuration and initializes engines."""
        config.paths.create_directories()
        cls.loader = ConfigLoader(config.paths.EXCEL_FILE)
        cls.loader.load_all()
        cls.state_engine = StateEngine(cls.loader, seed=42)

    def test_sensor_initialization(self) -> None:
        """Checks that sensor values are initialized to reasonable midpoints."""
        sensor_eng = SensorEngine(self.loader, self.state_engine, seed=42)
        
        # Ensure all features defined in profiles are present
        self.assertGreater(len(sensor_eng.features), 0)
        self.assertEqual(len(sensor_eng.current_values), len(sensor_eng.features))

        # Check a specific feature (e.g. BF_Top_Pressure)
        self.assertIn("BF_Top_Pressure", sensor_eng.current_values)
        val = sensor_eng.current_values["BF_Top_Pressure"]
        
        # Default for PS001 is [2.0, 2.2]
        self.assertGreaterEqual(val, 1.9)
        self.assertLessEqual(val, 2.3)

    def test_sensor_stepping(self) -> None:
        """Simulates 10 steps to verify values update smoothly and remain non-negative."""
        sensor_eng = SensorEngine(self.loader, self.state_engine, seed=42)
        
        for _ in range(10):
            self.state_engine.step()
            readings = sensor_eng.step()
            
            # Verify all readings exist and are float numbers
            for key, val in readings.items():
                self.assertIsInstance(val, float)
                # Enforce physical limit (e.g. gas concentration cannot be negative)
                if any(x in key.lower() for x in ["co", "h2", "ch4", "flow", "pressure"]):
                    self.assertGreaterEqual(val, 0.0)


if __name__ == "__main__":
    unittest.main()
