"""Unit tests for the config and loader modules.

This script validates that loader.py parses every sheet of the custom Excel configuration
into typed domain models.
"""

import sys
import unittest
from pathlib import Path

# Add project root to path to ensure modules are discoverable
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from config.config import config
from src.loader import ConfigLoader


class TestConfigLoader(unittest.TestCase):
    """Test suite for Excel data loaders."""

    @classmethod
    def setUpClass(cls) -> None:
        """Configures directories and loads the custom Excel workbook."""
        config.paths.create_directories()
        cls.excel_path = config.paths.EXCEL_FILE
        cls.loader = ConfigLoader(cls.excel_path)
        cls.loader.load_all()

    def test_excel_file_exists(self) -> None:
        """Verifies Excel database was created successfully."""
        self.assertTrue(self.excel_path.exists())
        self.assertTrue(self.excel_path.is_file())

    def test_equipment_loading(self) -> None:
        """Verifies equipment registry is parsed correctly."""
        self.assertGreater(len(self.loader.equipments), 0)
        self.assertIn("BF001", self.loader.equipments)
        self.assertEqual(self.loader.equipments["BF001"].process_area, "Blast Furnace")
        self.assertEqual(self.loader.equipments["BF001"].equipment_name, "Furnace Top System")

    def test_sensor_loading(self) -> None:
        """Verifies sensor tags are parsed correctly."""
        self.assertGreater(len(self.loader.sensors), 0)
        self.assertIn("BF_PT_001", self.loader.sensors)
        sensor = self.loader.sensors["BF_PT_001"]
        self.assertEqual(sensor.equipment_id, "BF001")
        self.assertEqual(sensor.parameter, "Top Pressure")

    def test_rules_loading(self) -> None:
        """Verifies safety rules are parsed correctly."""
        self.assertGreater(len(self.loader.rules), 0)
        rule_ids = [r.rule_id for r in self.loader.rules]
        self.assertIn("R001", rule_ids)
        r001 = [r for r in self.loader.rules if r.rule_id == "R001"][0]
        self.assertEqual(r001.rule_name, "CO Leak During Maintenance")

    def test_states_loading(self) -> None:
        """Verifies plant operating states are parsed correctly."""
        self.assertGreater(len(self.loader.states), 0)
        self.assertIn("PS001", self.loader.states)
        self.assertEqual(self.loader.states["PS001"].plant_state, "Normal Stable Operation")

    def test_operating_profiles_loading(self) -> None:
        """Verifies profiles exist for sensor-state pairs."""
        self.assertGreater(len(self.loader.profiles), 0)
        
        # Check that PS001 has BF_Top_Pressure profile
        profile = self.loader.get_profile("PS001", "BF_Top_Pressure")
        self.assertIsNotNone(profile)
        self.assertEqual(profile.trend, "Stable")
        self.assertEqual(profile.normal_min, 2.0)
        self.assertEqual(profile.normal_max, 2.2)

        # Cross-validate that every single profile matches defined states
        for state_id in self.loader.profiles:
            self.assertIn(state_id, self.loader.states)


if __name__ == "__main__":
    unittest.main()
