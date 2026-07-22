"""Unit tests for the ContextEngine.

Validates that operational context features and boolean flags are simulated correctly.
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
from src.context_engine import ContextEngine


class TestContextEngine(unittest.TestCase):
    """Test suite for the Operational Context Engine."""

    @classmethod
    def setUpClass(cls) -> None:
        """Loads configuration and initializes engines."""
        config.paths.create_directories()
        cls.loader = ConfigLoader(config.paths.EXCEL_FILE)
        cls.loader.load_all()
        cls.state_engine = StateEngine(cls.loader, seed=42)

    def test_shift_mapping(self) -> None:
        """Checks that shift cycles progress correctly over a 24-hour period (1440 mins)."""
        context_eng = ContextEngine(self.loader, self.state_engine, seed=42)
        
        # At step = 0 (08:00 local time start offset + 0 min = 08:00), shift should be Morning
        ctx_0 = context_eng.step(0)
        self.assertEqual(ctx_0["Shift_Type"], "Morning")
        
        # At step = 480 (08:00 + 8 hours = 16:00), shift should be Afternoon
        ctx_480 = context_eng.step(480)
        self.assertEqual(ctx_480["Shift_Type"], "Afternoon")
        
        # At step = 960 (08:00 + 16 hours = 00:00), shift should be Night
        ctx_960 = context_eng.step(960)
        self.assertEqual(ctx_960["Shift_Type"], "Night")

    def test_temperature_diurnal_cycle(self) -> None:
        """Verifies that ambient temperature remains within realistic diurnal bounds (10°C to 40°C)."""
        context_eng = ContextEngine(self.loader, self.state_engine, seed=42)
        
        for step in range(0, 1440, 60):  # Sample every hour
            ctx = context_eng.step(step)
            temp = ctx["Ambient_Temp"]
            self.assertGreaterEqual(temp, 10.0)
            self.assertLessEqual(temp, 40.0)

    def test_rule_flags(self) -> None:
        """Verifies that all required boolean safety flags are present in the output."""
        context_eng = ContextEngine(self.loader, self.state_engine, seed=42)
        ctx = context_eng.step(0)

        required_flags = [
            "Maintenance Active",
            "Hot Work Permit",
            "Worker Present",
            "Worker Nearby",
            "Worker In Hazard Zone",
            "Worker Detected",
            "Hazard Zone Occupied",
            "Night Shift",
            "Permit Not Available",
            "Gas Test Not Completed",
            "PPE Compliance",
            "Furnace Running",
            "Oven Operating",
            "Quenching Active",
            "Pushing Operation"
        ]

        for flag in required_flags:
            self.assertIn(flag, ctx)
            self.assertIsInstance(ctx[flag], bool)


if __name__ == "__main__":
    unittest.main()
