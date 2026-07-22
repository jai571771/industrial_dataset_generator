"""Unit tests for the RuleEngine.

Validates safety rules parsing, condition matching, and safety index decay calculation.
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from config.config import config
from src.loader import ConfigLoader
from src.rule_engine import RuleEngine


class TestRuleEngine(unittest.TestCase):
    """Test suite for the Safety Rule Engine."""

    @classmethod
    def setUpClass(cls) -> None:
        """Loads configuration and initializes rule engine."""
        config.paths.create_directories()
        cls.loader = ConfigLoader(config.paths.EXCEL_FILE)
        cls.loader.load_all()
        cls.rule_eng = RuleEngine(cls.loader)

    def test_condition_evaluation_context(self) -> None:
        """Tests context flag condition matching."""
        # Setup dummy contexts and sensors
        contexts = {
            "Maintenance Active": True,
            "Night Shift": True,
            "PPE Compliance": True,
            "Worker Present": True,
            "Gas Test Not Completed": False
        }
        sensors = {"BF_Top_Pressure": 2.1}
        
        # Test basic flag checks
        self.assertTrue(self.rule_eng._evaluate_condition("Maintenance Active = TRUE", sensors, contexts))
        self.assertFalse(self.rule_eng._evaluate_condition("PPE Compliance = FALSE", sensors, contexts))
        
        # Test composite flag checks
        self.assertTrue(self.rule_eng._evaluate_condition("Night Shift + Maintenance Active", sensors, contexts))
        self.assertFalse(self.rule_eng._evaluate_condition("Worker Present + Gas Test Not Completed", sensors, contexts))

    def test_condition_evaluation_sensors(self) -> None:
        """Tests sensor value thresholds and trends parsing."""
        contexts = {"Maintenance Active": False}
        
        # Test threshold matching
        # Under normal PS001, BF_Top_Pressure normal max is 2.2
        sensors_high = {"BF_Top_Pressure": 2.5}
        sensors_normal = {"BF_Top_Pressure": 2.1}

        self.assertTrue(self.rule_eng._evaluate_condition("Top Pressure High", sensors_high, contexts))
        self.assertFalse(self.rule_eng._evaluate_condition("Top Pressure High", sensors_normal, contexts))

        # Test trend matching (Rate of change check)
        # Establish base readings in rule engine
        self.rule_eng.previous_sensors = {"BF_Top_Pressure": 2.1}
        
        # Step where Top Pressure is increasing
        sensors_inc = {"BF_Top_Pressure": 2.3}
        self.assertTrue(self.rule_eng._evaluate_condition("Top Pressure Increasing", sensors_inc, contexts))

        # Step where Top Pressure is decreasing
        self.rule_eng.previous_sensors = {"BF_Top_Pressure": 2.3}
        sensors_dec = {"BF_Top_Pressure": 2.1}
        self.assertTrue(self.rule_eng._evaluate_condition("Top Pressure Decreasing", sensors_dec, contexts))

    def test_safety_index_decay(self) -> None:
        """Verifies that the Safety Index decays correctly when rules trigger."""
        contexts = {
            "Maintenance Active": True,
            "Hot Work Permit": True,
            "Worker Present": True,
            "Worker Nearby": True,
            "Worker In Hazard Zone": True,
            "Worker Detected": True,
            "Hazard Zone Occupied": True,
            "Night Shift": False,
            "Permit Not Available": False,
            "Gas Test Not Completed": False,
            "PPE Compliance": True,
            "Furnace Running": True,
            "Oven Operating": True,
            "Quenching Active": False,
            "Pushing Operation": False,
        }

        # Simulate stable normal sensor values
        sensors_normal = {
            "BF_Top_Pressure": 2.1,
            "BF_Top_Temp": 150.0,
            "BF_CO": 10.0,
            "BF_H2": 5.0,
            "BF_Coal_Pressure": 4.0,
            "CO_CO": 10.0,
            "CO_CH4": 2.0,
        }

        # Step 1: Normal stable should trigger no rules, Safety Index = 100
        res1 = self.rule_eng.evaluate(sensors_normal, contexts)
        self.assertEqual(res1["Safety_Index"], 100.0)

        # Step 2: Trigger Rule R003 (Hot Work Near Gas Leak)
        # Conditions: R003 has "BF_CO Increasing" | "BF_H2 Increasing" | "Hot Work Permit = TRUE"
        # We simulate increasing BF_CO and BF_H2
        self.rule_eng.previous_sensors = sensors_normal.copy()
        sensors_leak = sensors_normal.copy()
        sensors_leak["BF_CO"] = 25.0
        sensors_leak["BF_H2"] = 12.0

        res2 = self.rule_eng.evaluate(sensors_leak, contexts)
        
        # Verify Rule R003 triggered
        self.assertEqual(res2["triggered_rules"]["Rule_R003"], 1)
        # Verify safety index decreased (R003 is Critical, deducts 25 points)
        self.assertEqual(res2["Safety_Index"], 75.0)


if __name__ == "__main__":
    unittest.main()
