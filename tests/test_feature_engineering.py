"""Unit tests for the FeatureEngineer.

Validates rolling averages, rolling gradients, cumulative risks, and lead indicator logic.
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.feature_engineering import FeatureEngineer


class TestFeatureEngineer(unittest.TestCase):
    """Test suite for the Feature Engineering Engine."""

    def test_rolling_calculations(self) -> None:
        """Tests rolling averages and gradients under linear sensor changes."""
        fe = FeatureEngineer(windows=[5, 15, 30])
        
        # Feed 10 steps of a rising pressure sensor
        # Value starts at 2.0 and rises by 0.1 every step (2.0, 2.1, 2.2, ..., 2.9)
        for i in range(10):
            raw = {
                "BF_Top_Pressure": 2.0 + 0.1 * i,
                "Safety_Index": 100.0
            }
            res = fe.step(raw)

        # Let's verify results at step 9 (which has value 2.9)
        self.assertIn("BF_Top_Pressure_roll_avg_5", res)
        self.assertIn("BF_Top_Pressure_roll_grad_5", res)
        self.assertIn("BF_Top_Pressure_roll_avg_15", res)
        self.assertIn("BF_Top_Pressure_roll_grad_15", res)

        # At step 9:
        # Last 5 values: [2.5, 2.6, 2.7, 2.8, 2.9] -> average is 2.7
        self.assertAlmostEqual(res["BF_Top_Pressure_roll_avg_5"], 2.7)
        # Gradient over last 5 steps: (2.9 - 2.5) / 5 = 0.08
        self.assertAlmostEqual(res["BF_Top_Pressure_roll_grad_5"], 0.08)

        # Buffer length should be capped at max window size (30)
        self.assertLessEqual(len(fe.history), 30)

    def test_cumulative_risk(self) -> None:
        """Checks that cumulative risk counts compromised safety index minutes correctly."""
        fe = FeatureEngineer(windows=[5, 15])
        
        # Feed 3 safe steps (Safety Index = 100)
        for _ in range(3):
            fe.step({"BF_Top_Pressure": 2.0, "Safety_Index": 100.0})
            
        # Feed 2 compromised steps (Safety Index = 70)
        for _ in range(2):
            res = fe.step({"BF_Top_Pressure": 2.0, "Safety_Index": 70.0})

        # In the last 5 steps, 2 steps had safety index < 80
        self.assertEqual(res["Cumulative_Risk_5"], 2)

    def test_lead_indicator(self) -> None:
        """Verifies that the Safety Lead Indicator triggers when safety index decays rapidly."""
        fe = FeatureEngineer(windows=[5])
        
        # Step 0 to 4: safety stable at 100
        for _ in range(4):
            fe.step({"BF_Top_Pressure": 2.0, "Safety_Index": 100.0})
            
        # Step 5: safety drops suddenly to 90
        res = fe.step({"BF_Top_Pressure": 2.0, "Safety_Index": 90.0})
        
        # Safety decayed by 10 points in 5 steps (rapid decay), indicator should trigger
        self.assertEqual(res["Safety_Lead_Indicator"], 1)


if __name__ == "__main__":
    unittest.main()
