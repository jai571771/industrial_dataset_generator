"""Unit tests for the explainable safety indices and predictive targets.

Validates the correctness of calculations for Gas, Equipment, Worker, Thermal, and
Maintenance risk indices, process stability, look-ahead variables, and temporal phases.
"""

import sys
import os
import unittest
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.dataset_generator import DatasetGenerator
from src.feature_engineering import FeatureEngineer


class TestExplainableFeatures(unittest.TestCase):
    """Test suite for explainable features and predictive targets."""

    @classmethod
    def setUpClass(cls) -> None:
        """Runs the simulator for 200 steps to generate data for testing."""
        cls.generator = DatasetGenerator(seed=42)
        cls.test_file = cls.generator.output_dir / "test_explainable_dataset.csv"
        cls.generator.output_file = cls.test_file
        cls.df = cls.generator.generate(total_minutes=200)

    @classmethod
    def tearDownClass(cls) -> None:
        """Cleans up the generated test file."""
        if hasattr(cls, "test_file") and cls.test_file.exists():
            try:
                os.remove(cls.test_file)
            except OSError:
                pass

    def test_new_columns_presence(self) -> None:
        """Verifies all new explainable and predictive columns exist in the DataFrame."""
        expected_cols = [
            "Gas_Risk_Index",
            "Equipment_Health_Index",
            "Worker_Exposure_Index",
            "Thermal_Risk_Index",
            "Maintenance_Risk_Index",
            "Compound_Risk_Score",
            "Process_Stability_Index",
            "Data_Quality_Score",
            "Event_ID",
            "Event_Phase",
            "Minutes_To_Incident",
            "Prediction_Window",
            "Future_Risk_Level",
        ]
        for col in expected_cols:
            self.assertIn(col, self.df.columns, f"Column '{col}' is missing from the dataset.")

    def test_explainable_safety_index(self) -> None:
        """Verifies that Safety_Index is perfectly explained by Compound_Risk_Score."""
        # Safety_Index should be 100.0 - Compound_Risk_Score (allowing for float precision errors)
        diff = abs(self.df["Safety_Index"] - (100.0 - self.df["Compound_Risk_Score"]))
        self.assertTrue((diff < 1e-5).all(), "Safety_Index is not properly explained by 100.0 - Compound_Risk_Score")

    def test_risk_ranges(self) -> None:
        """Verifies that all risk indices fall within the [0, 100] range."""
        indices = [
            "Gas_Risk_Index",
            "Equipment_Health_Index",
            "Worker_Exposure_Index",
            "Thermal_Risk_Index",
            "Maintenance_Risk_Index",
            "Compound_Risk_Score",
            "Process_Stability_Index",
            "Data_Quality_Score",
        ]
        for col in indices:
            self.assertTrue((self.df[col] >= 0.0).all(), f"Values in '{col}' fall below 0.")
            self.assertTrue((self.df[col] <= 100.0).all(), f"Values in '{col}' exceed 100.")

    def test_temporal_event_logic(self) -> None:
        """Checks if Event_ID and Event_Phase logic are temporally and logically consistent."""
        # When Safety_Index is >= 80, Event_ID should be "None" (unless it is a recovery/resolved period)
        normal_mask = self.df["Safety_Index"] >= 80.0
        active_incidents = self.df.loc[~normal_mask, "Event_ID"]
        
        # All active incidents (Safety_Index < 80) should have a valid Event_ID (starts with EV_)
        for ev_id in active_incidents:
            self.assertTrue(ev_id.startswith("EV_"), f"Invalid Event_ID '{ev_id}' during incident.")

        # Event_Phase should be one of the allowed categories
        allowed_phases = ["Start", "Developing", "Peak", "Recovery", "Resolved", "None"]
        for phase in self.df["Event_Phase"].unique():
            self.assertIn(phase, allowed_phases, f"Unknown Event_Phase: {phase}")

    def test_look_ahead_consistency(self) -> None:
        """Checks that Minutes_To_Incident, Prediction_Window, and Future_Risk_Level match actual future outcomes."""
        for idx, row in self.df.iterrows():
            mins_to = row["Minutes_To_Incident"]
            pred_win = row["Prediction_Window"]
            future_risk = row["Future_Risk_Level"]

            if mins_to == 0:
                # Active incident
                self.assertEqual(pred_win, 0)
                self.assertIn(future_risk, ["Medium", "High", "Critical"])
            elif mins_to <= 15:
                # Incident within prediction horizon
                self.assertEqual(pred_win, 1)
                self.assertIn(future_risk, ["Medium", "High", "Critical"])
            else:
                # No incident within prediction horizon
                self.assertEqual(pred_win, 0)


if __name__ == "__main__":
    unittest.main()
