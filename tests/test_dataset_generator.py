"""Unit tests for the DatasetGenerator.

Validates the full generation cycle, columns presence, and output file persistence.
"""

import sys
import os
import unittest
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from config.config import config
from src.dataset_generator import DatasetGenerator


class TestDatasetGenerator(unittest.TestCase):
    """Test suite for the overall Dataset Generator orchestrator."""

    def test_full_generation_loop(self) -> None:
        """Runs the simulator for 100 steps and validates output features."""
        # Initialize generator
        generator = DatasetGenerator(seed=101)
        
        # Override output file target for test isolation to avoid overwriting production data
        test_file = generator.output_dir / "test_industrial_safety_dataset.csv"
        generator.output_file = test_file

        # Generate a small 100-step time-series
        df = generator.generate(total_minutes=100)

        # 1. Assert shape and type
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 100)

        # 2. Check presence of essential key columns
        self.assertIn("Timestamp", df.columns)
        self.assertIn("BF_State_ID", df.columns)
        self.assertIn("CO_State_ID", df.columns)
        self.assertIn("Safety_Index", df.columns)
        self.assertIn("Shift_Type", df.columns)
        self.assertIn("Worker_Count", df.columns)
        
        # Verify safety rules are present (Rule_R001 to Rule_R020)
        self.assertIn("Rule_R001", df.columns)
        self.assertIn("Rule_R020", df.columns)

        # Check rolling feature calculations exist
        self.assertIn("BF_Top_Pressure_roll_avg_5", df.columns)
        self.assertIn("BF_Top_Pressure_roll_grad_5", df.columns)
        self.assertIn("Cumulative_Risk_5", df.columns)
        self.assertIn("Safety_Lead_Indicator", df.columns)

        # 3. Check file is persisted
        self.assertTrue(test_file.exists())
        self.assertGreater(test_file.stat().st_size, 0)

        # Clean up test file
        try:
            os.remove(test_file)
        except OSError:
            pass


if __name__ == "__main__":
    unittest.main()
