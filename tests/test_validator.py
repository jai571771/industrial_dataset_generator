"""Unit tests for the DatasetValidator.

Validates that data anomalies and invariant violations are correctly caught.
"""

import sys
import unittest
from pathlib import Path
import pandas as pd

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.validator import DatasetValidator


class TestDatasetValidator(unittest.TestCase):
    """Test suite for the Safety & Engineering Validator."""

    def setUp(self) -> None:
        """Initializes the validator."""
        self.validator = DatasetValidator()

        # A standard, fully compliant baseline row
        self.base_row = {
            "Timestamp": "2026-07-13 08:00:00",
            "BF_Top_Pressure": 2.1,
            "BF_Top_Temp": 150.0,
            "Worker_Count": 2,
            "Maintenance_Active": False,
            "Permit_Type": "None",
            "Ambient_Temp": 25.0,
            "Safety_Index": 100.0,
            "Rule_R001": 0,
            "Rule_R002": 0
        }

    def test_compliant_row(self) -> None:
        """Ensures a standard compliant row yields no validation errors."""
        errors = self.validator.validate_row(self.base_row)
        self.assertEqual(len(errors), 0)

    def test_safety_index_invariants(self) -> None:
        """Checks Safety Index and active rule counts consistency."""
        # Case A: Safety Index is 100 but rules triggered
        bad_row_a = self.base_row.copy()
        bad_row_a["Rule_R001"] = 1
        errors_a = self.validator.validate_row(bad_row_a)
        self.assertGreater(len(errors_a), 0)
        self.assertTrue(any("active rules" in err for err in errors_a))

    def test_physical_limits(self) -> None:
        """Checks that negative values and ambient temperature outliers are caught."""
        # Case A: Negative pressure
        bad_row_a = self.base_row.copy()
        bad_row_a["BF_Top_Pressure"] = -0.5
        errors_a = self.validator.validate_row(bad_row_a)
        self.assertGreater(len(errors_a), 0)
        self.assertTrue(any("negative value" in err for err in errors_a))

        # Case B: Extreme ambient temperature
        bad_row_b = self.base_row.copy()
        bad_row_b["Ambient_Temp"] = 55.0
        errors_b = self.validator.validate_row(bad_row_b)
        self.assertGreater(len(errors_b), 0)
        self.assertTrue(any("temperature out of bounds" in err for err in errors_b))

    def test_operational_context_invariants(self) -> None:
        """Validates maintenance states and permit dependencies."""
        # Maintenance active but worker count is 0
        bad_row_a = self.base_row.copy()
        bad_row_a["Maintenance_Active"] = True
        bad_row_a["Worker_Count"] = 0
        errors_a = self.validator.validate_row(bad_row_a)
        self.assertGreater(len(errors_a), 0)
        self.assertTrue(any("Worker_Count is 0" in err for err in errors_a))

        # Hot work permit active but maintenance is not active
        bad_row_b = self.base_row.copy()
        bad_row_b["Permit_Type"] = "Hot Work"
        bad_row_b["Maintenance_Active"] = False
        errors_b = self.validator.validate_row(bad_row_b)
        self.assertGreater(len(errors_b), 0)
        self.assertTrue(any("Maintenance_Active is False" in err for err in errors_b))

    def test_temporal_continuity(self) -> None:
        """Ensures instantaneous value spikes are correctly flagged."""
        prev_row = self.base_row.copy()
        
        # Current row has a temperature jump of +50°C in 1 minute (limit is 40°C)
        curr_row = self.base_row.copy()
        curr_row["BF_Top_Temp"] = 205.0
        
        errors = self.validator.validate_row(curr_row, prev_row)
        self.assertGreater(len(errors), 0)
        self.assertTrue(any("Unrealistic temperature change" in err for err in errors))

    def test_dataset_validation(self) -> None:
        """Tests that validate_dataset returns correct summary counts."""
        row_1 = self.base_row.copy()
        row_2 = self.base_row.copy()
        # Make row 2 bad
        row_2["BF_Top_Pressure"] = -1.0
        
        df = pd.DataFrame([row_1, row_2])
        summary = self.validator.validate_dataset(df)
        
        self.assertFalse(summary["success"])
        self.assertEqual(summary["total_rows_checked"], 2)
        self.assertEqual(summary["violations_count"], 1)


if __name__ == "__main__":
    unittest.main()
