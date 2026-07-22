"""Safety & Engineering Validator module for the Synthetic Industrial Data Generation Engine.

This module validates generated time-series data against safety logic rules, physical
boundaries, operational context invariants, and temporal rate-of-change continuity.
"""

from typing import Dict, List, Any, Optional
import pandas as pd
from src.utils import logger


class DatasetValidator:
    """Enforces physical, logical, and temporal invariants on simulated datasets."""

    def __init__(self) -> None:
        """Initializes the DatasetValidator."""
        pass

    def validate_row(self, current: Dict[str, Any], previous: Optional[Dict[str, Any]] = None) -> List[str]:
        """Validates a single generated data row against engineering invariants.

        Args:
            current: Dictionary containing current step values.
            previous: Optional dictionary containing previous step values.

        Returns:
            A list of error message strings describing any invariant violations.
        """
        errors: List[str] = []

        # 1. Safety Index Invariant
        safety_index = current.get("Safety_Index", 100.0)
        triggered_rules = [k for k, v in current.items() if k.startswith("Rule_") and v == 1]
        
        if len(triggered_rules) > 0 and safety_index >= 100.0:
            errors.append(f"Safety Index is {safety_index} but active rules are present: {triggered_rules}")

        # 2. Physical Boundaries Invariants
        # Flows, concentrations, and pressures must not be negative
        for k, v in current.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                k_lower = k.lower()
                # Negative values checks (excluding gradients which can be negative)
                if "grad" not in k_lower and any(term in k_lower for term in ["co", "h2", "ch4", "nh3", "voc", "flow", "pressure", "vibration", "current"]):
                    if v < 0.0:
                        errors.append(f"Physical sensor '{k}' has negative value: {v}")
                
                # Check ambient temperature bounds
                if k == "Ambient_Temp" and (v < 5.0 or v > 45.0):
                    errors.append(f"Ambient temperature out of bounds: {v}°C")

        # 3. Operational Context Invariants
        maint_active = current.get("Maintenance_Active", False)
        permit = current.get("Permit_Type", "None")
        workers = current.get("Worker_Count", 0)

        # Workers must be present if maintenance is active
        if maint_active and workers <= 0:
            errors.append(f"Maintenance is active but Worker_Count is 0")
        
        # Permit shouldn't be high hazard if no maintenance is active (general permits are ok)
        if permit in ["Hot Work", "Confined Space"] and not maint_active:
            errors.append(f"Permit type is '{permit}' but Maintenance_Active is False")

        # 4. Temporal Rate-of-Change Invariants
        if previous:
            bf_state = current.get("BF_State_ID", "")
            co_state = current.get("CO_State_ID", "")
            prev_bf_state = previous.get("BF_State_ID", "")
            prev_co_state = previous.get("CO_State_ID", "")
            
            transient_states = {"PS020", "PS021", "PS022", "PS023"}
            
            for k, v in current.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool) and k in previous:
                    prev_v = previous[k]
                    if isinstance(prev_v, (int, float)) and not isinstance(prev_v, bool):
                        if pd.notna(v) and pd.notna(prev_v):
                            delta = abs(v - prev_v)
                            k_lower = k.lower()
                            
                            # Skip derived rolling features and index metrics in rate-of-change validation
                            if any(term in k_lower for term in ["roll", "grad", "avg", "index", "score", "stability", "quality"]):
                                continue
                            
                            # Skip temporal check if a transient state is active now or in the previous step for this process area
                            sensor_area = "BF" if k_lower.startswith("bf_") or "blower" in k_lower or "tuyere" in k_lower else "CO"
                            active_state = bf_state if sensor_area == "BF" else co_state
                            past_state = prev_bf_state if sensor_area == "BF" else prev_co_state
                            if active_state in transient_states or past_state in transient_states:
                                continue
                            
                            # Prevent unrealistic instantaneous spikes in slow-moving physical processes
                            if "temp" in k_lower and delta > 40.0:
                                errors.append(f"Unrealistic temperature change rate on '{k}': {prev_v} -> {v} (delta: {delta})")
                            if "pressure" in k_lower and delta > 2.0:
                                errors.append(f"Unrealistic pressure change rate on '{k}': {prev_v} -> {v} (delta: {delta})")
                            if "flow" in k_lower and delta > 50.0:
                                # Flow loops can change faster, but prevent massive disjoint jumps
                                if prev_v > 0 and delta / prev_v > 5.0:
                                    errors.append(f"Unrealistic flow jump on '{k}': {prev_v} -> {v}")

        return errors

    def validate_dataset(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validates a complete pandas DataFrame dataset.

        Args:
            df: The complete generated DataFrame.

        Returns:
            A summary dictionary containing overall metrics, check statuses, and violation details.
        """
        logger.info("Starting validation of dataset containing %d rows...", len(df))
        
        total_rows = len(df)
        violations_count = 0
        all_errors: List[str] = []

        previous_row: Optional[Dict[str, Any]] = None

        for idx, row in df.iterrows():
            current_row = row.to_dict()
            row_errors = self.validate_row(current_row, previous_row)
            if row_errors:
                violations_count += 1
                for err in row_errors:
                    all_errors.append(f"Row {idx} (timestamp: {current_row.get('Timestamp', 'N/A')}): {err}")
            previous_row = current_row

        success = violations_count == 0
        validity_pct = ((total_rows - violations_count) / total_rows) * 100.0 if total_rows > 0 else 100.0

        summary = {
            "success": success,
            "total_rows_checked": total_rows,
            "violations_count": violations_count,
            "validity_percentage": validity_pct,
            "sample_errors": all_errors[:10],  # Limit output
        }

        if success:
            logger.info("Dataset validation passed! 100%% of rows are compliant.")
        else:
            logger.error(
                "Dataset validation failed. %d/%d rows have violations. Compliance rate: %.2f%%",
                violations_count, total_rows, validity_pct
            )

        return summary
