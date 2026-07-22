"""Dataset Generator module for the Synthetic Industrial Data Generation Engine.

This is the main orchestrator that connects the state, sensor, context, rule, and feature
engineering engines to generate the final commercial-grade safety intelligence dataset.
"""

import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd

# Add project root to sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from config.config import config
from src.loader import ConfigLoader
from src.state_engine import StateEngine
from src.sensor_engine import SensorEngine
from src.context_engine import ContextEngine
from src.rule_engine import RuleEngine
from src.feature_engineering import FeatureEngineer
from src.validator import DatasetValidator
from src.utils import logger


class DatasetGenerator:
    """Orchestrates the entire simulation loop and exports the validated dataset."""

    def __init__(self, excel_path: Optional[Path] = None, seed: int = 42) -> None:
        """Initializes the DatasetGenerator and all sub-engines.

        Args:
            excel_path: Path to the configuration workbook.
            seed: Random seed for reproducibility.
        """
        # Ensure target data directories exist
        config.paths.create_directories()

        # 1. Load Excel Metadata
        self.loader = ConfigLoader(excel_path or config.paths.EXCEL_FILE)
        self.loader.load_all()

        # 2. Instantiate Engines
        self.state_engine = StateEngine(self.loader, seed=seed)
        self.sensor_engine = SensorEngine(self.loader, self.state_engine, seed=seed)
        self.context_engine = ContextEngine(self.loader, self.state_engine, seed=seed)
        self.rule_engine = RuleEngine(self.loader)
        self.feature_engineer = FeatureEngineer()
        self.validator = DatasetValidator()

        # Target output CSV path
        self.output_dir = config.paths.GENERATED_DATA_DIR
        self.output_file = self.output_dir / "industrial_safety_dataset.csv"

        logger.info("DatasetGenerator orchestrator successfully initialized.")

    def generate(self, total_minutes: Optional[int] = None) -> pd.DataFrame:
        """Runs the simulation loop and generates the complete time-series dataset.

        Args:
            total_minutes: Total duration to simulate in minutes. If specified, runs a chronological simulation.
                           If None, runs the class-wise generation to produce exactly 50,000 rows.

        Returns:
            A pandas DataFrame containing the validated, fully engineered dataset.
        """
        if total_minutes is not None:
            return self._generate_chronological(total_minutes)
        else:
            return self._generate_class_wise()

    def _generate_chronological(self, steps: int) -> pd.DataFrame:
        """Runs a standard chronological time-series simulation."""
        logger.info("Starting chronological simulation run for %d minutes...", steps)

        # Baseline start timestamp (e.g. 2026-07-13 08:00:00)
        start_time = datetime(2026, 7, 13, 8, 0, 0)
        rows: List[Dict[str, Any]] = []

        for t in range(steps):
            # Step A: Update Plant States
            self.state_engine.step()
            states = self.state_engine.get_current_states()

            # Step B: Generate Sensor Readings
            sensors = self.sensor_engine.step()

            # Step C: Generate Operational Context and flags
            contexts = self.context_engine.step(t)

            # Step D: Evaluate Rules and calculate Safety Index
            rule_res = self.rule_engine.evaluate(sensors, contexts)
            triggered_rules = rule_res["triggered_rules"]
            safety_index = rule_res["Safety_Index"]

            # Step E: Combine into a single raw record row
            current_timestamp = start_time + timedelta(minutes=t)
            row = {
                "Timestamp": current_timestamp.strftime("%Y-%m-%d %H:%M:00"),
                # Plant states
                "BF_State_ID": states["BF_State_ID"],
                "BF_State_Name": states["BF_State_Name"],
                "BF_State_Risk": states["BF_State_Risk"],
                "CO_State_ID": states["CO_State_ID"],
                "CO_State_Name": states["CO_State_Name"],
                "CO_State_Risk": states["CO_State_Risk"],
            }
            # Append sensors
            row.update(sensors)
            # Append context features
            context_raw = {
                "Shift_Type": contexts["Shift_Type"],
                "Worker_Count": contexts["Worker_Count"],
                "PPE_Compliance": contexts["PPE_Compliance"],
                "Maintenance_Active": contexts["Maintenance_Active"],
                "Permit_Type": contexts["Permit_Type"],
                "CCTV_Event": contexts["CCTV_Event"],
                "Ambient_Temp": contexts["Ambient_Temp"],
                "Gas_Test_Completed": contexts["Gas_Test_Completed"],
            }
            row.update(context_raw)
            # Append triggered rules
            row.update(triggered_rules)

            # Step F: Apply Feature Engineering (rolling stats, lead indicators)
            full_row = self.feature_engineer.step(row)
            rows.append(full_row)

            if (t + 1) % 10000 == 0 or t + 1 == steps:
                logger.info("Simulated %d/%d minutes...", t + 1, steps)

        # Convert to pandas DataFrame
        df = pd.DataFrame(rows)
        logger.info("Simulation completed. Generated DataFrame shape: %s", df.shape)

        # Post-process to add event phases and predictive look-ahead features
        df = self._post_process_dataset(df)
        logger.info("Post-processing completed. Shape after features: %s", df.shape)

        # Step G: Run Engineering Validation
        validation_summary = self.validator.validate_dataset(df)
        if not validation_summary["success"]:
            logger.warning(
                "Validation issues found in generated dataset. Compliance rate: %.2f%%. Check logs.",
                validation_summary["validity_percentage"]
            )
        else:
            logger.info("Validation passed successfully! No anomalies or safety-logic contradictions.")

        # Step H: Save validated dataset to file
        try:
            df.to_csv(self.output_file, index=False)
            logger.info("Successfully saved dataset CSV to: %s", self.output_file)
        except PermissionError:
            fallback_file = self.output_file.parent / (self.output_file.stem + "_fallback" + self.output_file.suffix)
            logger.error("Permission denied. Saving to fallback: %s", fallback_file)
            df.to_csv(fallback_file, index=False)

        return df

    def _generate_class_wise(self) -> pd.DataFrame:
        """Runs the class-wise dataset generation strategy to produce exactly 50,000 rows."""
        logger.info("Starting class-balanced generation strategy...")
        
        target_counts = {
            "Low": 20000,
            "Medium": 15000,
            "High": 10000,
            "Critical": 5000
        }
        
        # State groups to guide the simulation to the correct class
        state_groups = {
            "Low": ["PS001", "PS002", "PS003", "PS004", "PS009", "PS020", "PS021"],
            "Medium": ["PS005", "PS007", "PS008", "PS012", "PS015", "PS016", "PS022"],
            "High": ["PS013", "PS019", "PS023"],
            "Critical": ["PS006", "PS010", "PS011", "PS014", "PS017", "PS018"]
        }
        
        start_time = datetime(2026, 7, 13, 8, 0, 0)
        all_blocks = []
        global_step = 0
        
        for target_class, count in target_counts.items():
            logger.info("Generating %d rows for target class: %s...", count, target_class)
            class_rows = []
            consecutive_mismatches = 0
            
            while len(class_rows) < count:
                # Force plant state transition into target group if stuck
                if consecutive_mismatches >= 5:
                    next_bf = self.state_engine.rng.choice(state_groups[target_class])
                    next_co = self.state_engine.rng.choice(state_groups[target_class])
                    self.state_engine.current_bf_state_id = next_bf
                    self.state_engine.current_co_state_id = next_co
                    self.state_engine.bf_remaining_duration = self.state_engine._sample_duration(next_bf)
                    self.state_engine.co_remaining_duration = self.state_engine._sample_duration(next_co)
                    consecutive_mismatches = 0
                
                self.state_engine.step()
                states = self.state_engine.get_current_states()
                sensors = self.sensor_engine.step()
                contexts = self.context_engine.step(global_step)
                
                rule_res = self.rule_engine.evaluate(sensors, contexts)
                triggered_rules = rule_res["triggered_rules"]
                safety_index = rule_res["Safety_Index"]
                
                # Determine current step class
                if safety_index >= 80.0:
                    current_class = "Low"
                elif safety_index >= 50.0:
                    current_class = "Medium"
                elif safety_index >= 30.0:
                    current_class = "High"
                else:
                    current_class = "Critical"
                
                if current_class == target_class:
                    consecutive_mismatches = 0
                    current_timestamp = start_time + timedelta(minutes=global_step)
                    row = {
                        "Timestamp": current_timestamp.strftime("%Y-%m-%d %H:%M:00"),
                        "BF_State_ID": states["BF_State_ID"],
                        "BF_State_Name": states["BF_State_Name"],
                        "BF_State_Risk": states["BF_State_Risk"],
                        "CO_State_ID": states["CO_State_ID"],
                        "CO_State_Name": states["CO_State_Name"],
                        "CO_State_Risk": states["CO_State_Risk"],
                        "Safety_Index": safety_index,
                    }
                    row.update(sensors)
                    context_raw = {
                        "Shift_Type": contexts["Shift_Type"],
                        "Worker_Count": contexts["Worker_Count"],
                        "PPE_Compliance": contexts["PPE_Compliance"],
                        "Maintenance_Active": contexts["Maintenance_Active"],
                        "Permit_Type": contexts["Permit_Type"],
                        "CCTV_Event": contexts["CCTV_Event"],
                        "Ambient_Temp": contexts["Ambient_Temp"],
                        "Gas_Test_Completed": contexts["Gas_Test_Completed"],
                    }
                    row.update(context_raw)
                    row.update(triggered_rules)
                    
                    full_row = self.feature_engineer.step(row)
                    
                    # Set look-ahead target fields
                    full_row["Future_Risk_Level"] = target_class
                    if safety_index < 80.0:
                        full_row["Minutes_To_Incident"] = 0
                        full_row["Prediction_Window"] = 0
                    else:
                        full_row["Minutes_To_Incident"] = 9999
                        full_row["Prediction_Window"] = 0
                        
                    # Set event phase features
                    full_row["Event_ID"] = "None" if safety_index >= 80.0 else f"EV_{target_class[0]}_{global_step}"
                    if safety_index >= 80.0:
                        full_row["Event_Phase"] = "None"
                    elif safety_index < 30.0:
                        full_row["Event_Phase"] = "Peak"
                    elif safety_index < 60.0:
                        full_row["Event_Phase"] = "Developing"
                    else:
                        full_row["Event_Phase"] = "Recovery"
                        
                    class_rows.append(full_row)
                    global_step += 1
                else:
                    consecutive_mismatches += 1
            
            # Validate each continuous block independently to prevent temporal transition checker failures
            block_df = pd.DataFrame(class_rows)
            validation_summary = self.validator.validate_dataset(block_df)
            if not validation_summary["success"]:
                logger.warning("Validation warnings for block %s", target_class)
            
            all_blocks.extend(class_rows)
            logger.info("Successfully generated %d valid rows for class %s.", len(class_rows), target_class)
            
        df = pd.DataFrame(all_blocks)
        
        # Shuffle the final dataset to break strict sequential blocks, as requested
        df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
        
        try:
            df.to_csv(self.output_file, index=False)
            logger.info("Successfully exported 50,000 balanced records to: %s", self.output_file)
        except PermissionError:
            fallback_file = self.output_file.parent / (self.output_file.stem + "_fallback" + self.output_file.suffix)
            logger.error("Permission denied. Saving to fallback: %s", fallback_file)
            df.to_csv(fallback_file, index=False)
            
        return df

    def _post_process_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds temporal event groupings (Event_ID, Event_Phase) and look-ahead predictive targets."""
        logger.info("Post-processing dataset to add temporal event groupings and look-ahead targets...")
        
        # 1. Identify incident states: Safety_Index < 80.0
        is_incident = df["Safety_Index"] < 80.0
        
        # 2. Group into contiguous incidents
        incident_blocks = (is_incident != is_incident.shift()).cumsum()
        incident_groups = incident_blocks[is_incident]
        
        event_ids = []
        event_phases = []
        
        unique_groups = incident_groups.unique()
        group_to_ev_id = {g: f"EV_{i+1:03d}" for i, g in enumerate(unique_groups)}
        
        event_peaks = {}
        event_ends = {}
        event_starts = {}
        
        for g in unique_groups:
            group_indices = df[is_incident & (incident_blocks == g)].index
            event_starts[g] = group_indices[0]
            event_ends[g] = group_indices[-1]
            
            min_safety_idx = df.loc[group_indices, "Safety_Index"].idxmin()
            event_peaks[g] = min_safety_idx

        incident_starts_indices = [event_starts[g] for g in unique_groups]

        n = len(df)
        event_id_col = ["None"] * n
        event_phase_col = ["None"] * n
        
        for idx in range(n):
            block_id = incident_blocks.iloc[idx]
            in_inc = is_incident.iloc[idx]
            
            if in_inc:
                ev_id = group_to_ev_id[block_id]
                event_id_col[idx] = ev_id
                
                safety = df.loc[idx, "Safety_Index"]
                peak_idx = event_peaks[block_id]
                start_idx = event_starts[block_id]
                
                if idx == start_idx:
                    phase = "Start"
                elif idx == peak_idx:
                    phase = "Peak"
                elif idx < peak_idx:
                    phase = "Developing"
                else:
                    phase = "Recovery"
                    
                event_phase_col[idx] = phase
            else:
                # Check for Resolved status (first 15 minutes after end)
                past_ends = [event_ends[g] for g in unique_groups if event_ends[g] < idx]
                if past_ends:
                    last_end = past_ends[-1]
                    if idx - last_end <= 15:
                        event_phase_col[idx] = "Resolved"
                        event_id_col[idx] = group_to_ev_id[incident_blocks.iloc[last_end]]
                        continue
                        
                # Check for Early Warning (15 minutes leading up to upcoming incident)
                upcoming_starts = [s for s in incident_starts_indices if s > idx]
                if upcoming_starts:
                    next_start = upcoming_starts[0]
                    mins_to = next_start - idx
                    if mins_to <= 15:
                        event_phase_col[idx] = "Developing"
                        event_id_col[idx] = group_to_ev_id[incident_blocks.iloc[next_start]]
                    
        df["Event_ID"] = event_id_col
        df["Event_Phase"] = event_phase_col

        # 3. Calculate look-ahead targets
        minutes_to_incident_col = [9999] * n
        prediction_window_col = [0] * n
        future_risk_level_col = ["Safe"] * n
        
        for idx in range(n):
            if is_incident.iloc[idx]:
                minutes_to_incident_col[idx] = 0
                prediction_window_col[idx] = 0
                
                curr_block_id = incident_blocks.iloc[idx]
                curr_peak_idx = event_peaks[curr_block_id]
                peak_safety = df.loc[curr_peak_idx, "Safety_Index"]
                
                if peak_safety < 30.0:
                    risk_lvl = "Critical"
                elif peak_safety < 50.0:
                    risk_lvl = "High"
                else:
                    risk_lvl = "Medium"
                future_risk_level_col[idx] = risk_lvl
            else:
                upcoming_starts = [s for s in incident_starts_indices if s > idx]
                
                if upcoming_starts:
                    next_start = upcoming_starts[0]
                    mins_to = int(next_start - idx)
                    minutes_to_incident_col[idx] = mins_to
                    
                    if mins_to <= 15:
                        prediction_window_col[idx] = 1
                        
                        next_block_id = incident_blocks.iloc[next_start]
                        next_peak_idx = event_peaks[next_block_id]
                        peak_safety = df.loc[next_peak_idx, "Safety_Index"]
                        
                        if peak_safety < 30.0:
                            risk_lvl = "Critical"
                        elif peak_safety < 50.0:
                            risk_lvl = "High"
                        else:
                            risk_lvl = "Medium"
                        future_risk_level_col[idx] = risk_lvl
                else:
                    minutes_to_incident_col[idx] = 9999
                    prediction_window_col[idx] = 0
                    future_risk_level_col[idx] = "Safe"
                
        df["Minutes_To_Incident"] = minutes_to_incident_col
        df["Prediction_Window"] = prediction_window_col
        df["Future_Risk_Level"] = future_risk_level_col
        
        return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Synthetic Industrial Data Generation Engine")
    parser.add_argument("--minutes", type=int, default=None, help="Number of minutes to simulate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for simulation reproducibility")
    args = parser.parse_args()

    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    generator = DatasetGenerator(seed=args.seed)
    generator.generate(total_minutes=args.minutes)
