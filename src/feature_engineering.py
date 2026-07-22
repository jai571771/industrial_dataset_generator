"""Feature Engineering module for the Synthetic Industrial Data Generation Engine.

This module calculates derived AI features from raw sensor data, including rolling averages,
rolling gradients (rates of change), cumulative risk metrics, and safety lead indicators.
"""

from typing import Dict, List, Any
import numpy as np
from config.config import config
from src.utils import logger


class FeatureEngineer:
    """Computes rolling windows and derived safety indicators from plant histories."""

    def __init__(self, windows: List[int] = None) -> None:
        """Initializes the FeatureEngineer.

        Args:
            windows: List of rolling window sizes in minutes. Defaults to [5, 15, 30].
        """
        self.windows = windows or [
            config.features.SHORT_WINDOW_MINUTES,
            config.features.LONG_WINDOW_MINUTES,
            config.features.VERY_LONG_WINDOW_MINUTES
        ]
        self.max_window = max(self.windows)
        
        # Sliding buffer to hold the last N steps of raw features
        self.history: List[Dict[str, Any]] = []

        logger.info("FeatureEngineer initialized with windows: %s", self.windows)

    def step(self, raw_features: Dict[str, Any]) -> Dict[str, Any]:
        """Processes the current step's raw values, updates the buffer, and calculates features.

        Args:
            raw_features: Dictionary containing current sensors, contexts, and triggered rules.

        Returns:
            A dictionary containing both raw features and all calculated derived features.
        """
        # Append current step to sliding window buffer
        self.history.append(raw_features.copy())
        if len(self.history) > self.max_window:
            self.history.pop(0)

        # Initialize output dictionary with all raw features
        engineered = raw_features.copy()

        # Identify physical sensors (floats in raw features, excluding metadata/target)
        physical_sensors = [
            k for k, v in raw_features.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k not in [
                "Safety_Index", "Ambient_Temp", "Worker_Count", "BF_State_ID", "CO_State_ID",
                "Equipment_Health_Index", "Worker_Exposure_Index", "Gas_Risk_Index", "Thermal_Risk_Index",
                "Maintenance_Risk_Index", "Compound_Risk_Score", "Process_Stability_Index", "Data_Quality_Score"
            ] and not k.startswith("Rule_")
        ]

        # 1. Compute Rolling Averages and Gradients
        for sensor in physical_sensors:
            sensor_history = [step.get(sensor, 0.0) for step in self.history]
            current_val = sensor_history[-1]

            for W in self.windows:
                # Settle window size for current slice (handles startup period gracefully)
                effective_W = min(W, len(sensor_history))
                slice_vals = sensor_history[-effective_W:]

                # Rolling Average (Simple Moving Average)
                avg_val = sum(slice_vals) / effective_W
                engineered[f"{sensor}_roll_avg_{W}"] = float(avg_val)

                # Rolling Gradient (Rate of Change over window size)
                # (current_val - start_val) / window
                if effective_W > 1:
                    grad_val = (current_val - slice_vals[0]) / float(effective_W)
                else:
                    grad_val = 0.0
                engineered[f"{sensor}_roll_grad_{W}"] = float(grad_val)

        # 2. Compute Explainable Safety and Risk Indices (Milestone 3)
        
        # 2a. Process Stability Index
        grad_bf_press = engineered.get("BF_Top_Pressure_roll_grad_5", 0.0)
        grad_bf_flow = engineered.get("BF_Blast_Flow_roll_grad_5", 0.0)
        grad_co_press = engineered.get("CO_Gas_Pressure_roll_grad_5", 0.0)
        grad_co_temp = engineered.get("CO_Oven_Temperature_roll_grad_5", 0.0)
        
        norm_grad_bf_press = abs(grad_bf_press) / 2.0
        norm_grad_bf_flow = abs(grad_bf_flow) / 1000.0
        norm_grad_co_press = abs(grad_co_press) / 5.0
        norm_grad_co_temp = abs(grad_co_temp) / 200.0
        
        stability_loss = min(100.0, 200.0 * (norm_grad_bf_press + norm_grad_bf_flow + norm_grad_co_press + norm_grad_co_temp))
        engineered["Process_Stability_Index"] = float(100.0 - stability_loss)

        # 2b. Gas Risk Index
        bf_co = raw_features.get("BF_CO", 0.0)
        bf_h2 = raw_features.get("BF_H2", 0.0)
        co_co = raw_features.get("CO_CO", 0.0)
        co_nh3 = raw_features.get("CO_NH3", 0.0)
        
        risk_bf_co = min(100.0, max(0.0, (bf_co - 40.0) / (200.0 - 40.0) * 100.0))
        risk_bf_h2 = min(100.0, max(0.0, (bf_h2 - 3.0) / (10.0 - 3.0) * 100.0))
        risk_co_co = min(100.0, max(0.0, (co_co - 5.0) / (25.0 - 5.0) * 100.0))
        risk_co_nh3 = min(100.0, max(0.0, (co_nh3 - 3.0) / (15.0 - 3.0) * 100.0))
        
        gas_risk_index = max(risk_bf_co, risk_bf_h2, risk_co_co, risk_co_nh3)
        engineered["Gas_Risk_Index"] = float(gas_risk_index)

        # 2c. Equipment Health Index
        bf_vib = raw_features.get("BF_Blower_Vibration", 0.0)
        co_vib = raw_features.get("CO_Pusher_Vibration", 0.0)
        bf_temp_water = raw_features.get("BF_Cooling_Water_Temperature", 35.0)
        co_temp_flue = raw_features.get("CO_Flue_Temperature", 1200.0)
        
        stress_bf_vib = min(100.0, max(0.0, (bf_vib - 1.2) / (3.5 - 1.2) * 100.0))
        stress_co_vib = min(100.0, max(0.0, (co_vib - 1.8) / (4.0 - 1.8) * 100.0))
        stress_bf_temp = min(100.0, max(0.0, (bf_temp_water - 38.0) / (60.0 - 38.0) * 100.0))
        stress_co_temp = min(100.0, max(0.0, (co_temp_flue - 1220.0) / (1350.0 - 1220.0) * 100.0))
        
        max_stress = max(stress_bf_vib, stress_co_vib, stress_bf_temp, stress_co_temp)
        equipment_health_index = 100.0 - max_stress
        engineered["Equipment_Health_Index"] = float(equipment_health_index)

        # 2d. Worker Exposure Index
        worker_count = raw_features.get("Worker_Count", 0)
        ppe_compliance = raw_features.get("PPE_Compliance", True)
        cctv_event = raw_features.get("CCTV_Event", "Normal")
        
        if worker_count == 0:
            worker_exposure_index = 0.0
        else:
            worker_factor = min(40.0, max(0.0, worker_count / 10.0 * 40.0))
            ppe_factor = 30.0 if not ppe_compliance else 0.0
            cctv_factor = 30.0 if cctv_event in ["Worker No PPE", "Unauthorized Entry"] else 0.0
            
            # Exposure increases with gas risk under physical leak scenarios
            bf_state_id = raw_features.get("BF_State_ID", "")
            is_instrument_failure = (bf_state_id == "PS022")
            gas_contrib = 0.0 if is_instrument_failure else (0.3 * gas_risk_index)
            
            worker_exposure_index = min(100.0, worker_factor + ppe_factor + cctv_factor + gas_contrib)
        engineered["Worker_Exposure_Index"] = float(worker_exposure_index)

        # 2e. Thermal Risk Index
        bf_top_temp = raw_features.get("BF_Top_Temperature", 200.0)
        co_oven_temp = raw_features.get("CO_Oven_Temperature", 1000.0)
        co_steam_temp = raw_features.get("CO_Steam_Temperature", 250.0)
        ambient_temp = raw_features.get("Ambient_Temp", 25.0)
        
        # Ignore false over-temperature spikes during instrument failure PS022
        if bf_top_temp > 900.0 or co_oven_temp > 1400.0:
            risk_bf_temp = 0.0
            risk_co_oven = 0.0
        else:
            risk_bf_temp = min(100.0, max(0.0, (bf_top_temp - 220.0) / (350.0 - 220.0) * 100.0))
            risk_co_oven = min(100.0, max(0.0, (co_oven_temp - 1100.0) / (1200.0 - 1100.0) * 100.0))
            
        risk_co_steam = min(100.0, max(0.0, (co_steam_temp - 240.0) / (320.0 - 240.0) * 100.0))
        risk_ambient = 100.0 if (ambient_temp > 42.0 or ambient_temp < 8.0) else 0.0
        
        thermal_risk_index = max(risk_bf_temp, risk_co_oven, risk_co_steam, risk_ambient)
        engineered["Thermal_Risk_Index"] = float(thermal_risk_index)

        # 2f. Maintenance Risk Index
        maintenance_active = raw_features.get("Maintenance_Active", False)
        permit_type = raw_features.get("Permit_Type", "None")
        gas_test_completed = raw_features.get("Gas_Test_Completed", True)
        shift_type = raw_features.get("Shift_Type", "Morning")
        
        if not maintenance_active:
            maintenance_risk_index = 0.0
        else:
            permit_factor = 30.0 if permit_type == "Hot Work" else (40.0 if permit_type == "Confined Space" else 0.0)
            gas_test_factor = 30.0 if not gas_test_completed else 0.0
            shift_factor = 10.0 if shift_type == "Night" else 0.0
            maintenance_risk_index = min(100.0, 30.0 + permit_factor + gas_test_factor + shift_factor)
        engineered["Maintenance_Risk_Index"] = float(maintenance_risk_index)

        eq_risk = 100.0 - equipment_health_index
        risks = [eq_risk, worker_exposure_index, gas_risk_index, thermal_risk_index, maintenance_risk_index, stability_loss]
        max_risk = max(risks)
        other_risks_sum = sum(risks) - max_risk
        
        # Max-weighted combination formula
        compound_risk_score = min(100.0, max_risk + 0.15 * other_risks_sum)
        engineered["Compound_Risk_Score"] = float(compound_risk_score)
        
        # Respect safety index from raw features if provided, otherwise compute it
        safety_index = raw_features.get("Safety_Index")
        if safety_index is None:
            new_safety_index = 100.0 - compound_risk_score
            engineered["Safety_Index"] = float(new_safety_index)
        else:
            engineered["Safety_Index"] = float(safety_index)
            
        self.history[-1]["Safety_Index"] = float(engineered["Safety_Index"])

        # 2h. Data Quality Score
        out_of_bounds_count = 0
        
        bf_top_press_val = raw_features.get("BF_Top_Pressure", 2.0)
        if bf_top_press_val < 0.5 or bf_top_press_val > 3.5:
            out_of_bounds_count += 1
            
        bf_top_temp_val = raw_features.get("BF_Top_Temperature", 200.0)
        if bf_top_temp_val < 100.0 or bf_top_temp_val > 400.0:
            out_of_bounds_count += 1
            
        bf_vib_val = raw_features.get("BF_Blower_Vibration", 1.0)
        if bf_vib_val < 0.0 or bf_vib_val > 8.0:
            out_of_bounds_count += 1
            
        co_oven_temp_val = raw_features.get("CO_Oven_Temperature", 1000.0)
        if co_oven_temp_val < 800.0 or co_oven_temp_val > 1300.0:
            out_of_bounds_count += 1
            
        co_press_val = raw_features.get("CO_Gas_Pressure", 7.0)
        if co_press_val < 2.0 or co_press_val > 15.0:
            out_of_bounds_count += 1
            
        engineered["Data_Quality_Score"] = float(max(0.0, 100.0 - 5.0 * out_of_bounds_count))

        # 3. Compute Cumulative Risk (rolling sum of steps where Safety Index was compromised)
        safety_history = [step.get("Safety_Index", 100.0) for step in self.history]
        for W in self.windows:
            effective_W = min(W, len(safety_history))
            slice_safety = safety_history[-effective_W:]
            
            # Cumulative risk is the number of minutes in the last W steps where Safety Index < 80.0
            compromised_mins = sum(1 for index in slice_safety if index < 80.0)
            engineered[f"Cumulative_Risk_{W}"] = int(compromised_mins)

        # 4. Compute Safety Lead Indicators
        safety_t = safety_history[-1]
        safety_t_minus_5 = safety_history[-min(5, len(safety_history))]
        
        is_decaying = (safety_t - safety_t_minus_5) < -2.0
        
        high_gradient_detected = False
        for sensor in physical_sensors:
            grad_5_key = f"{sensor}_roll_grad_5"
            if grad_5_key in engineered:
                if abs(engineered[grad_5_key]) > 0.05 * abs(engineered[sensor]):
                    high_gradient_detected = True
                    break

        lead_indicator = 1 if (is_decaying or (high_gradient_detected and safety_t < 95.0)) else 0
        engineered["Safety_Lead_Indicator"] = int(lead_indicator)

        return engineered
