"""Sensor Engine module for the Synthetic Industrial Data Generation Engine.

This module generates continuous, temporally consistent physical sensor measurements
based on the active plant states and their corresponding operating profiles.
"""

from typing import Dict, List, Optional
import numpy as np
from config.config import config
from src.loader import ConfigLoader, OperatingProfile
from src.state_engine import StateEngine
from src.utils import logger, add_gaussian_noise, apply_exponential_decay, apply_linear_transition


class SensorEngine:
    """Simulates physical sensor readings with temporal continuity and state-profile alignment."""

    def __init__(self, loader: ConfigLoader, state_engine: StateEngine, seed: int = 42) -> None:
        """Initializes the SensorEngine.

        Args:
            loader: Loaded ConfigLoader configuration reference.
            state_engine: Active StateEngine simulator.
            seed: Random seed for reproducibility.
        """
        self.loader = loader
        self.state_engine = state_engine
        self.rng = np.random.default_rng(seed)

        # Define default normal baseline ranges for sensors when undefined for a safe/normal state
        self.default_normal_ranges = {
            "BF_Blast_Flow": (3500.0, 3800.0),
            "BF_Blower_Current": (120.0, 140.0),
            "BF_Blower_Vibration": (0.8, 1.2),
            "BF_Burden_Level": (1.8, 2.2),
            "BF_CO": (20.0, 40.0),
            "BF_Cooling_Water_Flow": (520.0, 560.0),
            "BF_Cooling_Water_Temperature": (32.0, 38.0),
            "BF_Gas_Pressure": (1.4, 1.6),
            "BF_H2": (1.0, 3.0),
            "BF_Top_Pressure": (2.0, 2.2),
            "BF_Top_Temperature": (180.0, 220.0),
            "CO_CO": (0.0, 5.0),
            "CO_Flue_Temperature": (1180.0, 1220.0),
            "CO_Gas_Pressure": (18.0, 22.0),
            "CO_NH3": (0.0, 3.0),
            "CO_Oven_Temperature": (1050.0, 1100.0),
            "CO_Pusher_Current": (90.0, 110.0),
            "CO_Pusher_Vibration": (1.2, 1.8),
            "CO_Quenching_Water_Flow": (0.0, 5.0),
            "CO_Steam_Temperature": (210.0, 240.0),
        }

        # Unique feature list from operating profiles
        self.features: List[str] = self._get_profile_features()

        # Inject programmatic state profiles
        self._inject_custom_profiles()

        # State trackers
        self.current_values: Dict[str, float] = {}
        self.start_values: Dict[str, float] = {}
        
        # Track active states from previous step to detect transitions
        self.previous_bf_state_id: str = self.state_engine.current_bf_state_id
        self.previous_co_state_id: str = self.state_engine.current_co_state_id

        # Track elapsed time in current state for transition calculations
        self.bf_state_elapsed: int = 0
        self.co_state_elapsed: int = 0

        # Initialize sensor values to the midpoints of their default state profiles
        self._initialize_sensor_values()

        logger.info("SensorEngine initialized with %d features.", len(self.features))

    def _inject_custom_profiles(self) -> None:
        """Injects programmatic profiles for Startup, Instrument Failure, and Recovery states."""
        # Get a copy of normal PS001 profiles as baseline
        normal_profiles = self.loader.profiles.get("PS001", {})
        
        # 1. Inject PS021 (Start-up)
        self.loader.profiles["PS021"] = {}
        for feat in self.features:
            p = normal_profiles.get(feat)
            if p:
                min_v, max_v = p.normal_min, p.normal_max
                trend = "Stable"
            else:
                min_v, max_v = self.default_normal_ranges.get(feat, (0.0, 1.0))
                trend = "Stable"
            
            # Customize start-up transitions
            if feat == "BF_Top_Temperature":
                min_v, max_v, trend = 100.0, 180.0, "increasing"
            elif feat == "CO_Oven_Temperature":
                min_v, max_v, trend = 800.0, 1000.0, "increasing"
            elif feat == "BF_Blast_Flow":
                min_v, max_v, trend = 2000.0, 3200.0, "increasing"
            elif feat == "BF_CO":
                min_v, max_v, trend = 5.0, 15.0, "Stable"
            
            self.loader.profiles["PS021"][feat] = OperatingProfile(
                state_id="PS021",
                feature_name=feat,
                normal_min=min_v,
                normal_max=max_v,
                trend=trend,
                distribution="Normal",
                data_type="Float",
                notes="Programmatic startup profile"
            )

        # 2. Inject PS022 (Instrument Failure)
        self.loader.profiles["PS022"] = {}
        for feat in self.features:
            p = normal_profiles.get(feat)
            min_v, max_v = (p.normal_min, p.normal_max) if p else self.default_normal_ranges.get(feat, (0.0, 1.0))
            self.loader.profiles["PS022"][feat] = OperatingProfile(
                state_id="PS022",
                feature_name=feat,
                normal_min=min_v,
                normal_max=max_v,
                trend="Stable",
                distribution="Normal",
                data_type="Float",
                notes="Instrument failure wrapper"
            )

        # 3. Inject PS023 (Recovery)
        self.loader.profiles["PS023"] = {}
        for feat in self.features:
            p = normal_profiles.get(feat)
            if p:
                min_v, max_v = p.normal_min, p.normal_max
                trend = "Stable"
            else:
                min_v, max_v = self.default_normal_ranges.get(feat, (0.0, 1.0))
                trend = "Stable"
            
            # Customize recovery transitions (purging and cooling)
            if feat in ["BF_CO", "CO_CO", "CO_NH3"]:
                min_v, max_v, trend = 0.0, 2.0, "decreasing"
            elif feat == "BF_Top_Temperature":
                min_v, max_v, trend = 120.0, 160.0, "decreasing"
            elif feat == "CO_Oven_Temperature":
                min_v, max_v, trend = 900.0, 1000.0, "decreasing"
            elif feat in ["BF_Blast_Flow", "BF_Cooling_Water_Flow"]:
                min_v, max_v, trend = 200.0, 600.0, "decreasing"
                
            self.loader.profiles["PS023"][feat] = OperatingProfile(
                state_id="PS023",
                feature_name=feat,
                normal_min=min_v,
                normal_max=max_v,
                trend=trend,
                distribution="Normal",
                data_type="Float",
                notes="Recovery purge profile"
            )

    def _get_profile_features(self) -> List[str]:
        """Extracts unique feature names from all loaded operating profiles."""
        features = set()
        for state_profiles in self.loader.profiles.values():
            for feature_name, profile in state_profiles.items():
                if profile.data_type.lower() == 'float':
                    features.add(feature_name)
        return sorted(list(features))

    def _get_feature_area(self, feature_name: str) -> str:
        """Determines if a feature belongs to the Blast Furnace or Coke Oven process area.

        Args:
            feature_name: Name of the sensor or feature tag.

        Returns:
            "BF" or "CO".
        """
        name_lower = feature_name.lower()
        if (
            name_lower.startswith("bf_") or 
            "blower" in name_lower or 
            "tuyere" in name_lower or 
            "coal" in name_lower or 
            "hmetal" in name_lower or 
            "blast" in name_lower
        ):
            return "BF"
        return "CO"

    def _get_active_profile(self, state_id: str, feature: str) -> OperatingProfile:
        """Retrieves the active profile for a feature under a state, defaulting to normal baseline if undefined."""
        profile = self.loader.get_profile(state_id, feature)
        if profile is not None:
            return profile
            
        # If not explicitly defined, default to normal baseline range
        default_min, default_max = self.default_normal_ranges.get(feature, (0.0, 1.0))
        return OperatingProfile(
            state_id=state_id,
            feature_name=feature,
            normal_min=default_min,
            normal_max=default_max,
            trend="Stable",
            distribution="Normal",
            data_type="Float",
            notes="Default baseline profile"
        )

    def _initialize_sensor_values(self) -> None:
        """Sets initial sensor values based on default normal state profiles."""
        for feature in self.features:
            area = self._get_feature_area(feature)
            state_id = self.state_engine.default_bf_state_id if area == "BF" else self.state_engine.default_co_state_id
            
            profile = self._get_active_profile(state_id, feature)

            # Set starting value to the midpoint of normal min and max
            val = (profile.normal_min + profile.normal_max) / 2.0
            
            # Add a small initial random variation
            span = profile.normal_max - profile.normal_min
            std = max(0.01, span / 12.0) if span > 0 else 0.05 * val
            
            initial_val = add_gaussian_noise(val, std, self.rng)
            
            # Enforce physical limit (e.g. non-negative)
            self.current_values[feature] = max(0.0, initial_val)
            self.start_values[feature] = self.current_values[feature]

    def _get_fallback_profile(self, feature_name: str) -> OperatingProfile:
        """Searches for any profile for the feature if the default state profile is missing."""
        for state_profiles in self.loader.profiles.values():
            if feature_name in state_profiles:
                return state_profiles[feature_name]
        raise ValueError(f"No profile defined anywhere for feature '{feature_name}'.")

    def step(self) -> Dict[str, float]:
        """Generates sensor readings for the current step, maintaining temporal continuity.

        Returns:
            A dictionary of feature names and their generated float values.
        """
        bf_state_id = self.state_engine.current_bf_state_id
        co_state_id = self.state_engine.current_co_state_id

        # Update elapsed counters
        if bf_state_id == self.previous_bf_state_id:
            self.bf_state_elapsed += 1
        else:
            self.bf_state_elapsed = 0
            self.previous_bf_state_id = bf_state_id

        if co_state_id == self.previous_co_state_id:
            self.co_state_elapsed += 1
        else:
            self.co_state_elapsed = 0
            self.previous_co_state_id = co_state_id

        # Generate each feature
        for feature in self.features:
            area = self._get_feature_area(feature)
            state_id = bf_state_id if area == "BF" else co_state_id
            elapsed = self.bf_state_elapsed if area == "BF" else self.co_state_elapsed

            profile = self._get_active_profile(state_id, feature)

            # If this is the start of a new state, save the starting point for transitions
            if elapsed == 0:
                self.start_values[feature] = self.current_values[feature]

            # Calculate baseline midpoint and range span
            mu = (profile.normal_min + profile.normal_max) / 2.0
            span = profile.normal_max - profile.normal_min
            
            # Setup noise standard deviation
            noise_std = max(0.001, span / 12.0) if span > 0 else 0.02 * mu
            if noise_std == 0:
                noise_std = 0.05

            current_val = self.current_values[feature]
            start_val = self.start_values[feature]
            trend = profile.trend.lower()

            # Apply temporal transition behavior based on the profile Trend field
            if "stable" in trend or "constant" in trend:
                # Transition towards normal midpoint, then behave as a mean-reverting process
                # Transition window is 15 minutes
                target = apply_linear_transition(start_val, mu, elapsed, 15)
                # Apply mean reversion to prevent unbounded drift:
                # X_t = X_t-1 + 0.1 * (target - X_t-1) + noise
                val = current_val + 0.1 * (target - current_val)
                val = add_gaussian_noise(val, noise_std * 0.3, self.rng) # lower step noise for smooth walk

            elif "increasing" in trend or "up" in trend or "rise" in trend:
                # Gradually drift from start value to the upper limit (or beyond)
                # Drift period is 30 minutes
                target = apply_linear_transition(start_val, profile.normal_max, elapsed, 30)
                # If we've finished the linear phase, continue a slight upward drift or fluctuate
                if elapsed > 30:
                    target = profile.normal_max + (elapsed - 30) * (noise_std * 0.1)
                
                val = current_val + 0.15 * (target - current_val)
                val = add_gaussian_noise(val, noise_std * 0.4, self.rng)

            elif "decreasing" in trend or "down" in trend or "drop" in trend:
                # Gradually drift from start value to the lower limit
                # Drift period is 30 minutes
                target = apply_linear_transition(start_val, profile.normal_min, elapsed, 30)
                if elapsed > 30:
                    target = profile.normal_min - (elapsed - 30) * (noise_std * 0.1)
                
                val = current_val + 0.15 * (target - current_val)
                val = add_gaussian_noise(val, noise_std * 0.4, self.rng)

            else:
                # Fallback transition to midpoint
                target = apply_linear_transition(start_val, mu, elapsed, 20)
                val = current_val + 0.1 * (target - current_val)
                val = add_gaussian_noise(val, noise_std * 0.5, self.rng)

            # Enforce hard physical constraints
            # 1. No negative concentrations or flows
            if any(term in feature.lower() for term in ["co", "h2", "ch4", "nh3", "voc", "flow", "pressure"]):
                val = max(0.0, val)
            
            # 2. Prevent infinite divergence during long anomaly runs by clamping within [min * 0.3, max * 3.0]
            absolute_min = min(profile.normal_min, mu - 5 * span) if span > 0 else 0.1 * mu
            absolute_max = max(profile.normal_max, mu + 5 * span) if span > 0 else 3.0 * mu
            val = min(absolute_max, max(absolute_min, val))

            # 3. Simulate Instrument Failure (PS022) signature overrides (Milestone 2)
            if state_id == "PS022":
                if feature == "BF_Top_Temperature":
                    val = 999.9  # Open thermocouple fault
                elif feature == "CO_Oven_Temperature":
                    val = 1500.0  # RTD sensor fault

            self.current_values[feature] = float(val)

        return self.current_values.copy()
