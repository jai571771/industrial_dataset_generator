"""Plant State Engine module for the Synthetic Industrial Data Generation Engine.

This module simulates the discrete operating states of the Blast Furnace and Coke Oven
process areas over time, tracking transitions and state durations using a probability model.
"""

from typing import Dict, List, Optional
import numpy as np
from config.config import config
from src.loader import ConfigLoader, PlantState
from src.utils import logger


class StateEngine:
    """Manages independent state transitions for Blast Furnace and Coke Oven process areas."""

    def __init__(self, loader: ConfigLoader, seed: int = 42) -> None:
        """Initializes the StateEngine.

        Args:
            loader: Loaded ConfigLoader configuration reference.
            seed: Random seed for reproducibility.
        """
        self.loader = loader
        self.rng = np.random.default_rng(seed)

        # Inject programmatic state configurations for Version 2 Digital Twin
        self._inject_custom_states()

        # Classify states by process area
        self.bf_states: Dict[str, PlantState] = {}
        self.co_states: Dict[str, PlantState] = {}
        self._classify_states()

        # Identify default normal states
        self.default_bf_state_id = self._find_default_state(self.bf_states, "PS001")
        self.default_co_state_id = self._find_default_state(self.co_states, "PS001")

        # Current simulation state tracker
        self.current_bf_state_id: str = self.default_bf_state_id
        self.current_co_state_id: str = self.default_co_state_id

        # Remaining minutes in the current states
        self.bf_remaining_duration: int = 0
        self.co_remaining_duration: int = 0

        # Initialize durations
        self._set_initial_durations()

        logger.info(
            "StateEngine initialized. Initial states -> BF: %s (%s min), CO: %s (%s min)",
            self.loader.states[self.current_bf_state_id].plant_state,
            self.bf_remaining_duration,
            self.loader.states[self.current_co_state_id].plant_state,
            self.co_remaining_duration,
        )

    def _inject_custom_states(self) -> None:
        """Injects Plant Startup, Instrument Failure, and Recovery states into the state library."""
        # 1. Start-up (PS021)
        if "PS021" not in self.loader.states:
            self.loader.states["PS021"] = PlantState(
                state_id="PS021",
                plant_state="Plant Start-up",
                process_area="Blast Furnace & Coke Oven",
                description="Process warming up, sensors stabilizing",
                typical_duration_min=60,
                occurrence_probability_pct=2.0,
                expected_risk_level="Low",
                primary_cause="Scheduled cold/warm start",
                key_sensors_affected="Temperature, Flow",
                operational_context="Startup procedures active",
                ai_purpose="Startup baseline learning"
            )

        # 2. Instrument Failure (PS022)
        if "PS022" not in self.loader.states:
            self.loader.states["PS022"] = PlantState(
                state_id="PS022",
                plant_state="Instrument Failure",
                process_area="Blast Furnace & Coke Oven",
                description="Sensor drift or stuck telemetry",
                typical_duration_min=45,
                occurrence_probability_pct=2.0,
                expected_risk_level="Medium",
                primary_cause="Thermocouple or pressure transmitter failure",
                key_sensors_affected="Affected sensor tag",
                operational_context="Maintenance alerted",
                ai_purpose="Distinguish instrument fault from physical hazard"
            )

        # 3. Plant Recovery (PS023)
        if "PS023" not in self.loader.states:
            self.loader.states["PS023"] = PlantState(
                state_id="PS023",
                plant_state="Plant Recovery",
                process_area="Blast Furnace & Coke Oven",
                description="Purging gas lines and resetting safety systems",
                typical_duration_min=45,
                occurrence_probability_pct=2.0,
                expected_risk_level="Low",
                primary_cause="Post-trip or post-maintenance purge",
                key_sensors_affected="None",
                operational_context="Recovery sequence active",
                ai_purpose="Model recovery transient"
            )

    def _classify_states(self) -> None:
        """Categorizes states from the loader into Blast Furnace and Coke Oven groups."""
        for state_id, state in self.loader.states.items():
            area_lower = state.process_area.lower()
            if "blast furnace" in area_lower:
                self.bf_states[state_id] = state
            if "coke oven" in area_lower:
                self.co_states[state_id] = state
            # If a state is plant-wide (e.g. Normal Stable Operation) it applies to both
            if "blast furnace & coke oven" in area_lower or "both" in area_lower or "plant" in area_lower:
                self.bf_states[state_id] = state
                self.co_states[state_id] = state

    def _find_default_state(self, states_dict: Dict[str, PlantState], fallback: str) -> str:
        """Finds a normal/stable operating state to use as a baseline default.

        Args:
            states_dict: Dictionary of states.
            fallback: Fallback state ID.

        Returns:
            The selected state ID.
        """
        # Look for Safe risk level and "normal" or "stable" in state name
        for state_id, state in states_dict.items():
            state_name = state.plant_state.lower()
            if state.expected_risk_level.lower() == "safe" and ("normal" in state_name or "stable" in state_name):
                return state_id
        # Fallback to the first state in the dict or standard ID
        if states_dict:
            return list(states_dict.keys())[0]
        return fallback

    def _set_initial_durations(self) -> None:
        """Samples initial durations for the startup states."""
        self.bf_remaining_duration = self._sample_duration(self.current_bf_state_id)
        self.co_remaining_duration = self._sample_duration(self.current_co_state_id)

    def _sample_duration(self, state_id: str) -> int:
        """Samples a realistic duration (minutes) for a state around its typical value.

        Args:
            state_id: The ID of the plant state.

        Returns:
            Sampled duration in minutes.
        """
        state = self.loader.states.get(state_id)
        if not state:
            return 60
        
        typical = state.typical_duration_min
        if typical <= 1:
            return 1
            
        # Draw from normal distribution (std dev = 15% of typical) to provide natural variance
        std_dev = max(1.0, typical * 0.15)
        duration = int(self.rng.normal(typical, std_dev))
        
        # Enforce minimum duration of 5 minutes or at least 1
        return max(5, duration)

    def step(self) -> None:
        """Progresses the simulation by one minute, handling state transitions as durations expire."""
        self.bf_remaining_duration -= 1
        self.co_remaining_duration -= 1

        if self.bf_remaining_duration <= 0:
            self._transition_bf()

        if self.co_remaining_duration <= 0:
            self._transition_co()

    def _transition_bf(self) -> None:
        """Executes a state transition for the Blast Furnace."""
        old_state_id = self.current_bf_state_id
        self.current_bf_state_id = self._compute_next_state("BF", old_state_id)
        self.bf_remaining_duration = self._sample_duration(self.current_bf_state_id)
        
        logger.info(
            "BF transitioned from [%s] to [%s] (%s). Duration: %d min.",
            self.loader.states[old_state_id].plant_state,
            self.loader.states[self.current_bf_state_id].plant_state,
            self.current_bf_state_id,
            self.bf_remaining_duration,
        )

    def _transition_co(self) -> None:
        """Executes a state transition for the Coke Oven."""
        old_state_id = self.current_co_state_id
        self.current_co_state_id = self._compute_next_state("CO", old_state_id)
        self.co_remaining_duration = self._sample_duration(self.current_co_state_id)
        
        logger.info(
            "CO transitioned from [%s] to [%s] (%s). Duration: %d min.",
            self.loader.states[old_state_id].plant_state,
            self.loader.states[self.current_co_state_id].plant_state,
            self.current_co_state_id,
            self.co_remaining_duration,
        )

    def _compute_next_state(self, area: str, current_state_id: str) -> str:
        """Calculates the next operating state using transition rules and probability weights.

        Args:
            area: "BF" (Blast Furnace) or "CO" (Coke Oven).
            current_state_id: The active state ID prior to transition.

        Returns:
            The selected next state ID.
        """
        states_pool = self.bf_states if area == "BF" else self.co_states
        default_id = self.default_bf_state_id if area == "BF" else self.default_co_state_id

        # State ID to Category Mapping (Milestone 4 - Refined Class Balance)
        state_id_to_category = {
            "PS001": "Normal Production",
            "PS002": "Normal Production",
            "PS003": "Recovery",  # Excel Recovery state
            "PS004": "Equipment Degradation",
            "PS005": "Cooling Failure",
            "PS006": "Scheduled Maintenance",
            "PS007": "Gas Leak",
            "PS008": "Scheduled Maintenance",  # Inspection zone mapped to Scheduled Maintenance
            "PS009": "Scheduled Maintenance",
            "PS010": "Emergency Condition",
            "PS011": "Cooling Failure",
            "PS012": "Emergency Condition",
            "PS013": "Gas Leak",
            "PS014": "Emergency Condition",
            "PS015": "Cooling Failure",
            "PS016": "Equipment Degradation",
            "PS017": "Gas Leak",
            "PS018": "Emergency Condition",  # Security breach is high-risk Emergency
            "PS019": "Scheduled Maintenance",
            "PS020": "Shutdown",
            "PS021": "Start-up",
            "PS022": "Instrument Failure",
            "PS023": "Recovery"  # Programmatic plant-wide Recovery state
        }

        current_category = state_id_to_category.get(current_state_id, "Normal Production")
        r = self.rng.random()

        # Transition probabilities optimized for realistic class distribution (Safe: 40-45%, Low: 20-25%, Medium: 15-20%, High: 10-15%, Critical: 3-8%)
        if current_category == "Normal Production":
            if r < 0.55:
                next_category = "Normal Production"
            elif r < 0.73:  # 18%
                next_category = "Scheduled Maintenance"
            elif r < 0.88:  # 15%
                next_category = "Equipment Degradation"
            elif r < 0.94:  # 6%
                next_category = "Instrument Failure"
            elif r < 0.98:  # 4%
                next_category = "Gas Leak"
            else:           # 2%
                next_category = "Cooling Failure"

        elif current_category == "Start-up":
            # Start-up naturally transitions into Normal Production
            next_category = "Normal Production"

        elif current_category == "Scheduled Maintenance":
            # Scheduled maintenance transitions to recovery, or has small chance of maintenance error
            if r < 0.95:
                next_category = "Recovery"
            elif r < 0.97:
                next_category = "Gas Leak"
            elif r < 0.99:
                next_category = "Cooling Failure"
            else:
                next_category = "Instrument Failure"

        elif current_category == "Equipment Degradation":
            # Degradation is detected early and resolved via maintenance 85% of the time
            if r < 0.85:
                next_category = "Scheduled Maintenance"
            elif r < 0.90:
                next_category = "Cooling Failure"
            elif r < 0.95:
                next_category = "Gas Leak"
            else:
                next_category = "Equipment Degradation"

        elif current_category == "Gas Leak":
            # 30% escalate, 50% patched, 20% dissipated
            if r < 0.30:
                next_category = "Emergency Condition"
            elif r < 0.80:
                next_category = "Scheduled Maintenance"
            else:
                next_category = "Recovery"

        elif current_category == "Cooling Failure":
            # 40% escalate to overtemperature, 60% transition to backup pump maintenance
            if r < 0.40:
                next_category = "Emergency Condition"
            else:
                next_category = "Scheduled Maintenance"

        elif current_category == "Instrument Failure":
            # 40% self-correct, 60% repaired by instrument technicians
            if r < 0.40:
                next_category = "Normal Production"
            else:
                next_category = "Scheduled Maintenance"

        elif current_category == "Emergency Condition":
            # 50% trip to shutdown, 50% safe venting and pressure relief recovery
            if r < 0.50:
                next_category = "Shutdown"
            else:
                next_category = "Recovery"

        elif current_category == "Shutdown":
            # Shutdown purging transitions to Recovery
            next_category = "Recovery"

        elif current_category == "Recovery":
            # 80% warm startup, 20% immediate normal restart
            if r < 0.80:
                next_category = "Start-up"
            else:
                next_category = "Normal Production"

        else:
            next_category = "Normal Production"

        # Get candidates matching the next category for this process area
        candidates = [s_id for s_id in states_pool.keys() if state_id_to_category.get(s_id) == next_category]

        # Fallback if no matching states in this process area
        if not candidates:
            candidates = [s_id for s_id in states_pool.keys() if state_id_to_category.get(s_id) == "Normal Production"]

        return self.rng.choice(candidates)

    def get_current_states(self) -> Dict[str, str]:
        """Retrieves the active state IDs and names for both process areas.

        Returns:
            A dictionary containing active BF and CO state IDs and names.
        """
        bf_state = self.loader.states[self.current_bf_state_id]
        co_state = self.loader.states[self.current_co_state_id]
        return {
            "BF_State_ID": self.current_bf_state_id,
            "BF_State_Name": bf_state.plant_state,
            "BF_State_Risk": bf_state.expected_risk_level,
            "CO_State_ID": self.current_co_state_id,
            "CO_State_Name": co_state.plant_state,
            "CO_State_Risk": co_state.expected_risk_level,
        }
