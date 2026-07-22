"""Operational Context Engine module for the Synthetic Industrial Data Generation Engine.

This module generates operational variables such as shift status, worker presence,
Permit-to-Work types, PPE compliance, and CCTV analytics based on the active plant states.
"""

from typing import Dict, Any, Optional
import numpy as np
from config.config import config
from src.loader import ConfigLoader
from src.state_engine import StateEngine
from src.utils import logger, add_gaussian_noise


class ContextEngine:
    """Simulates shifts, human activities, permit statuses, CCTV analytics, and environment parameters."""

    def __init__(self, loader: ConfigLoader, state_engine: StateEngine, seed: int = 42) -> None:
        """Initializes the ContextEngine.

        Args:
            loader: Loaded ConfigLoader configuration reference.
            state_engine: Active StateEngine simulator.
            seed: Random seed for reproducibility.
        """
        self.loader = loader
        self.state_engine = state_engine
        self.rng = np.random.default_rng(seed)

        # Track historical variables if needed
        self.current_shift: str = "Morning"
        self.current_worker_count: int = 0
        self.current_ppe_compliance: bool = True
        self.current_permit_type: str = "None"
        self.current_cctv_event: str = "Normal"
        self.current_ambient_temp: float = 25.0
        self.current_gas_test_completed: bool = True

        logger.info("ContextEngine successfully initialized.")

    def step(self, current_minute: int) -> Dict[str, Any]:
        """Progresses the operational context by one step (minute).

        Args:
            current_minute: Total minutes elapsed since simulation start.

        Returns:
            A dictionary containing context feature values and evaluated rule flags.
        """
        bf_state_id = self.state_engine.current_bf_state_id
        co_state_id = self.state_engine.current_co_state_id

        bf_state = self.loader.states[bf_state_id]
        co_state = self.loader.states[co_state_id]

        bf_name = bf_state.plant_state.lower()
        co_name = co_state.plant_state.lower()

        # 1. Simulate Shift (8-hour shifts starting at 08:00)
        # 08:00 to 16:00 (480 to 960 min) -> Morning
        # 16:00 to 24:00 (960 to 1440 min) -> Evening/Afternoon
        # 00:00 to 08:00 (0 to 480 min) -> Night
        minute_of_day = (current_minute + 8 * 60) % 1440
        if 0 <= minute_of_day < 480:
            self.current_shift = "Night"
        elif 480 <= minute_of_day < 960:
            self.current_shift = "Morning"
        else:
            self.current_shift = "Afternoon"

        # 2. Simulate Ambient Temperature (Diurnal cycle: min at 4 AM, max at 2 PM)
        # Sinusoidal cycle centered around 25°C, with a +/- 8°C amplitude
        time_fraction = (minute_of_day - 240) / 1440.0 * 2.0 * np.pi
        base_temp = 25.0 + 8.0 * np.sin(time_fraction)
        self.current_ambient_temp = float(add_gaussian_noise(base_temp, 0.5, self.rng))

        # 3. Simulate Maintenance Activity
        # Correlated with active state being a maintenance shutdown state
        maintenance_active = (
            "maintenance" in bf_name or 
            "maint" in bf_name or 
            "maintenance" in co_name or 
            "maint" in co_name
        )

        # 4. Simulate Permit-to-Work Type
        # Permit is only active if maintenance is ongoing
        if maintenance_active:
            # Check for specific unpermitted state in Excel state descriptions
            if "unpermitted" in bf_name or "unpermitted" in co_name or "permit not available" in bf_name:
                self.current_permit_type = "None"
            elif "hot work" in bf_name or "hot work" in co_name:
                self.current_permit_type = "Hot Work"
            else:
                # Default maintenance permit types
                self.current_permit_type = self.rng.choice(["General", "Hot Work", "Confined Space"], p=[0.5, 0.3, 0.2])
        else:
            # 2% chance of an administrative or random minor permit even during normal operation
            if self.rng.random() < 0.02:
                self.current_permit_type = "General"
            else:
                self.current_permit_type = "None"

        # 5. Simulate Worker Count
        if maintenance_active:
            # Maintenance requires a crew
            self.current_worker_count = int(self.rng.integers(3, 10))
        else:
            state_risk = bf_state.expected_risk_level.lower()
            if "esd" in bf_name or "esd" in co_name:
                # Evacuated/restricted zone
                self.current_worker_count = int(self.rng.choice([0, 1]))
            elif state_risk == "safe":
                # Standard routine inspections
                self.current_worker_count = int(self.rng.choice([0, 1, 2], p=[0.6, 0.3, 0.1]))
            else:
                # Workers investigating an issue or nearby
                self.current_worker_count = int(self.rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2]))

        # 6. Simulate PPE Compliance
        # Default is True, but can be False in specific worker exposure states or randomly
        if "ppe violation" in bf_name or "ppe violation" in co_name:
            self.current_ppe_compliance = False
        else:
            # 2% random violation rate
            self.current_ppe_compliance = self.rng.random() > 0.02

        # 7. Simulate CCTV Analytics Events
        if "fire" in bf_name or "fire" in co_name or "flare" in bf_name:
            self.current_cctv_event = "Fire/Smoke"
        elif "steam leak" in bf_name or "steam leak" in co_name:
            self.current_cctv_event = "Steam Leak"
        elif not self.current_ppe_compliance and self.current_worker_count > 0:
            self.current_cctv_event = "Worker No PPE"
        elif "unauthorized entry" in bf_name or "unauthorized entry" in co_name:
            self.current_cctv_event = "Intrusion"
        else:
            self.current_cctv_event = "Normal"

        # 8. Simulate Gas Test status
        # Usually completed, but might not be completed in specific states (e.g. R020)
        if "gas test not completed" in bf_name or "gas test not completed" in co_name:
            self.current_gas_test_completed = False
        else:
            # 95% chance completed
            self.current_gas_test_completed = self.rng.random() > 0.05

        # Compile features dictionary
        context_features = {
            "Shift_Type": self.current_shift,
            "Worker_Count": self.current_worker_count,
            "PPE_Compliance": self.current_ppe_compliance,
            "Maintenance_Active": maintenance_active,
            "Permit_Type": self.current_permit_type,
            "CCTV_Event": self.current_cctv_event,
            "Ambient_Temp": self.current_ambient_temp,
            "Gas_Test_Completed": self.current_gas_test_completed,
        }

        # Expose logical flags mapped to the safety rules' conditions
        rule_flags = {
            # Basic status booleans
            "Maintenance Active": maintenance_active,
            "Hot Work Permit": self.current_permit_type == "Hot Work",
            "Worker Present": self.current_worker_count > 0,
            "Worker Nearby": self.current_worker_count > 0,
            "Worker In Hazard Zone": self.current_worker_count > 0,
            "Worker Detected": self.current_worker_count > 0,
            "Hazard Zone Occupied": self.current_worker_count > 0,
            "Night Shift": self.current_shift == "Night",
            "Permit Not Available": self.current_permit_type == "None",
            "Gas Test Not Completed": not self.current_gas_test_completed,
            "PPE Compliance": self.current_ppe_compliance,

            # Process state booleans
            "Furnace Running": "esd" not in bf_name and "shutdown" not in bf_name,
            "Oven Operating": "esd" not in co_name and "shutdown" not in co_name,
            "Quenching Active": "quenching" in co_name or "quench" in co_name,
            "Pushing Operation": "pushing" in co_name or "pusher" in co_name,
        }

        # Merge features and rule flags
        context_features.update(rule_flags)
        return context_features
