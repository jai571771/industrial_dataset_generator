"""Unit tests for the StateEngine.

Validates state sorting, duration sampling, and transition logic.
"""

import sys
import unittest
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from config.config import config
from src.loader import ConfigLoader
from src.state_engine import StateEngine


class TestStateEngine(unittest.TestCase):
    """Test suite for the Plant State Engine."""

    @classmethod
    def setUpClass(cls) -> None:
        """Loads configuration metadata."""
        config.paths.create_directories()
        cls.loader = ConfigLoader(config.paths.EXCEL_FILE)
        cls.loader.load_all()

    def test_state_classification(self) -> None:
        """Checks that states are separated correctly between Blast Furnace and Coke Oven."""
        engine = StateEngine(self.loader, seed=42)
        # Ensure states pool are populated
        self.assertGreater(len(engine.bf_states), 0)
        self.assertGreater(len(engine.co_states), 0)

        # Check default state IDs are valid and exist in states dictionary
        self.assertIn(engine.default_bf_state_id, engine.bf_states)
        self.assertIn(engine.default_co_state_id, engine.co_states)

    def test_simulation_steps(self) -> None:
        """Simulates 1000 minutes of transitions to verify no execution errors occur."""
        engine = StateEngine(self.loader, seed=42)
        
        initial_bf = engine.current_bf_state_id
        initial_co = engine.current_co_state_id
        
        # Track transitions
        bf_transitions = [initial_bf]
        co_transitions = [initial_co]
        
        for _ in range(1000):
            engine.step()
            states = engine.get_current_states()
            bf_transitions.append(states["BF_State_ID"])
            co_transitions.append(states["CO_State_ID"])

        # Check that we remain within valid states
        for state_id in bf_transitions:
            self.assertIn(state_id, engine.bf_states)
        for state_id in co_transitions:
            self.assertIn(state_id, engine.co_states)


if __name__ == "__main__":
    unittest.main()
