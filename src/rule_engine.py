"""Safety Rule Engine module for the Synthetic Industrial Data Generation Engine.

This module evaluates the engineering safety rules (R001 to R020) from the Excel Knowledge
Base against the active sensor values, trends, and operational contexts.
"""

from typing import Dict, List, Any, Optional
from config.config import config
from src.loader import ConfigLoader, SafetyRule
from src.utils import logger


class RuleEngine:
    """Evaluates industrial safety rules and calculates continuous plant safety indices."""

    def __init__(self, loader: ConfigLoader) -> None:
        """Initializes the RuleEngine.

        Args:
            loader: Loaded ConfigLoader configuration reference.
        """
        self.loader = loader
        self.rules: List[SafetyRule] = self.loader.rules
        
        # Track previous sensor readings to calculate rates of change/gradients
        self.previous_sensors: Dict[str, float] = {}

        logger.info("RuleEngine initialized with %d safety rules.", len(self.rules))

    def evaluate(self, current_sensors: Dict[str, float], contexts: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluates all rules against the current step parameters.

        Args:
            current_sensors: Active sensor float readings.
            contexts: Active operational context variables and boolean flags.

        Returns:
            A dictionary containing trigger states for each rule, details of active hazards,
            and the calculated Safety Index.
        """
        triggered_rules: Dict[str, int] = {}
        active_hazards: List[Dict[str, Any]] = []
        
        # Calculate Safety Index (starts at 100, decays as severe rules trigger)
        safety_index = 100.0

        for rule in self.rules:
            # A rule triggers if all its non-empty conditions evaluate to True
            cond1_met = self._evaluate_condition(rule.condition_1, current_sensors, contexts, rule.process_area)
            cond2_met = self._evaluate_condition(rule.condition_2, current_sensors, contexts, rule.process_area)
            cond3_met = self._evaluate_condition(rule.condition_3, current_sensors, contexts, rule.process_area)

            is_triggered = cond1_met and cond2_met and cond3_met
            triggered_rules[f"Rule_{rule.rule_id}"] = 1 if is_triggered else 0

            if is_triggered:
                active_hazards.append({
                    "rule_id": rule.rule_id,
                    "rule_name": rule.rule_name,
                    "process_area": rule.process_area,
                    "hazard_type": rule.hazard_type,
                    "severity": rule.severity,
                    "risk_description": rule.risk_description,
                    "recommended_action": rule.recommended_action
                })

                # Deduct from Safety Index based on severity
                sev = rule.severity.lower()
                if sev == "critical":
                    safety_index -= 25.0
                elif sev == "high":
                    safety_index -= 15.0
                elif sev in ["medium", "warning"]:
                    safety_index -= 8.0
                else:
                    safety_index -= 4.0

        # Clamp safety index to [0.0, 100.0]
        safety_index = max(0.0, min(100.0, safety_index))

        # Save current sensors as previous for the next step's gradient calculations
        self.previous_sensors = current_sensors.copy()

        # Compile result dictionary
        result = {
            "triggered_rules": triggered_rules,
            "active_hazards": active_hazards,
            "Safety_Index": safety_index,
        }
        return result

    def _evaluate_condition(self, condition: str, sensors: Dict[str, float], contexts: Dict[str, Any], process_area: Optional[str] = None) -> bool:
        """Parses and evaluates a single condition string.

        Args:
            condition: Condition string (e.g. "BF_CO Increasing" or "Maintenance Active = TRUE").
            sensors: Active sensor float readings.
            contexts: Active operational context variables and boolean flags.
            process_area: Optional process area to filter matched features.

        Returns:
            True if the condition is met (or is empty), False otherwise.
        """
        # If condition is empty/nan, it is trivially satisfied (True)
        if not condition or str(condition).strip() == "" or str(condition).lower() == "nan":
            return True

        cond_str = str(condition).strip()
        cond_lower = cond_str.lower()

        # 1. Evaluate context boolean flags (first check)
        # Check if any of our boolean context flags match or appear in the condition
        for flag_name, flag_val in contexts.items():
            flag_lower = flag_name.lower()
            if flag_lower in cond_lower:
                # Only invert if '= false' is explicitly in the condition or if there is an
                # extra 'not' in the condition that is not part of the flag name itself.
                has_false = "= false" in cond_lower
                not_in_cond = cond_lower.count("not")
                not_in_flag = flag_lower.count("not")
                if has_false or (not_in_cond > not_in_flag):
                    return not flag_val
                return flag_val

        # Evaluate composite context flags
        if "night shift + maintenance active" in cond_lower:
            return contexts.get("Night Shift", False) and contexts.get("Maintenance Active", False)
        if "worker present + gas test not completed" in cond_lower:
            return contexts.get("Worker Present", False) and contexts.get("Gas Test Not Completed", False)

        # 2. Match condition to a physical sensor feature
        matched_feature = self._fuzzy_match_sensor(cond_lower, list(sensors.keys()), process_area)
        if not matched_feature:
            # If no sensor matched, check if it's a general context term we missed
            return False

        # 3. Retrieve values and baseline normal ranges
        val_t = sensors[matched_feature]
        val_t_minus_1 = self.previous_sensors.get(matched_feature, val_t)
        rate_of_change = val_t - val_t_minus_1

        # Retrieve normal limits from operating profile under normal stable state (PS001)
        profile_ps001 = self.loader.get_profile("PS001", matched_feature)
        normal_max = profile_ps001.normal_max if profile_ps001 else 100.0
        normal_min = profile_ps001.normal_min if profile_ps001 else 0.0
        span = normal_max - normal_min

        # 4. Evaluate physical threshold/trend conditions
        # Gradient checks
        if "increasing" in cond_lower or "rising" in cond_lower or "increasing" in cond_lower:
            # Rate of change is positive (epsilon to avoid noise jitter)
            return rate_of_change > 1e-4
        elif "decreasing" in cond_lower or "falling" in cond_lower or "dropping" in cond_lower:
            return rate_of_change < -1e-4
        elif "fluctuating" in cond_lower or "unstable" in cond_lower:
            return abs(rate_of_change) > 1e-4

        # Threshold checks
        elif "above warning" in cond_lower or "high" in cond_lower or "temperature high" in cond_lower or "hotspot" in cond_lower:
            # Value exceeds normal max range
            return val_t > normal_max
        elif "low" in cond_lower:
            # Value drops below normal min range
            return val_t < normal_min

        # Fallback default
        return False

    def _fuzzy_match_sensor(self, cond_lower: str, features: List[str], process_area: Optional[str] = None) -> Optional[str]:
        """Fuzzy matches a condition string to the closest physical sensor feature name.

        Args:
            cond_lower: Lowercase condition string.
            features: List of active feature name keys.
            process_area: Optional process area to narrow matching preferences.

        Returns:
            The matched feature name or None.
        """
        # Filter features based on process area prefix if available
        prefix = ""
        if process_area:
            if "blast" in process_area.lower():
                prefix = "bf_"
            elif "coke" in process_area.lower():
                prefix = "co_"

        def find_match(feats: List[str]) -> Optional[str]:
            # Direct match check (cleaned version)
            cond_clean = cond_lower.replace(" ", "_")
            for f in feats:
                f_lower = f.lower()
                if f_lower in cond_clean or f_lower.replace("_", "") in cond_clean.replace("_", ""):
                    return f

            # Fallback: word-boundary aware search
            for f in feats:
                f_lower = f.lower()
                f_stripped = f_lower.replace("bf_", "").replace("co_", "").replace("_", " ").strip()
                cond_words = cond_lower.replace("bf_", "").replace("co_", "").replace("_", " ").strip()

                # Clean words into sequences
                if len(f_stripped) <= 3:
                    # Enforce whole-word boundaries for short names (CO, H2, etc.) to prevent matching inside "coal" or "cooling"
                    f_padded = f" {f_stripped} "
                    cond_padded = f" {cond_words} "
                    if f_padded in cond_padded or cond_padded in f_padded:
                        return f
                else:
                    if f_stripped in cond_words or cond_words in f_stripped:
                        return f
            return None

        # Try to find a match specifically in the same process area first
        if prefix:
            area_features = [f for f in features if f.lower().startswith(prefix)]
            match = find_match(area_features)
            if match:
                return match

        # Fallback to matching all features if process-specific search yield no matches
        return find_match(features)
