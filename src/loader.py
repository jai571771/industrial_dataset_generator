"""Configuration Loader module for the Synthetic Industrial Data Generation Engine.

This module parses the custom Excel workbook sheets and instantiates typed dataclasses
representing industrial equipment, sensors, safety rules, plant states, and profiles.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Any
import pandas as pd
from config.config import config
from src.utils import logger


@dataclass(frozen=True)
class Equipment:
    """Represents a piece of physical process plant equipment."""
    equipment_id: str
    process_area: str
    subsystem: str
    equipment_name: str
    equipment_type: str
    function: str
    criticality: str
    major_hazard: str
    hazard_category: str
    failure_impact: str
    ai_relevance: str


@dataclass(frozen=True)
class Sensor:
    """Represents a physical sensor tag."""
    tag_id: str
    equipment_id: str
    sensor_name: str
    parameter: str
    hazard: str


@dataclass(frozen=True)
class ContextConfig:
    """Represents the configuration of an operational context parameter."""
    feature_id: str
    feature_name: str
    description: str
    data_type: str
    possible_values: str
    why_important: str


@dataclass(frozen=True)
class SafetyRule:
    """Represents a logic rule in the Industrial Safety Knowledge Base."""
    rule_id: str
    rule_name: str
    process_area: str
    hazard_type: str
    condition_1: str
    condition_2: str
    condition_3: str
    risk_description: str
    severity: str
    recommended_action: str


@dataclass(frozen=True)
class FeatureSchema:
    """Represents a derived AI feature definition."""
    feature_id: str
    feature_name: str
    source: str
    ai_input: str
    importance: str


@dataclass(frozen=True)
class PlantState:
    """Represents an operating state in the plant library."""
    state_id: str
    plant_state: str
    process_area: str
    description: str
    typical_duration_min: int
    occurrence_probability_pct: float
    expected_risk_level: str
    primary_cause: str
    key_sensors_affected: str
    operational_context: str
    ai_purpose: str


@dataclass(frozen=True)
class OperatingProfile:
    """Represents a sensor's behavior profiles under a given plant operating state."""
    state_id: str
    feature_name: str
    normal_min: Any
    normal_max: Any
    trend: str
    distribution: str
    data_type: str
    notes: str


class ConfigLoader:
    """Loads and registers all configuration metadata from the Excel Knowledge Base workbook."""

    def __init__(self, excel_path: Optional[Path] = None) -> None:
        """Initializes the loader.

        Args:
            excel_path: Explicit path to the Excel file. Defaults to config location.
        """
        self.excel_path = excel_path or config.paths.EXCEL_FILE
        self.equipments: Dict[str, Equipment] = {}
        self.sensors: Dict[str, Sensor] = {}
        self.contexts: Dict[str, ContextConfig] = {}
        self.rules: List[SafetyRule] = []
        self.features: Dict[str, FeatureSchema] = {}
        self.states: Dict[str, PlantState] = {}
        self.profiles: Dict[str, Dict[str, OperatingProfile]] = {}  # {State ID: {Feature Name: OperatingProfile}}

    def load_all(self) -> None:
        """Loads all sheets from the Excel file and builds registries."""
        if not self.excel_path.exists():
            raise FileNotFoundError(f"Excel workbook not found at {self.excel_path}. Please place it there.")

        logger.info("Reading Excel register from: %s", self.excel_path)
        
        try:
            with pd.ExcelFile(self.excel_path, engine="openpyxl") as xls:
                self._load_equipment(xls)
                self._load_sensors(xls)
                self._load_context(xls)
                self._load_rules(xls)
                self._load_features(xls)
                self._load_states(xls)
                self._load_profiles(xls)
            logger.info("Successfully loaded all registers from Excel database.")
        except Exception as e:
            logger.error("Failed to load Excel workbook configurations: %s", str(e))
            raise e

    def _load_equipment(self, xls: pd.ExcelFile) -> None:
        df = pd.read_excel(xls, "Equipment Register")
        self.equipments.clear()
        for _, row in df.iterrows():
            eq = Equipment(
                equipment_id=str(row["Equipment_ID"]).strip(),
                process_area=str(row["Process_Area"]).strip(),
                subsystem=str(row["Subsystem"]).strip(),
                equipment_name=str(row["Equipment_Name"]).strip(),
                equipment_type=str(row["Equipment_Type"]).strip(),
                function=str(row["Function"]).strip(),
                criticality=str(row["Criticality"]).strip(),
                major_hazard=str(row["Major_Hazard"]).strip(),
                hazard_category=str(row["Hazard_Category"]).strip(),
                failure_impact=str(row["Failure_Impact"]).strip(),
                ai_relevance=str(row["AI_Relevance"]).strip()
            )
            self.equipments[eq.equipment_id] = eq
        logger.debug("Loaded %d equipments.", len(self.equipments))

    def _load_sensors(self, xls: pd.ExcelFile) -> None:
        df = pd.read_excel(xls, "Sensor Register")
        self.sensors.clear()
        
        # Rename columns to standard ones based on row 0 values
        df.columns = ['Tag_ID', 'Equipment_ID', 'Sensor', 'Parameter', 'Hazard']
        
        # Filter rows
        df = df.dropna(subset=['Tag_ID'])
        df = df[df['Tag_ID'].astype(str).str.strip().str.upper() != 'TAG_ID']
        # Filter out rows that are group headers (i.e. Equipment_ID is null)
        df = df[df['Equipment_ID'].notna()]
        
        for _, row in df.iterrows():
            s = Sensor(
                tag_id=str(row["Tag_ID"]).strip(),
                equipment_id=str(row["Equipment_ID"]).strip(),
                sensor_name=str(row["Sensor"]).strip(),
                parameter=str(row["Parameter"]).strip(),
                hazard=str(row["Hazard"]).strip()
            )
            self.sensors[s.tag_id] = s
        logger.debug("Loaded %d sensors.", len(self.sensors))

    def _load_context(self, xls: pd.ExcelFile) -> None:
        df = pd.read_excel(xls, "Operational Context")
        self.contexts.clear()
        
        # Rename columns to standard ones
        df.columns = ['Feature_ID', 'Feature_Name', 'Description', 'Data_Type', 'Values', 'Why_Important']
        
        # Clean rows
        df = df.dropna(subset=['Feature_ID'])
        df = df[df['Feature_ID'].astype(str).str.strip().str.upper() != 'FEATURE_ID']
        # Filter out section headers
        df = df[df['Feature_Name'].notna()]
        
        for _, row in df.iterrows():
            c = ContextConfig(
                feature_id=str(row["Feature_ID"]).strip(),
                feature_name=str(row["Feature_Name"]).strip(),
                description=str(row["Description"]).strip(),
                data_type=str(row["Data_Type"]).strip(),
                possible_values=str(row["Values"]).strip(),
                why_important=str(row["Why_Important"]).strip()
            )
            self.contexts[c.feature_name] = c
        logger.debug("Loaded %d operational contexts.", len(self.contexts))

    def _load_rules(self, xls: pd.ExcelFile) -> None:
        df = pd.read_excel(xls, "Industrial Safety Knowledge Bas")
        self.rules.clear()
        
        # Find header index dynamically
        rule_id_series = df.iloc[:, 0].astype(str).str.strip()
        header_indices = df[rule_id_series == "Rule_ID"].index
        if len(header_indices) == 0:
            raise ValueError("Could not find row containing 'Rule_ID' header in 'Industrial Safety Knowledge Bas' sheet.")
        header_idx = header_indices[0]
        
        df.columns = [str(col).strip() for col in df.iloc[header_idx]]
        df = df.iloc[header_idx+1:]
        df = df.dropna(subset=['Rule_ID'])
        
        for _, row in df.iterrows():
            r = SafetyRule(
                rule_id=str(row["Rule_ID"]).strip(),
                rule_name=str(row["Rule_Name"]).strip(),
                process_area=str(row["Process_Area"]).strip(),
                hazard_type=str(row["Hazard_Category"]).strip(),
                condition_1=str(row["Sensor_Condition_1"]).strip() if pd.notna(row["Sensor_Condition_1"]) else "",
                condition_2=str(row["Sensor_Condition_2"]).strip() if pd.notna(row["Sensor_Condition_2"]) else "",
                condition_3=str(row["Context_Condition"]).strip() if pd.notna(row["Context_Condition"]) else "",
                risk_description=str(row["Compound_Risk_Reason"]).strip() if pd.notna(row["Compound_Risk_Reason"]) else "",
                severity=str(row["Risk_Level"]).strip(),
                recommended_action=str(row["Recommended_Action"]).strip() if pd.notna(row["Recommended_Action"]) else ""
            )
            self.rules.append(r)
        logger.debug("Loaded %d safety rules.", len(self.rules))

    def _load_features(self, xls: pd.ExcelFile) -> None:
        df = pd.read_excel(xls, "AI Dataset Schema")
        self.features.clear()
        
        # Find header index dynamically
        feat_id_series = df.iloc[:, 0].astype(str).str.strip()
        header_indices = df[feat_id_series == "Feature_ID"].index
        if len(header_indices) == 0:
            raise ValueError("Could not find row containing 'Feature_ID' header in 'AI Dataset Schema' sheet.")
        header_idx = header_indices[0]
        
        df.columns = [str(col).strip() for col in df.iloc[header_idx]]
        df = df.iloc[header_idx+1:]
        df = df.dropna(subset=['Feature_ID'])
        
        for _, row in df.iterrows():
            f = FeatureSchema(
                feature_id=str(row["Feature_ID"]).strip(),
                feature_name=str(row["Feature_Name"]).strip(),
                source=str(row["Source"]).strip(),
                ai_input=str(row["AI Input"]).strip(),
                importance=str(row["Importance"]).strip()
            )
            self.features[f.feature_name] = f
        logger.debug("Loaded %d feature schemas.", len(self.features))

    def _load_states(self, xls: pd.ExcelFile) -> None:
        df = pd.read_excel(xls, "Plant State Library")
        self.states.clear()
        df = df.dropna(subset=['State_ID'])
        
        for _, row in df.iterrows():
            # Occurrence Probability might be parsed as percentage float (e.g. 0.35) or absolute integer (e.g. 35)
            prob_val = row["Occurrence_Probability (%)"]
            # Convert to float percentage in [0, 100]
            try:
                prob = float(prob_val)
            except (ValueError, TypeError):
                prob = 0.0
                
            state = PlantState(
                state_id=str(row["State_ID"]).strip(),
                plant_state=str(row["Plant_State"]).strip(),
                process_area=str(row["Process_Area"]).strip(),
                description=str(row["Description"]).strip(),
                typical_duration_min=int(row["Typical_Duration_Min"]),
                occurrence_probability_pct=prob,
                expected_risk_level=str(row["Expected_Risk_Level"]).strip(),
                primary_cause=str(row["Primary_Cause"]).strip() if pd.notna(row["Primary_Cause"]) else "",
                key_sensors_affected=str(row["Key_Sensors_Affected"]).strip() if pd.notna(row["Key_Sensors_Affected"]) else "",
                operational_context=str(row["Operational_Context"]).strip() if pd.notna(row["Operational_Context"]) else "",
                ai_purpose=str(row["AI_Purpose"]).strip() if pd.notna(row["AI_Purpose"]) else ""
            )
            self.states[state.state_id] = state
        logger.debug("Loaded %d operating states.", len(self.states))

    def _load_profiles(self, xls: pd.ExcelFile) -> None:
        df = pd.read_excel(xls, "Operating State Profiles| State")
        self.profiles.clear()
        df = df.dropna(subset=['State_ID'])
        
        for _, row in df.iterrows():
            try:
                min_val = float(row["Normal_Min"])
            except (ValueError, TypeError):
                min_val = str(row["Normal_Min"]).strip()

            try:
                max_val = float(row["Normal_Max"])
            except (ValueError, TypeError):
                max_val = str(row["Normal_Max"]).strip()

            prof = OperatingProfile(
                state_id=str(row["State_ID"]).strip(),
                feature_name=str(row["Feature_Name"]).strip(),
                normal_min=min_val,
                normal_max=max_val,
                trend=str(row["Trend"]).strip(),
                distribution=str(row["Distribution"]).strip(),
                data_type=str(row["Data_Type"]).strip(),
                notes=str(row["Notes"]).strip() if pd.notna(row["Notes"]) else ""
            )
            state_id = prof.state_id
            if state_id not in self.profiles:
                self.profiles[state_id] = {}
            self.profiles[state_id][prof.feature_name] = prof
        logger.debug("Loaded operating profiles for %d states.", len(self.profiles))

    def get_equipment(self, eq_id: str) -> Optional[Equipment]:
        """Looks up an equipment object by Equipment ID."""
        return self.equipments.get(eq_id)

    def get_sensor(self, tag_id: str) -> Optional[Sensor]:
        """Looks up a sensor definition by Tag ID."""
        return self.sensors.get(tag_id)

    def get_profile(self, state_id: str, feature_name: str) -> Optional[OperatingProfile]:
        """Retrieves profile ranges for a feature under a specific plant state."""
        return self.profiles.get(state_id, {}).get(feature_name)
