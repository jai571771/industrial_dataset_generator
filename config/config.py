"""Configuration module for the Synthetic Industrial Data Generation Engine.

This module defines configuration classes using dataclasses, specifying simulation parameters,
data directories, and environment setup for blast furnace and coke oven plant simulations.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any


@dataclass(frozen=True)
class PathConfig:
    """Configures project directories and file locations."""
    # Project Root
    ROOT_DIR: Path = Path(__file__).resolve().parent.parent

    # Source and Config Folders
    SRC_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "src")
    CONFIG_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "config")
    
    # Data Storage Directories
    DATA_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data")
    RAW_DATA_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "raw")
    GENERATED_DATA_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "generated")
    PROCESSED_DATA_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "data" / "processed")
    
    # Excel Register Directory
    EXCEL_DIR: Path = field(default_factory=lambda: Path(__file__).resolve().parent.parent / "excel")
    EXCEL_FILE: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "excel" / "Industrial_Safety_Dataset_Architecture.xlsx"
    )

    def create_directories(self) -> None:
        """Create all required data and metadata folders if they do not exist."""
        for directory in [
            self.RAW_DATA_DIR,
            self.GENERATED_DATA_DIR,
            self.PROCESSED_DATA_DIR,
            self.EXCEL_DIR,
        ]:
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class SimulationConfig:
    """Configures time-series generation properties."""
    START_TIME: str = "2026-07-13T08:00:00"
    RESOLUTION_MINUTES: int = 1
    SEED: int = 42
    
    # Scale parameters
    TOTAL_RECORDS: int = 50000


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Configures feature engineering rolling window sizes and metrics."""
    SHORT_WINDOW_MINUTES: int = 5
    LONG_WINDOW_MINUTES: int = 15
    VERY_LONG_WINDOW_MINUTES: int = 30
    
    # Weights for risk indices calculations
    EQUIPMENT_HEALTH_DECAY_RATE: float = 0.0005
    GAS_RISK_CO_THRESHOLD: float = 50.0  # ppm
    GAS_RISK_H2_THRESHOLD: float = 500.0  # ppm
    
@dataclass
class AppConfig:
    """Global application configuration container."""
    paths: PathConfig = field(default_factory=PathConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    features: FeatureEngineeringConfig = field(default_factory=FeatureEngineeringConfig)

    def __post_init__(self) -> None:
        """Post initialization hook to create paths."""
        self.paths.create_directories()


# Global config instance for import convenience
config = AppConfig()
