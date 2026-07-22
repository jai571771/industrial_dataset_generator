"""Real-time Inference Engine for the Industrial Safety Intelligence Platform.

Loads serialized preprocessing artifacts and the trained XGBoost model to perform
single-step risk predictions on raw SCADA telemetry.
"""

import json
import logging
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

logger = logging.getLogger("inference_engine")


class InferenceEngine:
    """Loads model artifacts and handles real-time single-sample inference."""

    def __init__(self, models_dir: str = None) -> None:
        """Initializes the InferenceEngine and loads serialized assets.

        Args:
            models_dir: Directory containing preprocessing and model files.
        """
        project_root = Path(__file__).resolve().parent.parent
        if models_dir is None:
            self.models_dir = project_root / "models" / "preprocessing"
        else:
            self.models_dir = Path(models_dir)

        logger.info("Loading InferenceEngine artifacts from %s...", self.models_dir)

        # 1. Load pipeline configuration
        with open(self.models_dir / "pipeline_config.json", "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.cat_cols = self.config["categorical_columns"]
        self.bool_cols = self.config["boolean_columns"]
        self.num_cols = self.config["numeric_columns"]

        # 2. Load encoder and scaler
        self.encoder = joblib.load(self.models_dir / "encoder.pkl")
        self.scaler = joblib.load(self.models_dir / "scaler.pkl")

        # 3. Load selected features list for FeatureSet_B
        with open(self.models_dir / "selected_features.json", "r", encoding="utf-8") as f:
            features_dict = json.load(f)
        self.selected_features = features_dict["FeatureSet_B"]

        # 4. Load trained XGBoost model
        self.model = joblib.load(self.models_dir / "risk_classifier.pkl")

        self.class_names = ["Low", "Medium", "High", "Critical"]
        logger.info("InferenceEngine successfully initialized and loaded.")

    def predict_single(self, raw_telemetry: dict) -> dict:
        """Takes raw SCADA telemetry, preprocesses it, and runs classifier prediction.

        Args:
            raw_telemetry: Dictionary containing raw physical and operational sensor data.

        Returns:
            Dictionary with prediction results, confidence, and class probabilities.
        """
        # Convert dictionary to single-row DataFrame
        df_raw = pd.DataFrame([raw_telemetry])

        # Fill any missing values with fallbacks/medians
        # (For real-time SCADA resilience, fill numeric with 0.0, strings with 'None')
        for col in self.num_cols:
            if col not in df_raw.columns:
                df_raw[col] = 0.0
            else:
                df_raw[col] = pd.to_numeric(df_raw[col]).fillna(0.0)

        for col in self.cat_cols:
            if col not in df_raw.columns:
                df_raw[col] = "None"
            else:
                df_raw[col] = df_raw[col].astype(str).fillna("None")

        for col in self.bool_cols:
            if col not in df_raw.columns:
                df_raw[col] = 0
            else:
                df_raw[col] = df_raw[col].astype(int).fillna(0)

        # 1. Transform Categorical features using fitted encoder
        encoded_dfs = []
        if self.cat_cols:
            encoded_arr = self.encoder.transform(df_raw[self.cat_cols])
            encoded_names = self.encoder.get_feature_names_out(self.cat_cols)
            encoded_df = pd.DataFrame(encoded_arr, columns=encoded_names, index=df_raw.index)
            encoded_dfs.append(encoded_df)

        # 2. Add Boolean features as integers
        bool_df = df_raw[self.bool_cols].astype(int)
        encoded_dfs.append(bool_df)

        # 3. Transform Numeric features using fitted scaler
        if self.num_cols:
            scaled_arr = self.scaler.transform(df_raw[self.num_cols])
            scaled_df = pd.DataFrame(scaled_arr, columns=self.num_cols, index=df_raw.index)
            encoded_dfs.append(scaled_df)

        # Combine processed features
        df_processed = pd.concat(encoded_dfs, axis=1)

        # 4. Align features with FeatureSet_B
        # Ensure all columns in FeatureSet_B are present (fill missing with 0.0)
        # Drop columns not in FeatureSet_B
        aligned_features = []
        for col in self.selected_features:
            if col in df_processed.columns:
                aligned_features.append(df_processed[col])
            else:
                aligned_features.append(pd.Series(0.0, index=df_raw.index, name=col))

        df_aligned = pd.concat(aligned_features, axis=1)

        # 5. Run prediction
        prob = self.model.predict_proba(df_aligned)[0]
        pred_idx = int(np.argmax(prob))
        predicted_class = self.class_names[pred_idx]
        confidence = float(prob[pred_idx])

        probabilities = {self.class_names[i]: float(prob[i]) for i in range(len(self.class_names))}

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Basic validation
    try:
        engine = InferenceEngine()
        logger.info("Loaded engine successfully.")
    except Exception as e:
        logger.error("Failed to load engine: %s", str(e))
