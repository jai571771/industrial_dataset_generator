"""Benchmark module for the Industrial AI Dataset Preparation pipeline.

This module trains and benchmarks multiple baseline ML models on Feature Sets A, B, and C
using specialized industrial safety metrics.
"""

import sys
import os
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier

# Try importing LightGBM and CatBoost dynamically
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import catboost as cb
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

# Setup logger
logger = logging.getLogger("pipeline.benchmark")


class DatasetBenchmarker:
    """Trains and compares models on Feature Sets A, B, and C."""

    def __init__(
        self,
        data_dir: str = "data/processed",
        reports_dir: str = "reports/ai_dataset_ready"
    ) -> None:
        """Initializes the DatasetBenchmarker.

        Args:
            data_dir: Root directory containing processed dataset partitions.
            reports_dir: Folder to save benchmark report files.
        """
        self.data_dir = Path(data_dir)
        self.reports_dir = Path(reports_dir)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        self.feature_sets = ["FeatureSet_A", "FeatureSet_B", "FeatureSet_C"]
        self.results_list: List[Dict[str, Any]] = []

        logger.info("DatasetBenchmarker initialized. Models supported: LR, DT, RF, ET, XGB, LGB=%s, CAT=%s", HAS_LGB, HAS_CAT)

    def run_benchmarks(self) -> pd.DataFrame:
        """Runs baseline model training and evaluation across all feature sets."""
        for set_name in self.feature_sets:
            logger.info("Starting benchmarking for feature set: %s...", set_name)
            
            # Load partitions
            set_folder = self.data_dir / set_name
            if not set_folder.exists():
                logger.error("Data partition folder %s does not exist. Skipping...", set_folder)
                continue

            try:
                X_train = pd.read_csv(set_folder / "X_train.csv")
                X_val = pd.read_csv(set_folder / "X_valid.csv")
                y_train = pd.read_csv(set_folder / "y_train.csv").values.ravel()
                y_val = pd.read_csv(set_folder / "y_valid.csv").values.ravel()
            except Exception as e:
                logger.error("Failed to load partitions for %s: %s", set_name, str(e))
                continue

            # Define models to train
            models: Dict[str, Any] = {
                "Logistic_Regression": LogisticRegression(max_iter=200, random_state=42, n_jobs=-1),
                "Decision_Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
                "Random_Forest": RandomForestClassifier(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1),
                "Extra_Trees": ExtraTreesClassifier(n_estimators=50, max_depth=8, random_state=42, n_jobs=-1),
                "XGBoost": XGBClassifier(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1, eval_metric="mlogloss")
            }

            if HAS_LGB:
                models["LightGBM"] = lgb.LGBMClassifier(n_estimators=50, max_depth=6, random_state=42, n_jobs=-1, verbosity=-1)
            if HAS_CAT:
                models["CatBoost"] = cb.CatBoostClassifier(iterations=50, depth=6, random_state=42, verbose=0, thread_count=-1)

            for model_name, model in models.items():
                logger.info("Training %s on %s (features=%d)...", model_name, set_name, X_train.shape[1])
                
                # Measure training time
                t_start = time.time()
                model.fit(X_train, y_train)
                fit_time = time.time() - t_start

                # Measure inference time
                t_inf_start = time.time()
                y_pred = model.predict(X_val)
                inf_time = time.time() - t_inf_start
                
                # Predict probabilities for ROC AUC
                y_prob = model.predict_proba(X_val)

                # Compute standard classification metrics
                acc = accuracy_score(y_val, y_pred)
                prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(y_val, y_pred, average="macro", zero_division=0)
                prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(y_val, y_pred, average="weighted", zero_division=0)

                # Multiclass ROC AUC (One-vs-Rest)
                try:
                    auc_val = roc_auc_score(y_val, y_prob, multi_class="ovr")
                except Exception:
                    auc_val = 0.5

                # Compute Critical Recall (Recall specifically for class 3 = 'Critical')
                # Map target classes back: Low: 0, Medium: 1, High: 2, Critical: 3
                crit_mask = (y_val == 3)
                if crit_mask.sum() > 0:
                    crit_recall = float((y_pred[crit_mask] == 3).sum() / crit_mask.sum())
                else:
                    crit_recall = 0.0

                # Compute Industrial Safety FNR (False Negative Rate)
                # A false negative in safety means predicting a lower risk than actual
                actual_hazard_mask = (y_val > 0)
                safety_fn = ((y_pred < y_val) & actual_hazard_mask).sum()
                safety_tp_fn = actual_hazard_mask.sum()
                fnr = float(safety_fn / safety_tp_fn) if safety_tp_fn > 0 else 0.0

                # Approximate Model Size in KB (using memory usage footprint of prediction)
                model_size_kb = float(sys.getsizeof(model)) / 1024.0

                self.results_list.append({
                    "Feature_Set": set_name,
                    "Model_Name": model_name,
                    "Feature_Count": X_train.shape[1],
                    "Accuracy": float(acc),
                    "Precision_Macro": float(prec_macro),
                    "Recall_Macro": float(rec_macro),
                    "F1_Macro": float(f1_macro),
                    "F1_Weighted": float(f1_w),
                    "Critical_Recall": float(crit_recall),
                    "False_Negative_Rate": float(fnr),
                    "ROC_AUC": float(auc_val),
                    "Fit_Time_Sec": float(fit_time),
                    "Inference_Time_Sec": float(inf_time),
                    "Model_Size_KB": model_size_kb
                })

        results_df = pd.DataFrame(self.results_list)
        results_df.to_csv(self.reports_dir / "benchmark_results.csv", index=False)
        logger.info("Baseline benchmarks completed. Saved results to benchmark_results.csv.")
        return results_df

    def compute_industrial_scores(self, results_df: pd.DataFrame) -> pd.DataFrame:
        """Computes the Industrial Safety Score for each feature set and recommends the best.

        Formula:
        Industrial Safety Score = 0.40 * Critical_Recall + 0.30 * F1_Macro + 0.20 * (1 - False_Negative_Rate) + 0.10 * Inference_Score
        """
        logger.info("Computing Industrial Safety Scores for feature selection selection...")
        if results_df.empty:
            return pd.DataFrame()

        # Compute Inference Score
        max_inf = results_df["Inference_Time_Sec"].max()
        if max_inf > 0:
            results_df["Inference_Score"] = 1.0 - (results_df["Inference_Time_Sec"] / max_inf)
        else:
            results_df["Inference_Score"] = 1.0

        # Calculate Industrial Safety Score
        results_df["Industrial_Safety_Score"] = (
            0.40 * results_df["Critical_Recall"] +
            0.30 * results_df["F1_Macro"] +
            0.20 * (1.0 - results_df["False_Negative_Rate"]) +
            0.10 * results_df["Inference_Score"]
        ) * 100.0

        # Group by feature set to find the average score across models
        grouped = results_df.groupby("Feature_Set").agg({
            "Industrial_Safety_Score": "mean",
            "Critical_Recall": "mean",
            "F1_Macro": "mean",
            "False_Negative_Rate": "mean",
            "Inference_Time_Sec": "mean",
            "Feature_Count": "first"
        }).reset_index().sort_values(by="Industrial_Safety_Score", ascending=False)

        grouped.to_csv(self.reports_dir / "industrial_score.csv", index=False)
        logger.info("Industrial Safety Scores calculated and saved to industrial_score.csv.")
        return grouped


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Verification stub
    bm = DatasetBenchmarker(data_dir="data/test", reports_dir="reports/test")
    # Stub test code
