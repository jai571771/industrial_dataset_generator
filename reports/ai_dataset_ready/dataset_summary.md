# Dataset Summary Report

## Source Dataset Specifications
- **Filename**: `industrial_safety_dataset_3.0.csv`
- **Total Row Count**: 50,000
- **Total Column Count**: 193
- **In-Memory Size**: 106.65 MB
- **Target Variable**: `Future_Risk_Level` (Multiclass: Low, Medium, High, Critical)

## Data Preparation & Leakage Filtering
- **Target Leakage Variables Removed**: 22 columns
  - Excluded Safety_Index, Compound_Risk_Score, and Rule_R001 through Rule_R020.
- **Cleaned Features Count**: 163 features

## Feature Partition Subsets Created
- **FeatureSet_A (Full Set)**: 163 features (All remaining variables)
- **FeatureSet_B (Medium Set)**: 80 features (Top ranked predictors)
- **FeatureSet_C (Compact Set)**: 45 features (Optimized for Edge SCADA inference)

## Class Splits (Stratified)
The training, validation, and test splits maintain identical class ratios (70% Train, 15% Validation, 15% Test).