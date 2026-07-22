# Feature Selection Report

This report summarizes the multi-criteria ranking approach combining variance, correlation, mutual information, and ensemble (Random Forest, Extra Trees) importances.

## Top 15 Ranked Features
| Rank | Feature Name | Avg Rank | Variance | Spearman Correlation | Mutual Information | RF Importance |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `CO_CO_roll_avg_15` | 14.20 | 477.464 | 0.406 | 0.495 | 0.0451 |
| 2 | `CO_CO_roll_avg_30` | 22.40 | 593.553 | 0.406 | 0.489 | 0.0267 |
| 3 | `CO_CO` | 26.80 | 478.561 | 0.394 | 0.440 | 0.0343 |
| 4 | `CO_CO_roll_avg_5` | 30.40 | 447.353 | 0.405 | 0.488 | 0.0049 |
| 5 | `BF_Gas_Pressure_roll_avg_30` | 32.60 | 221.366 | 0.115 | 0.312 | 0.0832 |
| 6 | `CO_Gas_Pressure_roll_avg_30` | 33.00 | 12.717 | 0.390 | 0.461 | 0.0275 |
| 7 | `BF_H2_roll_avg_30` | 33.20 | 463.725 | 0.291 | 0.324 | 0.0044 |
| 8 | `BF_Blast_Flow_roll_avg_15` | 33.20 | 8.050 | 0.502 | 0.551 | 0.0166 |
| 9 | `CO_Gas_Pressure_roll_avg_15` | 33.80 | 9.618 | 0.385 | 0.464 | 0.0217 |
| 10 | `BF_Top_Temperature_roll_avg_30` | 34.20 | 73.694 | 0.023 | 0.774 | 0.0536 |
| 11 | `BF_Blast_Flow_roll_avg_30` | 35.00 | 6.870 | 0.513 | 0.569 | 0.0381 |
| 12 | `CO_NH3_roll_avg_15` | 35.80 | 84.959 | 0.035 | 0.489 | 0.0185 |
| 13 | `BF_Top_Temperature_roll_avg_15` | 36.00 | 251.226 | 0.021 | 0.685 | 0.0233 |
| 14 | `BF_H2_roll_avg_15` | 36.20 | 314.007 | 0.290 | 0.309 | 0.0082 |
| 15 | `Worker_Exposure_Index` | 36.80 | 0.419 | 0.801 | 0.678 | 0.0225 |

## Feature Set Configurations
- **Feature Set A (Full)**: includes all 163 transformed columns. Suitable for offline analysis.
- **Feature Set B (Medium)**: includes top 80 features. Represents the balanced optimal trade-off.
- **Feature Set C (Compact)**: includes top 45 features. Optimized for high-frequency low-latency SCADA controllers.