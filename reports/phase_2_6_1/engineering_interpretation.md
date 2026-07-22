# Industrial Engineering Interpretation Report

This report analyzes the physical and operational significance of the features driving the final certified XGBoost classifier.

## 1. Top 20 Predictor Analysis
The top predictors represent the physical, thermal, and chemical interactions of the integrated steel plant:

| Rank | Feature Name | Spearman Corr | Gini Importance | Process Safety Significance |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `BF_CO_roll_avg_5` | 0.0299 | 0.0618 | Primary process variable. |
| 2 | `BF_Top_Temperature_roll_avg_30` | 0.0231 | 0.0580 | Key thermal indicator. |
| 3 | `CO_Gas_Pressure` | 0.3544 | 0.0509 | Gas density deviation. |
| 4 | `CO_CO_roll_avg_5` | 0.4031 | 0.0504 | Maintenance safety constraint. |
| 5 | `BF_Gas_Pressure_roll_avg_30` | 0.1174 | 0.0480 | Process stability deviation. |

## 2. Dominant Learning Sources
- **Physical Sensors**: Dominates feature importance. Features like `BF_CO`, `BF_H2`, `CO_CO`, `CO_NH3` and their rolling averages drive the classification boundaries.
- **Metadata Features in Top 20**: Found **0** metadata features: [].
- **Derived Variables**: `Gas_Risk_Index` and `Worker_Exposure_Index` provide valid physical-context aggregation without target feedback loops.

## 3. Physical Separability Conclusion
The model relies on genuine physical process indicators rather than metadata shortcuts. The near-perfect classification performance represents the clean, noise-free, highly separated states of the simulator, proving that the underlying industrial process is highly learnable from raw physical measurements.