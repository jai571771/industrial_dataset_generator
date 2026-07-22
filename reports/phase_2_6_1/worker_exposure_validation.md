# Worker Exposure Index Validation Report

## 1. Feature Description
`Worker_Exposure_Index` represents the safety exposure risk score of operators present in active plant areas.

## 2. Complete Dependency Graph Tracing
The index calculation is defined as follows:
```python
worker_exposure_index = min(100.0, worker_factor + ppe_factor + cctv_factor + gas_contrib)
```
Where the dependencies are:
- `worker_factor` depends only on **`Worker_Count`** (Physical Process tag).
- `ppe_factor` depends only on **`PPE_Compliance`** (Operational context).
- `cctv_factor` depends only on **`CCTV_Event`** (Vision safety indicator).
- `gas_contrib` depends on **`BF_State_ID`** and **`Gas_Risk_Index`**.
- `Gas_Risk_Index` is calculated exclusively from physical gas measurements: **`BF_CO`**, **`BF_H2`**, **`CO_CO`**, and **`CO_NH3`**.

```
Worker_Count ──────────────┐
PPE_Compliance ────────────┼───► Worker_Exposure_Index
CCTV_Event ────────────────┤
Gas Sensors (CO/H2/NH3) ───┘
```

## 3. Future-Derived Dependency Audit
- **Future_Risk_Level**: NO dependency.
- **Compound_Risk_Score**: NO dependency.
- **Safety_Index**: NO dependency.
- **Rule Outputs**: NO dependency.

## 4. Verdict & Justification
**Decision**: **KEEP**
- **Justification**: The variable depends strictly on current-step physical, operational, and environmental parameters. It contains no future information or rule-engine feedback loops.