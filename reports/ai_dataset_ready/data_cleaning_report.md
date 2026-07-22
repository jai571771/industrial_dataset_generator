# Data Cleaning Report

## Summary Statistics
- **Initial Column Count**: 193
- **Columns with Missing Values**: 3
- **Constant Columns Dropped**: 14

## Details of Missing Values & Imputation
| Column | Null Count | Imputation Strategy |
| :--- | :---: | :--- |
| `Permit_Type` | 32196 | Imputed with column median |
| `Event_ID` | 20000 | Imputed with column median |
| `Event_Phase` | 20000 | Imputed with column median |