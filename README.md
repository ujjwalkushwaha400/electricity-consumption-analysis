# Electricity Consumption Analysis

A6 project for **Data Analysis and Data Visualization** (Vivekananda Global University).

Analysis of three years (2023-2025) of daily electricity consumption across four sectors
(Residential, Commercial, Industrial, Agricultural) using Python: data cleaning (IQR outliers,
interpolation), descriptive statistics, 8 visualizations, temperature correlation and a
6-month trend + seasonality forecast. The dataset is synthetic.

## Team
- Ujjwal Kumar (24CSA2BC069)
- Vishal Kr. Sharma (24CSA2BC072)
- Swati Kumari (24CSA2BCO68)

Guided by: Mr. Zahid Ahmed

## Run
```bash
pip install -r requirements.txt
python electricity_analysis.py
```
This regenerates the CSV files, `chart_1..8.png`.

## Structure
- `electricity_analysis.py` - complete analysis script
- `data/` - raw, cleaned and summary-statistics CSVs
- `charts/` - the 8 charts
