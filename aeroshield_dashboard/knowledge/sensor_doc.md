# Turbofan Sensor Interpretation & Diagnostic Guide

## Sensor Measurements

Turbofan datasets contain time-series telemetry associated with temperatures, pressures, rotational speeds, and bleed flows:
- **sensor_11 (HPC Outlet Temp / T30)**: High-Pressure Compressor outlet temperature. Dominant indicator of compressor thermal degradation when SHAP value is strongly negative.
- **sensor_3 (HPC Temp / T24)**: High-Pressure Compressor inlet/mid-stage temperature. High values indicate efficiency loss across compressor stages.
- **sensor_17 (Bleed Enthalpy / HPT Bleed)**: High-Pressure Turbine bleed enthalpy. Anomaly indicates turbine cooling airflow restriction or seal leakage.
- **sensor_12 (LPT Speed / Nc)**: Physical core speed / Low-Pressure Turbine rotational velocity. Variance reflects turbine power transfer imbalance.
- **sensor_2 (LPC Outlet Temp / T2)**: Low-Pressure Compressor outlet temperature. Indicates fan and LPC stage thermal efficiency.
- **sensor_4 (LPT Outlet Temp / T50)**: Low-Pressure Turbine outlet temperature. Key marker for exhaust gas over-temperature events.
- **sensor_7 (HPC Outlet Press / Ps30)**: High-Pressure Compressor static pressure. Pressure drop signifies compressor stall margin erosion.

## Sensor Trends & Feature Engineering

Useful diagnostic characteristics include:
- Current or last observed sensor reading
- Moving average over a recent 30-cycle window
- Standard deviation and signal variance
- Temporal slope (rate of change over operating cycles)

## Sensor Slope & Degradation Signals

A strong positive or negative slope describes how a sensor measurement changes over time. Divergence from nominal baseline curves indicates accelerating component wear.

## SHAP Explainability Interpretation

SHAP (SHapley Additive exPlanations) values describe how individual sensor features influenced the ML model's prediction:
- **Positive SHAP value**: Feature pushed the model prediction toward higher RUL (healthy state).
- **Negative SHAP value**: Feature pushed the model prediction toward lower RUL (degraded state).
- **Absolute SHAP Impact**: Magnitude of influence ranking sensor importance.
