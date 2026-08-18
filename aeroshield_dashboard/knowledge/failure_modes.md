# Turbofan Degradation and Failure Modes

## General Engine Degradation

Engine degradation appears as progressive, coupled changes across multiple sensor measurements rather than isolated single-point faults:
- **HPC Thermal Creep & Stator Blade Wear**: Manifests as elevated HPC Outlet Temperature (`sensor_11`, `sensor_3`) and reduced compressor pressure ratio (`sensor_7`).
- **Turbine Blade Erosion & Thermal Barrier Coating Loss**: Results in elevated LPT Outlet Temperature (`sensor_4`) and altered bleed enthalpy (`sensor_17`).
- **Bearing Wear & Seal Leakage**: Reflected in physical speed variance (`sensor_12`) and increased vibration/temperatures.

## Warning Patterns for Failure Escalation

Potential warning patterns requiring immediate engineering assessment:
- Persistent upward or downward drift in sensor baseline levels over 10 consecutive cycles
- Simultaneous temperature spikes in HPC (`sensor_11`) and LPT (`sensor_4`)
- Accelerating negative SHAP feature attributions on core thermal sensors
- Rapid decrease in predicted Remaining Useful Life (RUL) below 15 cycles

## Recommended Maintenance Action Matrix

When multiple degradation indicators are present:
1. **Verify RUL Forecast**: Check consensus across XGBoost, Transformer, and LSTM models.
2. **Inspect Top SHAP Sensors**: Conduct targeted borescope inspection on components corresponding to top negative SHAP features (e.g., HPC stage inspection for `sensor_11`).
3. **Execute Prescriptive Derate**: Apply operational thrust derating to prevent in-flight shutdown during ferry flights.
4. **Schedule Overhaul**: Plan component tear-down during nearest available maintenance window to avoid unscheduled engine removal costs.
