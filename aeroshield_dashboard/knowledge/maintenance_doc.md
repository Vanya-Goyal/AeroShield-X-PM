# Turbofan Predictive Maintenance Knowledge

## Remaining Useful Life

Remaining Useful Life (RUL) represents the estimated number of operating cycles remaining before an engine reaches a failure condition.
A low predicted RUL indicates increased maintenance urgency.

## Maintenance Risk & Operational Action Rules

- **RUL above 60 cycles**: Low risk. Continue normal operation and routine flight line monitoring.
- **RUL between 30 and 60 cycles**: Medium risk. Schedule preventive maintenance inspection during next planned A-check (within 25 cycles).
- **RUL between 10 and 30 cycles**: High risk. Prioritize maintenance inspection within 10 cycles. Restrict peak cruise TRA by 5.5% to mitigate low-pressure turbine thermal creep.
- **RUL below 10 cycles**: Critical risk. Immediate maintenance assessment and grounding recommended within 24 hours. Immediate thrust derate by 12% for ferry flight to overhaul facility.

## Predictive Maintenance Protocol

Predictive maintenance uses sensor measurements and historical operating behavior to estimate equipment degradation and remaining useful life.
The ML model prediction provides decision-support information and must be reviewed alongside certified engineering procedures.

## Maintenance Decision Matrix

When predicted RUL becomes low, maintenance teams should review relevant sensor trends, historical behavior, operating conditions, and applicable maintenance procedures before taking action.

## Sensor-Based Diagnosis

A sensor with a strong model contribution (high SHAP value) should be investigated as a key indicator associated with the predicted degradation pattern. Model explainability highlights key degradation signals across time-series windows.

## Important Safety Note

Machine-learning predictions are decision-support information. Actual maintenance actions must follow applicable engineering, manufacturer, regulatory, and safety procedures.
