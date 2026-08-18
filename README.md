# AeroShield X-PM ✈️
### Explainable & Prescriptive Predictive Maintenance for Turbofan Engines

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-NASA%20C--MAPSS-0072C6.svg)](https://data.nasa.gov/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AeroShield X-PM** is an end-to-end aerospace predictive maintenance framework designed to predict the **Remaining Useful Life (RUL)** of commercial turbofan engines, explain model predictions using **Explainable AI (SHAP)**, detect early anomaly signals, and provide **prescriptive operational guidance** to prevent unscheduled engine failures.

---

## 🌟 Key Features

1. **Multi-Model RUL Prediction Ensembles**:
   - **Transformer RUL Model**: Attention-based sequential modeling capturing long-term sensor trend dependencies.
   - **LSTM Sequence Model**: Recurrent neural network for sequential telemetry progression.
   - **XGBoost Regressor**: Gradient boosted decision trees trained on engineered rolling telemetry features.

2. **Explainable AI (XAI)**:
   - **SHAP (SHapley Additive exPlanations)** decomposition identifying exact sensor contributions (e.g., HPC Outlet Temp `T30`, LPT Outlet Temp `T50`, Static Pressure `Ps30`) to degradation.

3. **Anomaly Detection**:
   - Health Index calculation ($0-100\%$) paired with Isolation Forest anomaly scoring to catch subtle multi-sensor degradation anomalies before threshold breach.

4. **Prescriptive Maintenance Engine**:
   - Translates model RUL predictions into **actionable maintenance procedures** (e.g., borescope inspection schedules, HPC stator blade replacements).
   - Recommends **prescriptive operational workarounds** (e.g., thrust derating during climb to extend buffer cycles).
   - Estimates **cost and downtime savings** ($) achieved by preventing in-flight shutdowns.

5. **Aerospace Blue Dynamic UI Dashboard**:
   - **Zero-Dependency Web Dashboard** (`HTML5`/`CSS3`/`JavaScript`/`Chart.js`) with glassmorphism dark aesthetic, SVG radial RUL gauge, live telemetry sliders, and dynamic charts.
   - **Streamlit Python Dashboard** (`app.py`) for direct PyTorch model inference.

---

## 📁 Repository Structure

```
AeroShield/
├── AeroShield_X_PM_PROFESSIONAL_BLUE_UI_FIXED (1).ipynb   # Primary Notebook (Preprocessing, Training, Evaluation)
├── AeroShield_X_PM.ipynb                                  # Core Notebook Pipeline
│
├── aeroshield_dashboard/                                  # Dynamic UI Dashboard Application
│   ├── index.html                                         # Interactive Web Dashboard UI
│   ├── styles.css                                         # Aerospace Blue Glassmorphism Stylesheet
│   ├── dashboard.js                                       # Real-time Simulation & Chart Controller
│   ├── app.py                                             # Streamlit PyTorch Application
│   └── run_dashboard.py                                   # One-Click Dashboard Launcher
│
├── data/                                                  # NASA C-MAPSS Dataset
│   ├── train_FD001.txt - train_FD004.txt                  # Training Telemetry Sets
│   ├── test_FD001.txt - test_FD004.txt                    # Testing Telemetry Sets
│   ├── RUL_FD001.txt - RUL_FD004.txt                      # Ground Truth RUL Labels
│   └── Damage Propagation Modeling.pdf                    # NASA Dataset Documentation
│
└── README.md                                              # Project Documentation
```

---

## 📊 Dataset Overview (NASA C-MAPSS)

The framework is benchmarked on the **NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)** dataset:

| Sub-dataset | Operating Conditions | Fault Modes | Engine Units |
| :--- | :--- | :--- | :--- |
| **FD001** | 1 (Sea Level) | HPC Degradation | 100 Train / 100 Test |
| **FD002** | 6 Operating Modes | HPC Degradation | 260 Train / 259 Test |
| **FD003** | 1 (Sea Level) | HPC & Fan Degradation | 100 Train / 100 Test |
| **FD004** | 6 Operating Modes | HPC & Fan Degradation | 249 Train / 248 Test |

### Primary Telemetry Features
- **Operating Settings (1–3)**: Altitude, Mach Number, TRA.
- **Key Sensors**:
  - `s2` (T24): Total temperature at LPC outlet
  - `s3` (T30): Total temperature at HPC outlet
  - `s4` (T50): Total temperature at LPT outlet
  - `s7` (P30): Total pressure at HPC outlet
  - `s8` (Nf): Physical fan speed
  - `s9` (Nc): Physical core speed
  - `s11` (Ps30): Static pressure at HPC outlet
  - `s12` (phi): Ratio of fuel flow to Ps30
  - `s14` (NRc): Corrected core speed
  - `s21` (W32): Low pressure turbine coolant bleed

---

## 🚀 How to Run the Project

### Step 1: Environment & Dependencies Setup
Open your terminal/command prompt and clone the repository or navigate to the project directory:

```bash
cd AeroShield
```

Install all required Python packages:
```bash
pip install torch torchvision torchaudio xgboost streamlit plotly scikit-learn matplotlib pandas numpy
```

---

### Step 2: Running Model Training & Notebook Pipeline
To train models (Transformer, LSTM, XGBoost), perform SHAP XAI calculations, or inspect data preprocessing:

1. Launch Jupyter Notebook or VS Code:
   ```bash
   jupyter notebook "AeroShield_X_PM_PROFESSIONAL_BLUE_UI_FIXED (1).ipynb"
   ```
2. Run cells sequentially to load the NASA C-MAPSS telemetry dataset (`data/`), train the neural network models, and generate evaluation plots.

---

### Step 3: Running the Interactive UI Dashboard

You can run the interactive dashboard in three different ways:

#### 🔹 Method A: One-Click Web Dashboard (Recommended)
Run the launcher script to start a local HTTP server and open the web dashboard:
```bash
python aeroshield_dashboard/run_dashboard.py 1
```
> **URL**: Open [http://localhost:8501](http://localhost:8501) in your browser.

#### 🔹 Method B: Direct Browser Opening (Zero-Dependency)
You do not need to start any server! Simply double-click or open the file in any browser:
```text
aeroshield_dashboard/index.html
```

#### 🔹 Method C: Streamlit PyTorch Dashboard
To run the Streamlit dashboard powered by PyTorch inference:
```bash
python aeroshield_dashboard/run_dashboard.py 2
```
or directly via Streamlit:
```bash
streamlit run aeroshield_dashboard/app.py
```

---

### Step 4: Verification Check
To verify that your Python environment and model dependencies are properly installed:
```bash
python -c "import os; os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'; import torch, xgboost, streamlit; print('✓ Environment setup complete! PyTorch version:', torch.__version__)"
```

---

## ⚙️ Windows Troubleshooting

### Resolving `OSError: [WinError 1114]` on PyTorch Import
If you encounter `OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed` when importing PyTorch in Windows/Jupyter:

Add the Intel OpenMP environment override before importing `torch`:
```python
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
```

If using a laptop with switchable graphics (Intel/AMD + NVIDIA), set `python.exe` graphics preference to **"High performance"** in **Windows Graphics Settings**.

---

## 📜 License
This project is released under the **MIT License**.
