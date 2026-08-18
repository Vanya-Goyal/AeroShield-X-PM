# ==============================================================================
# AeroShield X-PM — Dashboard Launcher Utility
# ==============================================================================

import os
import sys
import subprocess

def main():
    print("=" * 60)
    print("  AeroShield X-PM — Turbofan Predictive Maintenance Dashboard")
    print("=" * 60)

    dashboard_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(dashboard_dir)

    print("\n[+] Launching AeroShield Streamlit Dashboard on http://localhost:8501 ...")
    cmd = [sys.executable, "-m", "streamlit", "run", "app.py"]
    subprocess.run(cmd)

if __name__ == "__main__":
    main()
