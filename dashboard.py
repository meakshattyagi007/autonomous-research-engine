"""
dashboard.py

Root-level launcher for the Multi-Agent Research Engine Streamlit Dashboard.
"""

from __future__ import annotations

import sys
import subprocess
from pathlib import Path


def main() -> None:
    # Resolve the path to the app.py file
    app_path = Path(__file__).resolve().parent / "app" / "dashboard" / "app.py"

    # Run Streamlit command using active interpreter
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_path)]

    # Pass any other args given to this script
    if len(sys.argv) > 1:
        cmd.extend(sys.argv[1:])

    print(f"Launching Streamlit Dashboard from: {app_path}")
    print(f"Running command: {' '.join(cmd)}")

    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    except Exception as e:
        print(f"Failed to start dashboard: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
