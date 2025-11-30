"""
Simple wrapper to launch the Streamlit application using a subprocess.
This avoids running streamlit programmatically inside the same process (which
can cause a "Runtime instance already exists" RuntimeError if streamlit's
runtime is created more than once in the same process).

Usage: 
  python run_streamlit.py

This will launch the Streamlit CLI in a separate process and open
`streamlit_app.py` using your current Python environment.
"""

import sys
import subprocess
import os

script = os.path.join(os.path.dirname(__file__), "streamlit_app.py")
cmd = [sys.executable, "-m", "streamlit", "run", script]

print("Launching Streamlit using:", " ".join(cmd))
try:
  res = subprocess.run(cmd)
  # Propagate the exit code of the Streamlit CLI if non-zero
  if res.returncode != 0:
    print(f"Streamlit exited with code {res.returncode}; check the output above for errors.")
  sys.exit(res.returncode)
except FileNotFoundError:
  print("`streamlit` module not found in the current Python environment. Please install requirements with `pip install -r requirements.txt` and try again.")
  sys.exit(1)
except Exception as e:
  print("Failed to launch Streamlit:", e)
  sys.exit(1)
