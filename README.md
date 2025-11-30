Rescorla–Wagner interactive Streamlit app

How to run:

1. (Optional) Create a virtual environment and activate it.

Python (Windows Powershell):

```powershell
# Create environment
python -m venv .venv
# Activate environment
.\.venv\Scripts\Activate.ps1
# Install dependencies
pip install -r requirements.txt
```

2. Run the app:

```powershell
streamlit run streamlit_app.py
```

Alternative: run using Python wrapper (this runs `streamlit run` in a separate subprocess):

```powershell
python run_streamlit.py
```

What it does:
- Simulates the Rescorla–Wagner learning rule over multiple trials
- Provides adjustable parameters: learning rate, number of trials, reward schedule, etc.
- Realtime plotting with optional per-trial animation
- Uses Plotly for the visualization

Files:
- `rescorla_wagner.py` — model helpers and simulation
- `streamlit_app.py` — the Streamlit interactive app
- `requirements.txt` — pip dependencies

Notes:
- If you have an existing `Rescorla Wagner model.py` file with spaces in its name, the app uses the cleaned-up module `rescorla_wagner.py` instead.
- The streaming animation uses a simple loop and `time.sleep` to give a realtime appearance; adjust delay in the sidebar.
	The application uses a single central Plotly figure with a browser-side animation (Play/Pause controls).
	For very large simulations (> 1000 trials), the animation may be heavy in the browser — use the "Max animation frames" slider in the sidebar to downsample frames and improve responsiveness.

Warning & common error:
- If you run the app directly with `python streamlit_app.py` you may see repeated warnings like:
	"Thread 'MainThread': missing ScriptRunContext!" or a crash with
	"RuntimeError: Runtime instance already exists!"
	This happens because the Streamlit runtime (and session state) is set up by the Streamlit CLI; executing the script directly with `python` will not initialize the runtime correctly.

	Preferred options to run the app without warnings:
	- Use `streamlit run streamlit_app.py` (recommended)
	- Or use the wrapper script: `python run_streamlit.py` which launches the app via the Streamlit CLI in a subprocess

Interactive Mode:
- Use the "Interactive mode" checkbox in the sidebar to switch to live per-trial updates.
- When Interactive Mode is enabled, you will see buttons in the central area: **Reward (1)**, **No reward (0)** and **Punish (-1)**. These apply the selected reward to the next trial and immediately update the plot.
- Use **Undo** if you need to step back one trial.
