"""
Streamlit interactive Rescorla–Wagner simulator.

Usage:
    streamlit run streamlit_app.py

This app uses the functions from rescorla_wagner.py to run simulations.
"""
import streamlit as st
import plotly.graph_objs as go
from rescorla_wagner import simulate_rescorla_wagner, build_reward_schedule, rescorla_wagner_update
import math
from typing import Tuple
 

st.set_page_config(page_title="Rescorla–Wagner simulator", layout="wide")

st.title("Rescorla–Wagner Model — Interactive Simulator")

# Sidebar inputs
with st.sidebar.expander("Simulation Parameters", expanded=True):
    n_trials = st.slider("Number of trials", min_value=10, max_value=5000, value=100, step=10)
    learning_rate = st.slider("Learning rate (alpha)", min_value=0.0, max_value=1.0, value=0.1, step=0.01)
    initial_V = st.number_input("Initial associative strength (V0)", value=0.0, step=0.1, format="%f")
    seed = st.number_input("Random seed (optional)", value=42, step=1)

    schedule_type = st.selectbox("Reward schedule", options=["random", "fixed", "block", "none", "all"], index=0)
    schedule_kwargs = {}

    if schedule_type == "random":
        reward_prob = st.slider("Reward probability (p)", min_value=0.0, max_value=1.0, value=0.5, step=0.01)
        schedule_kwargs["reward_probability"] = reward_prob
    elif schedule_type == "fixed":
        pattern_str = st.text_input("Pattern (comma-separated 0/1)", value="1,0")
        schedule_kwargs["pattern"] = pattern_str
    elif schedule_type == "block":
        block_size = st.number_input("Block size (trials)", min_value=1, value=5, step=1)
        start_rewarded = st.checkbox("Start with rewarded block?", value=True)
        schedule_kwargs["block_size"] = block_size
        schedule_kwargs["start_rewarded"] = start_rewarded

    interactive_mode = st.checkbox("Interactive mode (manual per-trial)", value=False)
    streaming = st.checkbox("Realtime streaming animation (browser-side)", value=True, disabled=interactive_mode)
    delay_ms = st.slider("Delay per trial (ms) — animation frame duration", min_value=0, max_value=1000, value=50, step=10)
    max_frames = st.slider("Max animation frames (downsamples large sims)", min_value=50, max_value=2000, value=400, step=10)
    show_prediction_error = st.checkbox("Show prediction error (PE)" , value=True)
    show_rewards = st.checkbox("Show rewards (markers)", value=True)

    auto_run = st.checkbox("Auto-run when params change", value=True, disabled=interactive_mode)
    # Buttons
    run_button = st.button("Run simulation")
    reset_button = st.button("Reset")

# Session state defaults
if "sim_state" not in st.session_state:
    st.session_state.sim_state = {
        "running": False,
        "results": None,
        "iter": 0,
        "placeholder": None
    }

# Reset handling
if reset_button:
    st.session_state.sim_state = {
        "running": False,
        "results": None,
        "iter": 0,
        "placeholder": None
    }
    # reset interactive state too
    if "interactive" in st.session_state:
        st.session_state.interactive = {
            "enabled": False,
            "V": None,
            "rewards": None,
            "PE": None,
            "trial": 0,
        }
    st.experimental_rerun()

# Interactive session defaults
if "interactive" not in st.session_state:
    st.session_state.interactive = {
        "enabled": False,
        "V": None,
        "rewards": None,
        "PE": None,
        "trial": 0,
    }


# Caching: compute simulation only when parameters change for speed
@st.cache_data(show_spinner=False)
def compute_simulation(n_trials: int, learning_rate: float, initial_V: float, schedule_type: str, schedule_kwargs: Tuple[Tuple[str, object], ...], seed: int):
    # schedule_kwargs is passed as a tuple of (k, v) to make it hashable for caching
    kwargs = dict(schedule_kwargs) if schedule_kwargs is not None else {}
    return simulate_rescorla_wagner(n_trials=n_trials,
                                    learning_rate=learning_rate,
                                    initial_V=initial_V,
                                    reward_schedule=None,
                                    schedule_type=schedule_type,
                                    schedule_kwargs=kwargs,
                                    seed=seed)

# Build schedule kwargs seed
if seed is None:
    schedule_seed = None
else:
    schedule_seed = int(seed)

# Build rewards on demand to show preview
try:
    preview_rewards = build_reward_schedule(n_trials, schedule_type=schedule_type, seed=schedule_seed, **schedule_kwargs)
except Exception as e:
    st.sidebar.error(f"Schedule error: {e}")
    preview_rewards = [0] * n_trials

# Main area: controls and plotting
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Simulation output")
    chart_placeholder = st.empty()

    # If run button pressed, run simulation
    if run_button or auto_run:
        st.session_state.sim_state["running"] = True
        st.session_state.sim_state["iter"] = 0
        # Convert schedule_kwargs to a reproducible key for caching
        kv_tuple = tuple(sorted((k, v) for k, v in schedule_kwargs.items()))
        results = compute_simulation(n_trials=n_trials,
                                     learning_rate=learning_rate,
                                     initial_V=initial_V,
                                     schedule_type=schedule_type,
                                     schedule_kwargs=kv_tuple,
                                     seed=schedule_seed)
        V_values, rewards, pred_errors = results

        st.session_state.sim_state["results"] = {
            "V": V_values,
            "rewards": rewards,
            "PE": pred_errors
        }

    # If results present, display them
    results = st.session_state.sim_state.get("results")
    # Allow use of interactive state instead of precomputed results
    if interactive_mode:
        # initialize interactive arrays if not already
        if st.session_state.interactive["V"] is None or st.session_state.interactive["V_target_n_trials"] != n_trials:
            st.session_state.interactive.update({
                "enabled": True,
                "V": [initial_V],
                "rewards": [],
                "PE": [],
                "trial": 0,
                "V_target_n_trials": n_trials,
            })
        # show results from interactive state
        results = {
            "V": st.session_state.interactive["V"],
            "rewards": st.session_state.interactive["rewards"],
            "PE": st.session_state.interactive["PE"],
        }
    if results is not None:
        V_values = results["V"]
        rewards = results["rewards"]
        pred_errors = results["PE"]

        # Build a single centralized Plotly figure (live update/walkthrough)
        # For very large `n_trials` we downsample frames to avoid creating thousands of frames
        # max_frames is controlled by user via the sidebar; smaller values reduce browser workload
        n = len(V_values)
        step = 1 if n <= max_frames else max(1, math.ceil(n / max_frames))
        frame_indices = list(range(1, n + 1, step))

        # Build plot differently for interactive mode (no animation frames)
        if interactive_mode:
            x = list(range(1, len(V_values) + 1))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=V_values, mode="lines+markers", name="V", line=dict(color="royalblue")))
            # reward markers: split by value
            if show_rewards and len(rewards) > 0:
                xs_pos = [i + 1 for i, r in enumerate(rewards) if r == 1]
                ys_pos = [V_values[i + 1] for i, r in enumerate(rewards) if r == 1]
                xs_neg = [i + 1 for i, r in enumerate(rewards) if r == -1]
                ys_neg = [V_values[i + 1] for i, r in enumerate(rewards) if r == -1]
                xs_zero = [i + 1 for i, r in enumerate(rewards) if r == 0]
                ys_zero = [V_values[i + 1] for i, r in enumerate(rewards) if r == 0]
                if len(xs_pos) > 0:
                    fig.add_trace(go.Scatter(x=xs_pos, y=ys_pos, mode="markers", marker=dict(size=8, color="green"), name="Reward (1)"))
                if len(xs_neg) > 0:
                    fig.add_trace(go.Scatter(x=xs_neg, y=ys_neg, mode="markers", marker=dict(size=8, color="red"), name="Punish (-1)"))
                if len(xs_zero) > 0:
                    fig.add_trace(go.Scatter(x=xs_zero, y=ys_zero, mode="markers", marker=dict(size=6, color="gray"), name="No reward (0)"))
            if show_prediction_error and len(pred_errors) > 0:
                fig.add_trace(go.Bar(x=list(range(1, len(pred_errors) + 1)), y=pred_errors, name="Prediction error", marker_color="orange", opacity=0.4, yaxis="y2"))
            # Show current next-trial as vertical marker
            current_idx = len(rewards) + 1
            fig.update_layout(shapes=[dict(type="line", x0=current_idx, x1=current_idx, yref="paper", y0=0, y1=1, line=dict(color="black", dash="dash"))])
        else:
            # non-interactive: construct animation frames as before
            fig = go.Figure(
                data=[
                    go.Scatter(x=[1], y=[V_values[0]], mode="lines+markers", name="V", line=dict(color="royalblue")),
                ]
            )
            if show_prediction_error and len(pred_errors) > 0:
                fig.add_trace(go.Bar(x=[1], y=[pred_errors[0]], name="Prediction error", marker_color="orange", opacity=0.4, yaxis="y2"))
            if show_rewards and len(rewards) > 0:
                reward_y0 = [V_values[0] if rewards[0] == 1 else None]
                fig.add_trace(go.Scatter(x=[1], y=reward_y0, mode="markers", marker=dict(size=8, color="green"), name="Reward"))
        # (Non-interactive mode handled by the block above.)

        frames = []
        for i in frame_indices:
            x = list(range(1, i + 1))
            data = [go.Scatter(x=x, y=V_values[:i], mode="lines+markers", name="V")]
            if show_prediction_error and len(pred_errors) > 0:
                data.append(go.Bar(x=x, y=pred_errors[:i], name="Prediction error", marker_color="orange", opacity=0.4, yaxis='y2'))
            if show_rewards and len(rewards) > 0:
                reward_y = [v if r == 1 else None for v, r in zip(V_values[:i], rewards[:i])]
                data.append(go.Scatter(x=x, y=reward_y, mode="markers", marker=dict(size=8, color="green"), name="Reward"))
            frames.append(go.Frame(data=data, name=str(i)))

        fig.frames = frames
        fig.update_layout(
            xaxis_title="Trial",
            yaxis_title="Associative strength (V)",
            yaxis2=dict(overlaying="y", side="right", title="Prediction error (PE)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    y=1.05,
                    x=1.05,
                    xanchor="right",
                    yanchor="top",
                    pad=dict(t=0, r=10),
                    buttons=[
                        dict(label="Play",
                             method="animate",
                             args=[None, {"frame": {"duration": max(10, int(delay_ms)), "redraw": True}, "fromcurrent": True, "transition": {"duration": 0}}]),
                        dict(label="Pause",
                             method="animate",
                             args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}]),
                    ],
                )
            ]
        )

        # Slider for animation
        steps = []
        for i in frame_indices:
            steps.append(dict(method="animate", args=[[str(i)], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}, "transition": {"duration": 0}}, ], label=str(i)))
        fig.update_layout(sliders=[dict(active=0, pad={"t": 50}, steps=steps)])

        # Show the animated figure in the UI
        chart = chart_placeholder.plotly_chart(fig, use_container_width=True)

        # Interactive controls (only when interactive mode enabled)
        if interactive_mode:
            # Step buttons in main visualization area
            cols = st.columns([1, 1, 1, 1])
            reward_btn = cols[0].button("Reward (1)")
            no_reward_btn = cols[1].button("No reward (0)")
            punish_btn = cols[2].button("Punish (-1)")
            undo_btn = cols[3].button("Undo")

            # Process button clicks
            if reward_btn or no_reward_btn or punish_btn or undo_btn:
                V_list = st.session_state.interactive["V"]
                rewards_list = st.session_state.interactive["rewards"]
                PE_list = st.session_state.interactive["PE"]
                trial_idx = st.session_state.interactive["trial"]

                if undo_btn and len(rewards_list) > 0:
                    # Remove the last step
                    rewards_list.pop()
                    PE_list.pop()
                    V_list.pop()
                    st.session_state.interactive["trial"] = max(0, trial_idx - 1)
                else:
                    if trial_idx >= n_trials:
                        st.warning("Reached max trials. Reset or change number of trials to continue.")
                    else:
                        if reward_btn:
                            r = 1
                        elif punish_btn:
                            r = -1
                        else:
                            r = 0

                        current_V = V_list[-1]
                        pred_err = r - current_V
                        next_V = rescorla_wagner_update(current_V, r, learning_rate)
                        rewards_list.append(r)
                        PE_list.append(pred_err)
                        V_list.append(next_V)
                        st.session_state.interactive["trial"] += 1

                # replace results for rendering
                results = {"V": V_list, "rewards": rewards_list, "PE": PE_list}

with col2:
    st.subheader("Summary & Controls")
    if results is not None:
        V_values = results["V"]
        rewards = results["rewards"]
        pred_errors = results["PE"]

        final_v = f"{V_values[-1]:.3f}" if len(V_values) > 0 else "N/A"
        mean_v = f"{(sum(V_values) / len(V_values)):.3f}" if len(V_values) > 0 else "N/A"
        cumulative_rewards = f"{sum(rewards)} / {len(rewards)}"

        st.metric("Final V", final_v)
        st.metric("Mean V", mean_v)
        st.metric("Cumulative rewards", cumulative_rewards)
        # Current step / trial
        if interactive_mode:
            st.metric("Current trial (next)", f"{st.session_state.interactive['trial']} / {n_trials}")

        st.markdown("### Some stats")
        mean_pe = (sum(abs(p) for p in pred_errors) / len(pred_errors)) if len(pred_errors) > 0 else 0.0
        min_v = min(V_values) if len(V_values) > 0 else None
        max_v = max(V_values) if len(V_values) > 0 else None
        st.write({
            "min_V": min_v,
            "max_V": max_v,
            "mean_PE": mean_pe,
        })

        if st.checkbox("Show raw arrays (first 100)" ):
            import pandas as pd
            df = pd.DataFrame({"trial": list(range(1, len(V_values)+1)), "V": V_values, "reward": rewards, "PE": pred_errors})
            st.dataframe(df.head(100))

        st.markdown("---")
    else:
        st.info("Press the 'Run simulation' button to generate data based on the parameters.")

    st.markdown("---")
    st.caption("Built with Streamlit. Use the parameters in the sidebar to control learning rate, schedule, and streaming.")


    # NOTE: Do NOT call `streamlit_app.py` directly with `python` as this will create
    # warnings like 'missing ScriptRunContext' and may result in unexpected
    # behavior. Use the Streamlit CLI instead:
    #   streamlit run streamlit_app.py
    # Or the helper wrapper:
    #   python run_streamlit.py
