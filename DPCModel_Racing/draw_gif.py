"""GIFs of the DPC closed-loop runs, in the same format as the NMPC GIFs.

The figure is drawn by the live-visualization functions of the NMPC baseline (MPC_Racing/Utils), so both controllers
are shown with the same plots, the same reference and the same acceleration limits.

    python DPCModel_Racing/draw_gif.py              # all three tracks
    python DPCModel_Racing/draw_gif.py modena       # selected tracks
"""
import json
import os
import sys

import imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "MPC_Racing"))
from Utils.MPC_sim_utils import PlannerEmulator, initLiveVisuMode2, postprocess_yaw, updateLiveVisuMode2

CONFIG_DIR = "MPC_Racing/Config/EDGAR"
T_SIM = 0.02  # time step of the logs [s]
T_DPC = 0.08  # control step of the DPC [s]
T_P = 3.04  # length of the shown reference and upcoming trajectory [s]
T_END = 100.0  # simulated time shown [s]
PLOT_FREQ = 25  # one frame every 25 simulation steps (0.5 s)
FPS = 10  # playback at 5x speed
WIDTH = 100  # size of the view around the car [m]
DPI = 60


def load(path):
    with open(path, "r") as f:
        return yaml.safe_load(f) if path.endswith(".yaml") else json.load(f)


def draw_gif(track_name, racing_maps_dir="racing_maps", output_dir="simulation_results"):
    # Zero-noise closed-loop log written by simulate_trajectory.py
    sim = load(os.path.join(racing_maps_dir, f"simulated_{track_name}_edgar_noise_0_0.json"))
    ref = load(os.path.join(racing_maps_dir, f"reftraj_{track_name}_edgar.json"))
    track = load(os.path.join(racing_maps_dir, f"track_{track_name}.json"))
    veh = load(os.path.join(CONFIG_DIR, "veh_params_pred.yaml"))
    # velocity-dependent acceleration limits of the NMPC: velocity, ax_max, ax_min, ay_max
    ggv = np.loadtxt(os.path.join(CONFIG_DIR, "ggv.csv"), delimiter=",", skiprows=1)
    ax_lim, ay_lim = (lambda v: np.interp(v, ggv[:, 0], ggv[:, 1])), (lambda v: np.interp(v, ggv[:, 0], ggv[:, 3]))

    # states: x, y, yaw, v_long, v_lat, yaw rate, steering angle
    X = np.column_stack([sim[k] for k in ("pos_x", "pos_y", "ref_yaw", "ref_v", "v_lat", "psi_dot", "delta_f")])
    a_long = np.array(sim["ref_acc"])
    a_lat = X[:, 3] * X[:, 5]
    n_steps = min(int(T_END / T_SIM), len(X))

    # reference at every step, extracted like in the NMPC simulation
    N = int(round(T_P / T_DPC))
    ref_trajs = [PlannerEmulator(ref, X[i], N + 1, T_P, loop_circuit=True) for i in range(n_steps)]
    sim_ref = np.array([[traj[k][0] for k in ("pos_x", "pos_y", "ref_yaw", "ref_v")] for _, traj in ref_trajs])

    # same figure layout as Logger in MPC_Racing/Utils/Logging_Plotting.py (live_visualization: 2)
    fig = plt.figure(figsize=(15, 8), dpi=DPI)
    ax = fig.add_subplot(2, 2, (1, 3))
    ax_vel, ax_dev, ax_gg = fig.add_subplot(2, 4, 3), fig.add_subplot(2, 4, 4), fig.add_subplot(2, 4, (7, 8))
    pose = [X[0, 0], X[0, 1], postprocess_yaw(X[0, 2])]
    (next_line, ref_line, measured_line, ax, ax_dev, ax_vel, ax_gg, heatmap, cbar, _, _, _, line, dot, text,
     vel_ref_line, vel_sim_line, dev_line) = initLiveVisuMode2(
        np.linspace(0.0, 5 * T_SIM, 5), ax, ax_vel, ax_dev, ax_gg, X, sim_ref, pose, WIDTH, WIDTH,
        track["X"], track["X_i"], track["X_o"], track["Y"], track["Y_i"], track["Y_o"],
        veh["veh_length"], veh["veh_width"])
    next_line.set_label("upcoming DPC trajectory")
    measured_line.set_label("measured DPC states (no noise)")
    ax.legend()
    plt.tight_layout()

    stride = int(round(T_DPC / T_SIM))
    frames = []
    for i in range(0, n_steps, PLOT_FREQ):
        ref_idx, ref_traj = ref_trajs[i]
        upcoming = X[i:i + N * stride + 1:stride]
        updateLiveVisuMode2(i, np.linspace(0.0, i * T_SIM, i), i * T_SIM, sim_ref, X, X, None, a_long[:i], a_lat[:i],
                            ref_traj, upcoming, veh["acc_min"], ax_lim, ay_lim, ref_line, next_line, measured_line,
                            ax, ax_dev, ax_vel, ax_gg, WIDTH, WIDTH, line, dot, text, veh["veh_length"],
                            veh["veh_width"], ref_idx, vel_ref_line, vel_sim_line, dev_line, heatmap, cbar)
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"DPC_{track_name}_edgar.gif")
    imageio.mimsave(save_path, frames, fps=FPS, loop=0)
    print(f"GIF saved to: {save_path}")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["monteblanco", "modena", "lvms"]:
        draw_gif(name)
