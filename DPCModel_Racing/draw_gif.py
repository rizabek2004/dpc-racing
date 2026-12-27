import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

VEH_LENGTH, VEH_WIDTH = 4.973, 1.941  # [m], as in MPC_Racing/Config/EDGAR/veh_params_sim.yaml
PREVIEW_HORIZON = 10  # reference points ahead of the car that the controller receives
WINDOW = 100.0  # size of the view around the car [m]
FRAME_DT = 0.5  # simulated time between two frames [s]
FPS = 10  # playback speed = FRAME_DT * FPS = 5x

REF_STYLE = dict(color="black", linestyle="--", linewidth=1.2)
DPC_COLOR = "tab:red"


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def lateral_deviation(x, y, ref_idx, ref_x, ref_y):
    """Signed distance to the reference line [m]; positive when the car is left of it."""
    n = len(ref_x)
    # only the reference segments around the map-matched index can be the closest ones
    seg = (ref_idx[:, None] + np.arange(-3, 5)) % n
    ax, ay = ref_x[seg], ref_y[seg]
    dx, dy = ref_x[(seg + 1) % n] - ax, ref_y[(seg + 1) % n] - ay
    px, py = x[:, None] - ax, y[:, None] - ay
    length_sq = np.maximum(dx ** 2 + dy ** 2, 1e-9)
    s = np.clip((px * dx + py * dy) / length_sq, 0.0, 1.0)
    dist = np.hypot(px - s * dx, py - s * dy)
    best = np.argmin(dist, axis=1)
    rows = np.arange(len(x))
    side = np.sign(dx * py - dy * px)[rows, best]
    return side * dist[rows, best]


def car_outline(x, y, yaw):
    lon = np.array([1, 1, -1, -1, 1]) * VEH_LENGTH / 2
    lat = np.array([1, -1, -1, 1, 1]) * VEH_WIDTH / 2
    return x + lon * np.cos(yaw) - lat * np.sin(yaw), y + lon * np.sin(yaw) + lat * np.cos(yaw)


def draw_gif(track_name, title, racing_maps_dir="racing_maps", output_dir="simulation_results"):
    # Zero-noise closed-loop log written by simulate_trajectory.py
    sim = load_json(os.path.join(racing_maps_dir, f"simulated_{track_name}_edgar_noise_0_0.json"))
    ref = load_json(os.path.join(racing_maps_dir, f"reftraj_{track_name}_edgar_uniform.json"))
    track = load_json(os.path.join(racing_maps_dir, f"track_{track_name}.json"))

    t, x, y, yaw, v, delta_f = (np.array(sim[k]) for k in ("t", "pos_x", "pos_y", "ref_yaw", "ref_v", "delta_f"))
    ref_idx = np.array(sim["ref_idx"])
    ref_x, ref_y, ref_v = (np.array(ref[k]) for k in ("pos_x", "pos_y", "ref_v"))
    dev = lateral_deviation(x, y, ref_idx, ref_x, ref_y)

    fig = plt.figure(figsize=(15, 8), dpi=60)
    grid = fig.add_gridspec(2, 4, left=0.02, right=0.985, top=0.9, bottom=0.08, wspace=0.45, hspace=0.35)
    ax, ax_vel = fig.add_subplot(grid[:, :2]), fig.add_subplot(grid[0, 2])
    ax_dev, ax_map = fig.add_subplot(grid[0, 3]), fig.add_subplot(grid[1, 2:])
    fig.suptitle(f"DPC controller, {title}", fontsize=18)

    # --- View around the car ---
    for side in ("i", "o"):
        ax.plot(track[f"X_{side}"], track[f"Y_{side}"], color="0.35", linewidth=1.8)
    ax.plot(ref_x, ref_y, label="reference trajectory", **REF_STYLE)
    path, = ax.plot([], [], color=DPC_COLOR, linewidth=2, label="driven trajectory (DPC)")
    preview, = ax.plot([], [], "o", color="tab:blue", markersize=5, label="reference preview (controller input)")
    car, = ax.plot([], [], color="black", linewidth=2)
    ax.plot([0.05, 0.05 + 20 / WINDOW], [0.04, 0.04], color="black", linewidth=3, transform=ax.transAxes)
    ax.text(0.05 + 10 / WINDOW, 0.055, "20 m", ha="center", fontsize=13, transform=ax.transAxes)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="upper right", fontsize=12, framealpha=0.9)
    status = ax.set_title("", fontsize=15)

    # --- Velocity and lateral deviation over time ---
    ax_vel.set_title("velocity [m/s]", fontsize=14)
    ref_line, = ax_vel.plot([], [], label="reference", **REF_STYLE)
    vel_line, = ax_vel.plot([], [], color=DPC_COLOR, linewidth=2, label="DPC")
    ax_vel.set_ylim(0, 1.25 * max(v.max(), ref_v.max()))
    ax_vel.legend(loc="upper right", fontsize=12, ncol=2)
    ax_dev.set_title("lateral deviation [m]", fontsize=14)
    ax_dev.axhline(0, color="0.35", linewidth=1)
    dev_line, = ax_dev.plot([], [], color=DPC_COLOR, linewidth=2)
    ax_dev.set_ylim(-1.1 * np.abs(dev).max(), 1.1 * np.abs(dev).max())
    for a in (ax_vel, ax_dev):
        a.set_xlim(0, t[-1])
        a.set_xlabel("time [s]", fontsize=13)
        a.tick_params(labelsize=12)
        a.grid(True, alpha=0.3)

    # --- Whole track ---
    ax_map.set_title("position on the track", fontsize=14)
    ax_map.plot(ref_x, ref_y, color="0.6", linewidth=2)
    map_path, = ax_map.plot([], [], color=DPC_COLOR, linewidth=2.5)
    map_car, = ax_map.plot([], [], "o", color="black", markersize=9)
    ax_map.set_aspect("equal")
    ax_map.axis("off")

    def update(k):
        path.set_data(x[:k + 1], y[:k + 1])
        ahead = (ref_idx[k] + np.arange(1, PREVIEW_HORIZON + 1)) % len(ref_x)
        preview.set_data(ref_x[ahead], ref_y[ahead])
        car.set_data(*car_outline(x[k], y[k], yaw[k]))
        ax.set_xlim(x[k] - WINDOW / 2, x[k] + WINDOW / 2)
        ax.set_ylim(y[k] - WINDOW / 2, y[k] + WINDOW / 2)
        status.set_text(f"t = {t[k]:.1f} s,   {v[k] * 3.6:.0f} km/h,   steering {np.degrees(delta_f[k]):.1f}°")
        ref_line.set_data(t[:k + 1], ref_v[ref_idx[:k + 1]])
        vel_line.set_data(t[:k + 1], v[:k + 1])
        dev_line.set_data(t[:k + 1], dev[:k + 1])
        map_path.set_data(x[:k + 1], y[:k + 1])
        map_car.set_data([x[k]], [y[k]])

    frames = range(0, len(t), int(round(FRAME_DT / (t[1] - t[0]))))
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"DPC_{track_name}_edgar.gif")
    FuncAnimation(fig, update, frames=frames, init_func=lambda: None).save(save_path, writer=PillowWriter(fps=FPS))
    plt.close(fig)
    print(f"GIF saved to: {save_path} (lateral deviation: mean {np.abs(dev).mean():.2f} m, max {np.abs(dev).max():.2f} m)")


if __name__ == "__main__":
    for name, title in [("monteblanco", "Monteblanco"), ("modena", "Modena"), ("lvms", "Las Vegas Motor Speedway")]:
        draw_gif(name, title)
