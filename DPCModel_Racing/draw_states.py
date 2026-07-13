import os
import json
import numpy as np
import matplotlib.pyplot as plt


def plot_dpc_vs_reference(track_name: str, racing_maps_dir: str = "racing_maps", wheelbase: float = 3.128,
                            T_sim: float = 0.02, T_RPC: float = 0.08):
    ref_path = os.path.join(racing_maps_dir, f"reftraj_{track_name}_edgar_uniform.json")
    sim_path = os.path.join(racing_maps_dir, f"simulated_{track_name}_edgar_noise_0_0.json")

    missing_files = [p for p in [ref_path, sim_path] if not os.path.exists(p)]
    if missing_files:
        print(f"Skipping track '{track_name}': Missing files: {missing_files}")
        return

    with open(ref_path, "r") as f:
        ref_data = json.load(f)
    with open(sim_path, "r") as f:
        sim_data = json.load(f)

    # The reference uniform map records all points at a uniform T_RPC spacing.
    time_ref = np.arange(len(ref_data["ref_v"])) * T_RPC

    # The simulated trajectory is recorded densely at T_sim spacing. Each control step it
    # map-matches to a reference index ("ref_idx"), recorded alongside the states. The closed
    # loop drives the same track at a slightly different speed, so its absolute elapsed time
    # ("t") drifts progressively from the reference schedule. To compare like-for-like, place
    # each simulated sample at the reference time of its matched index (ref_idx * T_RPC) -- i.e.
    # align by track progress, not absolute time -- and sub-sample to the control-step rate.
    ref_idx = np.array(sim_data["ref_idx"])
    stride = int(round(T_RPC / T_sim))
    sample_idx = np.arange(0, len(ref_idx), stride)
    time_sim = ref_idx[sample_idx] * T_RPC

    # 3. Extract Longitudinal Velocities
    ref_v = np.array(ref_data["ref_v"])
    sim_v = np.array(sim_data["ref_v"])[sample_idx]

    # --- ADDED: Extract Longitudinal Acceleration Profiles ---
    ref_acc = np.array(ref_data["ref_acc"])
    sim_acc = np.array(sim_data["ref_acc"])[sample_idx]

    # 4. Compute Geometrical Reference Steering Angle from Curvature
    ref_x = np.array(ref_data["pos_x"])
    ref_y = np.array(ref_data["pos_y"])
    ref_yaw = np.array(ref_data["ref_yaw"])

    dx = np.diff(ref_x)
    dx = np.concatenate([dx, dx[-1:]])
    dy = np.diff(ref_y)
    dy = np.concatenate([dy, dy[-1:]])

    dyaw = np.diff(ref_yaw)
    dyaw = np.concatenate([dyaw, dyaw[-1:]])
    dyaw = np.arctan2(np.sin(dyaw), np.cos(dyaw))  # Normalize heading error wrapping

    ds = np.sqrt(dx ** 2 + dy ** 2)
    ds = np.where(ds == 0, 1e-6, ds)  # Guard against division by zero
    kappa = dyaw / ds
    ref_delta_f = np.arctan(kappa * wheelbase)

    # 5. Extract Closed-Loop Actuated Steering Angles
    sim_delta_f = np.array(sim_data["delta_f"])[sample_idx]

    # 6. Initialize Figure Environment (Expanded to 3 Subplots, height adjusted to 11)
    fig, axs = plt.subplots(3, 1, figsize=(11, 11), sharex=True)

    # --- Subplot 1: Longitudinal Velocity Profile Comparison ---
    axs[0].plot(time_ref, ref_v, color='black', linestyle='--', linewidth=2.0, label='Reference Track')
    axs[0].plot(time_sim, sim_v, color='tab:red', linestyle='-', linewidth=1.5, label='DPC')

    axs[0].set_ylabel(r'Longitudinal Velocity $v_{\mathrm{lon}}$ [m/s]', fontsize=11)
    axs[0].set_title(f'Closed-Loop Performance: {track_name.upper()}', fontsize=13)
    axs[0].grid(True, linestyle=':', alpha=0.6)
    axs[0].legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)

    # --- Subplot 2: Steering Angle Actuation Profile Comparison ---
    axs[1].plot(time_ref, ref_delta_f, color='black', linestyle='--', linewidth=2.0, label='Reference Track')
    axs[1].plot(time_sim, sim_delta_f, color='tab:red', linestyle='-', linewidth=1.5, label='DPC')

    axs[1].set_ylabel(r'Steering Angle $\delta_f$ [rad]', fontsize=11)
    axs[1].grid(True, linestyle=':', alpha=0.6)
    axs[1].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)

    # --- Subplot 3: ADDED: Longitudinal Acceleration Comparison ---
    axs[2].plot(time_ref, ref_acc, color='black', linestyle='--', linewidth=2.0, label='Reference Track')
    axs[2].plot(time_sim, sim_acc, color='tab:red', linestyle='-', linewidth=1.5, label='DPC')

    axs[2].set_xlabel(r'Time $t$ [s]', fontsize=11)
    axs[2].set_ylabel(r'Longitudinal Accel. $a_{\mathrm{lon}}$ [m/s$^2$]', fontsize=11)
    axs[2].grid(True, linestyle=':', alpha=0.6)
    axs[2].legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9)

    # Clean adjustments to prevent margin clipping
    plt.tight_layout()

    # Save state-comparison figures into their own directory
    os.makedirs("state_comparison_plots", exist_ok=True)
    output_filename = os.path.join("state_comparison_plots", f"comparison_{track_name}.png")
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully plotted and saved: {output_filename}")


if __name__ == "__main__":
    # Standard racing vehicle parameters matching the simulation configuration
    params = {
        "wheelbase": 3.128,
        "T_sim": 0.02,
        "T_RPC": 0.08,
        "racing_maps_dir": "racing_maps"
    }

    # Evaluate across all three test tracks
    target_tracks = ["modena", "lvms", "monteblanco"]

    for track in target_tracks:
        plot_dpc_vs_reference(
            track_name=track,
            racing_maps_dir=params["racing_maps_dir"],
            wheelbase=params["wheelbase"],
            T_sim=params["T_sim"],
            T_RPC=params["T_RPC"]
        )