import os
import json
import numpy as np
import matplotlib.pyplot as plt


def load_trajectory(file_path):
    """Loads trajectory coordinate arrays from a JSON log file."""
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Warning: File not found: {file_path}")
        return None, None

    # Handle both list-of-dicts and dict-of-lists formats
    if isinstance(data, list):
        x = [point.get('pos_x') for point in data if 'pos_x' in point]
        y = [point.get('pos_y') for point in data if 'pos_y' in point]
    else:
        x = data.get('pos_x', [])
        y = data.get('pos_y', [])

    if not x or not y:
        print(f"Warning: No valid coordinate data found in {file_path}")
        return None, None

    return x, y


def plot_track_noise_robustness(track_name: str, racing_maps_dir: str = "racing_maps"):
    """
    Generates a single unified spatial map overlaying the reference path
    with multiple closed-loop simulation trajectories under different noise scales.
    """
    print(f"Generating noise comparison map for track: {track_name.upper()}")

    # 1. Define reference track path (Matches uniform reference tracks)
    ref_path = os.path.join(racing_maps_dir, f"reftraj_{track_name}_edgar_uniform.json")
    ref_x, ref_y = load_trajectory(ref_path)

    if ref_x is None:
        print(f"Aborting plot for {track_name}: Reference trajectory could not be loaded.")
        return

    # Initialize the figure canvas
    plt.figure(figsize=(12, 10))

    # Plot ground truth reference line
    plt.plot(
        ref_x, ref_y,
        label='Reference Track',
        color='black',
        linewidth=2.5,
        linestyle='-',
        zorder=2
    )
    plt.scatter(ref_x[0], ref_y[0], color='forestgreen', s=120, label='Start / Finish Line', zorder=5)

    # 2. FIXED: Added the missing '_edgar' suffix to map to your simulation log names
    noise_variants = {
        "(Noise Scale: 0.0)": f"simulated_{track_name}_edgar_noise_0_0.json",
        "(Noise Scale: 1.0)": f"simulated_{track_name}_edgar_noise_1_0.json",
        "(Noise Scale: 3.0)": f"simulated_{track_name}_edgar_noise_3_0.json",
        "(Noise Scale: 5.0)": f"simulated_{track_name}_edgar_noise_5_0.json",
        "(Noise Scale: 7.0)": f"simulated_{track_name}_edgar_noise_7_0.json"
    }

    # Generate a bright color gradient array for the different noise regimes
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(noise_variants)))

    # 3. Loop and overlay each noise variation trajectory
    for (label, filename), color in zip(noise_variants.items(), colors):
        full_path = os.path.join(racing_maps_dir, filename)
        if os.path.exists(full_path):
            sim_x, sim_y = load_trajectory(full_path)
            if sim_x is not None:
                plt.plot(
                    sim_x, sim_y,
                    label=label,
                    color=color,
                    linewidth=1.5,
                    linestyle='--',
                    alpha=0.85,
                    zorder=3
                )
                # Mark where the simulation terminated or spun out
                plt.scatter(sim_x[-1], sim_y[-1], color=color, s=40, edgecolors='black', marker='X', zorder=4)
        else:
            # Added visible feedback if a scale hasn't been simulated yet
            print(f"Expected file missing: {full_path}")

    # 4. Academic Plot Formatting
    plt.gca().set_aspect('equal', adjustable='box')
    plt.title(f'DPC track following under different measurement noise values: {track_name.upper()}', fontsize=14, pad=15)
    plt.xlabel('Global Position X [m]', fontsize=11)
    plt.ylabel('Global Position Y [m]', fontsize=11)
    plt.grid(True, linestyle=':', alpha=0.6)

    plt.legend(loc='best', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)

    # Save figure
    os.makedirs("simulation_results", exist_ok=True)
    save_path = f"simulation_results/{track_name.lower()}_noise_sensitivity_comparison.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Successfully saved multi-noise trajectory map to: {save_path}\n")


if __name__ == "__main__":
    DATA_DIR = "racing_maps"

    # Evaluate for "modena", "lvms", or "monteblanco"
    target_tracks = ["lvms", "modena", "monteblanco"]

    for track in target_tracks:
        plot_track_noise_robustness(track_name=track, racing_maps_dir=DATA_DIR)