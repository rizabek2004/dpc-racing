import json
import os
import matplotlib.pyplot as plt


def load_trajectory(file_path):
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {file_path} was not found.")
        return None, None

    # Handle both formats
    if isinstance(data, list):
        x = [point.get('pos_x') for point in data if 'pos_x' in point]
        y = [point.get('pos_y') for point in data if 'pos_y' in point]
    else:
        x = data.get('pos_x', [])
        y = data.get('pos_y', [])

    if not x or not y:
        print(f"Error: Could not find trajectory data in {file_path}")
        return None, None

    return x, y


def plot_trajectories(reference_file, simulated_file):

    # Load trajectories
    ref_x, ref_y = load_trajectory(reference_file)
    sim_x, sim_y = load_trajectory(simulated_file)

    if ref_x is None or sim_x is None:
        return

    # Create figure
    plt.figure(figsize=(10, 8))

    # Plot reference trajectory
    plt.plot(
        ref_x,
        ref_y,
        label='Reference Trajectory',
        color='blue',
        linewidth=2
    )

    # Plot simulated trajectory
    plt.plot(
        sim_x,
        sim_y,
        label='Simulated Trajectory',
        color='red',
        linewidth=2,
        linestyle='--'
    )

    # Start/end markers
    plt.scatter(ref_x[0], ref_y[0], color='green', s=100, label='Start')
    plt.scatter(sim_x[-1], sim_y[-1], color='orange', s=100, label='Simulation End')

    # Formatting
    plt.gca().set_aspect('equal', adjustable='box')

    track_name = simulated_file.split("/")[-1].split(".")[0]

    plt.title(f'Reference vs Simulated Trajectory ({track_name})')
    plt.xlabel('Position X')
    plt.ylabel('Position Y')

    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    # Create output directory
    os.makedirs("trajectory_plots", exist_ok=True)

    # Save plot
    save_path = f"trajectory_plots/{track_name.lower()}_trajectory.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')

    print(f"Plot saved to: {save_path}")

    # Optional: display plot
    # plt.show()

    # Close figure to free memory
    plt.close()


if __name__ == "__main__":
    plot_trajectories(
        'racing_maps/reftraj_modena_edgar.json',
        'racing_maps/simulated_modena_edgar.json'
    )

    plot_trajectories(
        'racing_maps/reftraj_monteblanco_edgar.json',
        'racing_maps/simulated_monteblanco_edgar.json'
    )

    plot_trajectories(
        'racing_maps/reftraj_lvms_edgar.json',
        'racing_maps/simulated_lvms_edgar.json'
    )
    plot_trajectories(
        'racing_maps/reftraj_modena_edgar.json',
        'racing_maps/simulated_modena_edgar.json'
    )

    plot_trajectories(
        'racing_maps/reftraj_monteblanco_edgar.json',
        'racing_maps/simulated_monteblanco_edgar.json'
    )

    plot_trajectories(
        'racing_maps/reftraj_lvms_edgar.json',
        'racing_maps/simulated_lvms_edgar.json'
    )