import json
import os
import torch
import numpy as np


# 1. Reuse your exact extraction logic to maintain data consistency
def extract_raw_trajectory(traj_path: str, wheelbase: float) -> torch.Tensor:
    """
    Loads raw JSON and converts to a (state_dim, traj_len) tensor.
    States: [x, y, psi, v_lon, v_lat, psi_dot, delta_f, acc]
    """
    with open(traj_path, "r") as f:
        traj = json.load(f)

    x_pos = torch.tensor(traj["pos_x"], dtype=torch.float32)
    y_pos = torch.tensor(traj["pos_y"], dtype=torch.float32)

    # Postprocess yaw
    yaw = torch.tensor(traj["ref_yaw"], dtype=torch.float32)
    yaw = torch.fmod(yaw, 2 * torch.pi)
    yaw[yaw < 0] += 2 * torch.pi
    psi = yaw

    v_lon = torch.tensor(traj["ref_v"], dtype=torch.float32)
    v_lat = torch.zeros_like(x_pos)

    dx = torch.diff(x_pos);
    dx = torch.cat([dx, dx[-1:]])
    dy = torch.diff(y_pos);
    dy = torch.cat([dy, dy[-1:]])
    dyaw = torch.diff(psi);
    dyaw = torch.cat([dyaw, dyaw[-1:]])
    dyaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))

    ds = torch.sqrt(dx ** 2 + dy ** 2)
    ds = torch.where(ds == 0, torch.tensor(1e-6, dtype=ds.dtype), ds)

    kappa = dyaw / ds
    psi_dot = kappa * v_lon
    delta_f = torch.atan(kappa * wheelbase)
    acc = torch.tensor(traj["ref_acc"], dtype=torch.float32)

    return torch.stack(
        [x_pos, y_pos, psi, v_lon, v_lat, psi_dot, delta_f, acc], dim=0
    )


# 2. Time-aware interpolation for the full lap
def interpolate_full_trajectory(trajectory: torch.Tensor, T_RPC: float) -> torch.Tensor:
    """
    Resamples the entire trajectory at uniform T_RPC intervals across exactly
    one complete lap.
    """
    traj_len = trajectory.shape[1]
    state_dim = trajectory.shape[0]

    # Calculate timestamps for every point in the original track sequence
    cum_times = [0.0]
    elapsed = 0.0

    for idx in range(traj_len):
        next_idx = (idx + 1) % traj_len
        dist = torch.norm(trajectory[:2, next_idx] - trajectory[:2, idx]).item()
        speed = max(trajectory[3, idx].item(), 1.0)
        dt = max(dist, 1e-4) / speed
        elapsed += dt
        cum_times.append(elapsed)

    # Convert to tensor. Total lap time is cum_times[-1]
    cumtime = torch.tensor(cum_times, dtype=torch.float32)
    total_lap_time = cumtime[-1].item()

    # Pad the trajectory by wrapping the first element to the end
    # to perfectly handle interpolation close to the lap boundary
    raw_states = torch.cat([trajectory, trajectory[:, :1]], dim=1).T  # (M, state_dim)

    # Define target times uniformly spaced by T_RPC across the whole lap
    target_times = torch.arange(0, total_lap_time, T_RPC, dtype=torch.float32)

    # Vectorized linear interpolation via searchsorted
    indices = torch.searchsorted(cumtime.contiguous(), target_times.contiguous())
    indices = torch.clamp(indices, 1, len(raw_states) - 1)
    idx0 = indices - 1
    idx1 = indices

    t0 = cumtime[idx0]
    t1 = cumtime[idx1]
    alpha = ((target_times - t0) / (t1 - t0 + 1e-10)).unsqueeze(1)

    resampled = (1.0 - alpha) * raw_states[idx0] + alpha * raw_states[idx1]

    # Handle Yaw Unwrapping/Rewrapping over the whole lap
    yaw_np = raw_states[:, 2].numpy()
    yaw_unwrapped = torch.tensor(np.unwrap(yaw_np, period=2 * np.pi), dtype=torch.float32)
    yaw_interp = (1.0 - alpha.squeeze()) * yaw_unwrapped[idx0] + alpha.squeeze() * yaw_unwrapped[idx1]
    resampled[:, 2] = torch.remainder(yaw_interp, 2 * torch.pi)

    return resampled  # (N_elements, state_dim)


# 3. Export utility to save back to a structured JSON format
def save_interpolated_trajectory(resampled_data: torch.Tensor, output_path: str):
    """Saves the resampled tensor back to a structured JSON file."""
    # Convert back from tensor to dictionary arrays
    output_dict = {
        "pos_x": resampled_data[:, 0].tolist(),
        "pos_y": resampled_data[:, 1].tolist(),
        "ref_yaw": resampled_data[:, 2].tolist(),
        "ref_v": resampled_data[:, 3].tolist(),
        "v_lat": resampled_data[:, 4].tolist(),
        "psi_dot": resampled_data[:, 5].tolist(),
        "delta_f": resampled_data[:, 6].tolist(),
        "ref_acc": resampled_data[:, 7].tolist(),
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(output_dict, f, indent=4)
    print(f"Successfully saved uniform trajectory to: {output_path}")


# ──────────────────────────────────────────────────────────────────────
# Execution Entry Point
# ──────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────
# Execution Entry Point
# ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Parameters matching your configuration
    T_RPC = 0.08
    wheelbase = 3.128

    # Base directory for the maps
    maps_dir = "racing_maps"

    # List of track identifiers to process
    tracks = ["lvms", "modena", "monteblanco"]

    for track in tracks:
        print("-" * 50)
        # Dynamically build filenames matching your file naming convention
        original_track = f"{maps_dir}/reftraj_{track}_edgar.json"
        interpolated_track = f"{maps_dir}/reftraj_{track}_edgar_uniform.json"

        # Check if original file exists before running
        if os.path.exists(original_track):
            print(f"Processing: {original_track}")

            # Step 1: Extract original reference trajectory data
            raw_traj = extract_raw_trajectory(original_track, wheelbase)
            print(f"  -> Original discrete point count: {raw_traj.shape[1]}")

            # Step 2: Perform the full lap uniform T_RPC interpolation
            uniform_traj = interpolate_full_trajectory(raw_traj, T_RPC)
            print(f"  -> Resampled point count (spacing = {T_RPC}s): {uniform_traj.shape[0]}")

            # Step 3: Save the freshly interpolated trajectory to a new JSON file
            save_interpolated_trajectory(uniform_traj, interpolated_track)
        else:
            print(f"Skipping: Could not find path {original_track}")

    print("-" * 50)
    print("Batch interpolation process complete!")