import os
import json
import torch
import numpy as np
from RPCModel_Racing.rpc_network import RPC_Network
from RPCModel_Racing.create_dataset import RacingDataset

# Noise std per state dimension for the initial rollout kick
INIT_NOISE_STD = torch.tensor([0.1, 0.1, 0.05, 0.8, 0.35, 0.035, 0.01, 0.0])

# --- Baseline Sensor/Measurement Noise standard deviation per state dimension ---
BASE_MEASUREMENT_NOISE_STD = torch.tensor([0.1, 0.1, 0.05, 0.8, 0.35, 0.035, 0.01, 0.0])


def simulate_with_zoh(track_path: str, model_path: str, params: dict, noise_scale: float, device: str = "cpu"):
    print(f"--- Starting Multi-Rate Closed-Loop Simulation: {track_path} (Noise Scale: {noise_scale}) ---")

    model = RPC_Network(params).to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        raise FileNotFoundError(f"No checkpoint found at {model_path}")

    model.eval()
    model.dynamics_model.dt = params["T_sim"]

    dataset = RacingDataset(params, tracks=[track_path])
    with open(track_path, "r") as f:
        raw_json = json.load(f)

    reference_points = dataset.extract_trajectory(raw_json).T.to(device).unsqueeze(0)
    traj_len = reference_points.shape[1]
    H = params["preview_horizon"]

    zoh_ratio = int(round(params["T_RPC"] / params["T_sim"]))  # 0.08 / 0.02 = 4

    # Baseline nominal steps for 1 lap
    nominal_sim_steps = traj_len * zoh_ratio

    # MODIFIED: Allow loop to run up to 2x longer so noisy/slow models have time to reach the finish line
    max_sim_steps = nominal_sim_steps * 2

    # Apply initial disturbance
    noise = (INIT_NOISE_STD.to(device) * torch.randn(8, device=device)).unsqueeze(0)
    current_state = reference_points[:, 0, :].clone() + noise
    print(f"Initial disturbance applied: {noise.squeeze().cpu().numpy().round(3)}")

    sim_states = []
    sim_controls = []
    sim_times = []
    sim_ref_indices = []
    b_idx = torch.tensor([0], device=device)

    with torch.no_grad():
        control_inputs = None
        current_ref_idx = 0

        for step in range(max_sim_steps):
            # Save the TRUE uncorrupted physical states
            sim_states.append(current_state.squeeze(0).cpu().numpy())
            # Record elapsed simulation time (seconds since the start of the simulation)
            sim_times.append(step * params["T_sim"])

            if step % zoh_ratio == 0:
                # Scale and inject Gaussian measurement noise to simulate sensor readings
                scaled_noise_std = BASE_MEASUREMENT_NOISE_STD.to(device) * noise_scale
                meas_noise = torch.randn_like(current_state) * scaled_noise_std
                measured_state = current_state + meas_noise

                # Map matching: Find nearest coordinate
                dists = torch.sum(
                    (measured_state[:, :2].unsqueeze(1) - reference_points[:, :, :2]) ** 2, dim=-1
                )
                closest_idx = torch.argmin(dists, dim=1)
                idx_val = closest_idx[0].item()
                # Remember the map-matched reference index so recorded states can later be
                # aligned to the reference by track progress (held until the next control update).
                current_ref_idx = idx_val

                # --- ADDED: SPATIAL TERMINATION GUARD ---
                # Lockout window: Ensure the car has driven at least 15% of a normal lap
                # before checking for completion (prevents instant termination at start line).
                if step > (nominal_sim_steps * 0.15):
                    # Check if map index has wrapped back to the start zone or reached the end boundary
                    if idx_val < zoh_ratio or idx_val >= (traj_len - zoh_ratio):
                        # Append a final control action to maintain perfectly matched array lengths
                        sim_controls.append(
                            control_inputs.squeeze(0).cpu().numpy() if control_inputs is not None else np.zeros(2))
                        sim_ref_indices.append(current_ref_idx)
                        print(
                            f" -> [Spatial Finish] Lap completed at step {step} (Matched Index: {idx_val}/{traj_len})")
                        break

                ref_state = reference_points[b_idx, closest_idx]

                cur_yaw = measured_state[:, 2]
                cos_yaw = torch.cos(cur_yaw)
                sin_yaw = torch.sin(cur_yaw)

                pos_dx = ref_state[:, 0] - measured_state[:, 0]
                pos_dy = ref_state[:, 1] - measured_state[:, 1]

                local_pos_x = pos_dx * cos_yaw + pos_dy * sin_yaw
                local_pos_y = -pos_dx * sin_yaw + pos_dy * cos_yaw
                pos_diff_local = torch.stack([local_pos_x, local_pos_y], dim=1)

                yaw_diff = ref_state[:, 2] - cur_yaw
                yaw_diff_normalized = torch.atan2(
                    torch.sin(yaw_diff), torch.cos(yaw_diff)
                ).unsqueeze(1)

                input_current_state = torch.cat(
                    [pos_diff_local, yaw_diff_normalized, measured_state[:, 3:]], dim=1
                )

                preview_offsets = torch.arange(1, H + 1, device=device)
                preview_indices = (closest_idx.unsqueeze(1) + preview_offsets.unsqueeze(0)) % traj_len

                raw_preview = torch.gather(
                    reference_points[:, :, :3],
                    1,
                    preview_indices.unsqueeze(-1).expand(-1, -1, 3)
                )

                cur_yaw_exp = cur_yaw.unsqueeze(1)
                dx = raw_preview[:, :, 0] - measured_state[:, 0].unsqueeze(1)
                dy = raw_preview[:, :, 1] - measured_state[:, 1].unsqueeze(1)

                local_prev_x = dx * torch.cos(cur_yaw_exp) + dy * torch.sin(cur_yaw_exp)
                local_prev_y = -dx * torch.sin(cur_yaw_exp) + dy * torch.cos(cur_yaw_exp)

                rel_yaw = raw_preview[:, :, 2] - cur_yaw_exp
                rel_yaw_norm = torch.atan2(torch.sin(rel_yaw), torch.cos(rel_yaw))

                preview_points = torch.stack(
                    [local_prev_x, local_prev_y, rel_yaw_norm], dim=-1
                ).reshape(1, -1)

                features = torch.cat([input_current_state, ref_state[:, 3:], preview_points], dim=1)
                control_inputs = model.controller(features)

            sim_controls.append(control_inputs.squeeze(0).cpu().numpy())
            # Map-matched reference index for this recorded state (ZOH between control updates)
            sim_ref_indices.append(current_ref_idx)

            # True physics step
            current_state = model.dynamics_model(current_state, control_inputs)
        else:
            # Executes only if the loop reaches max_sim_steps without hitting the break condition
            print(
                f" -> [Timeout Warning] Simulation hit maximum step limit ({max_sim_steps}) before spatial completion.")

    sim_states = np.array(sim_states)
    sim_controls = np.array(sim_controls)
    sim_times = np.array(sim_times)
    sim_ref_indices = np.array(sim_ref_indices)

    output_payload = {
        "t": sim_times.tolist(),
        "ref_idx": sim_ref_indices.tolist(),
        "pos_x": sim_states[:, 0].tolist(),
        "pos_y": sim_states[:, 1].tolist(),
        "ref_yaw": sim_states[:, 2].tolist(),
        "ref_v": sim_states[:, 3].tolist(),
        "v_lat": sim_states[:, 4].tolist(),
        "psi_dot": sim_states[:, 5].tolist(),
        "delta_f": sim_states[:, 6].tolist(),
        "ref_acc": sim_states[:, 7].tolist(),
        "applied_steering_velocity": sim_controls[:, 0].tolist(),
        "applied_jerk": sim_controls[:, 1].tolist()
    }

    os.makedirs("racing_maps", exist_ok=True)
    map_name = os.path.basename(track_path).replace("reftraj_", "").replace("_uniform", "").replace(".json", "")

    scale_str = str(noise_scale).replace('.', '_')
    output_filename = f"racing_maps/simulated_{map_name}_noise_{scale_str}.json"

    with open(output_filename, "w") as f:
        json.dump(output_payload, f, indent=4)

    print(f"Simulation done. Generated array length: {len(sim_states)}. Saved to: {output_filename}\n")


if __name__ == "__main__":
    simulation_params = {
        "l": 3.128, "lf": 1.484, "lr": 1.644, "m": 2520.0, "Iz": 13600.0,
        "rho": 1.225, "A": 2.9, "Cd": 0.35,
        "B_f": 10, "B_r": 10, "C_f": 1.3, "C_r": 1.6,
        "D_f": 15591.427, "D_r": 24629.523, "E_f": 0.97, "E_r": 0.97,
        "fr_0": 0.009, "fr_1": 0.002, "fr_4": 0.0003,
        "T_RPC": 0.08, "T_p": 3.04, "T_sim": 0.02,
        "state_dim": 8, "feature_dim": 13,
        "jerk_max": 6, "jerk_min": -8,
        "omega_f_max": 0.322, "omega_f_min": -0.322,
        "preview_horizon": 10,
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weight_path = "RPCModel_Racing/RPC_Full_Model_Racing.pth"
    target_tracks = [
        "racing_maps/reftraj_modena_edgar_uniform.json",
        "racing_maps/reftraj_lvms_edgar_uniform.json",
        "racing_maps/reftraj_monteblanco_edgar_uniform.json"
    ]

    # Re-evaluating with your updated expanded noise scale array
    noise_scales = [0.0, 1.0, 3.0, 5.0, 7.0]

    for track in target_tracks:
        if os.path.exists(track):
            for scale in noise_scales:
                simulate_with_zoh(
                    track_path=track,
                    model_path=weight_path,
                    params=simulation_params,
                    noise_scale=scale,
                    device=device
                )
        else:
            print(f"Warning: {track} not found. Skipping...")