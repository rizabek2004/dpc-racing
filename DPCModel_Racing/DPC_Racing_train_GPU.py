import torch
import time
import datetime
import json
import os
import random
from DPCModel_Racing.dpc_network import RPC_Network
from DPCModel_Racing.custom_loss import CustomLoss
from DPCModel_Racing.create_dataset import RacingDataset
from torch.utils.data import DataLoader

if __name__ == "__main__":
    params = {
        "l": 3.128, "lf": 1.484, "lr": 1.644, "m": 2520.0, "Iz": 13600.0, "rho": 1.225, "A": 2.9, "Cd": 0.35,
        "B_f": 10, "B_r": 10, "C_f": 1.3, "C_r": 1.6, "D_f": 15591.427, "D_r": 24629.523, "E_f": 0.97, "E_r": 0.97,
        "fr_0": 0.009, "fr_1": 0.002, "fr_4": 0.0003,
        "T_RPC": 0.08,
        "T_p": 3.04,
        "T_sim": 0.02,
        "state_dim": 8,
        "feature_dim": 13,
        "jerk_max": 6, "jerk_min": -8, "omega_f_max": 0.322, "omega_f_min": -0.322,
        "preview_horizon": 10
    }

    device = "cuda" if torch.cuda.is_available() else "cpu"
    params.update({
        "Q": torch.tensor([2.8, 2.8, 0.4, 0.2], device=device),
        "Qe": torch.tensor([2.8, 2.8, 0.4, 0.2], device=device),
        "R": torch.tensor([38.1, 101.4], device=device)
    })

    model = RPC_Network(params).to(device)
    model.dynamics_model.dt = params["T_RPC"]

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_function = CustomLoss(params).to(device)

    epochs = 200
    batch_size = 64
    train_losses, test_losses = [], []

    # Base Noise scale mapping
    NOISE_STD = torch.tensor(
        [0.10, 0.10, 0.05, 0.80, 0.35, 0.035, 0.01, 0.0], device=device
    )
    LOSS_SPIKE_THRESHOLD = 1e6

    start_time = time.time()
    os.makedirs("DPCModel_Racing", exist_ok=True)

    train_dataset = RacingDataset(params, ["racing_maps/reftraj_modena_edgar_uniform.json",
                                           "racing_maps/reftraj_monteblanco_edgar_uniform.json"])
    test_dataset = RacingDataset(params, ["racing_maps/reftraj_lvms_edgar_uniform.json"])

    H = params["preview_horizon"]

    for epoch in range(epochs):
        if epoch < 10:
            Np = 10
            sigma_init = 0.5  # Small initial offset
            sigma_dist = 0.0  # No mid-rollout disturbances
        elif epoch < 30:
            Np = 30
            sigma_init = 1.0  # Medium initial offset
            sigma_dist = 0.2  # Mild track disturbances
        else:
            Np = 60
            sigma_init = 2.0  # Large tracking initialization errors
            sigma_dist = 0.5  # Aggressive disturbances

        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        model.train()
        avg_train_loss = 0.0
        skipped_batches = 0

        for reference_points in train_dataloader:
            reference_points = reference_points.float().to(device)  # (B, N_max, 8)
            B = reference_points.shape[0]

            current_state = reference_points[:, 0, :].clone()
            noise = torch.randn(B, 8, device=device) * (NOISE_STD * sigma_init)
            current_state = current_state + noise

            states, controls = [current_state], []
            target_states = [reference_points[:, 0, :]]

            for step in range(Np - 1):
                ref_state = reference_points[:, step, :]

                if sigma_dist > 0.0 and random.random() < 0.15:
                    disturbance = torch.randn(B, 8, device=device) * (NOISE_STD * sigma_dist)
                    current_state = current_state + disturbance

                pos_dx = ref_state[:, 0] - current_state[:, 0]
                pos_dy = ref_state[:, 1] - current_state[:, 1]
                cur_yaw = current_state[:, 2]

                cos_yaw, sin_yaw = torch.cos(cur_yaw), torch.sin(cur_yaw)
                local_pos_x = pos_dx * cos_yaw + pos_dy * sin_yaw
                local_pos_y = -pos_dx * sin_yaw + pos_dy * cos_yaw
                pos_diff_local = torch.stack([local_pos_x, local_pos_y], dim=1)

                yaw_diff = ref_state[:, 2] - cur_yaw
                yaw_diff_normalized = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff)).unsqueeze(1)

                input_current_state = torch.cat(
                    [pos_diff_local, yaw_diff_normalized, current_state[:, 3:]], dim=1
                )

                preview_ref = reference_points[:, step + 1: step + 1 + H, :3]

                dx = preview_ref[:, :, 0] - current_state[:, 0].unsqueeze(1)
                dy = preview_ref[:, :, 1] - current_state[:, 1].unsqueeze(1)
                cur_yaw_exp = cur_yaw.unsqueeze(1)

                cos_yaw_exp, sin_yaw_exp = torch.cos(cur_yaw_exp), torch.sin(cur_yaw_exp)
                local_prev_x = dx * cos_yaw_exp + dy * sin_yaw_exp
                local_prev_y = -dx * sin_yaw_exp + dy * cos_yaw_exp

                rel_yaw = preview_ref[:, :, 2] - cur_yaw_exp
                rel_yaw_norm = torch.atan2(torch.sin(rel_yaw), torch.cos(rel_yaw))

                preview_points = torch.stack([local_prev_x, local_prev_y, rel_yaw_norm], dim=-1).reshape(B, -1)

                features = torch.cat([input_current_state, ref_state[:, 3:], preview_points], dim=1)
                control_inputs = model.controller(features)
                next_state = model.dynamics_model(current_state, control_inputs)

                controls.append(control_inputs)
                states.append(next_state)
                target_states.append(reference_points[:, step + 1, :])

                current_state = next_state

            states = torch.stack(states, dim=1)  # (B, Np, 8)
            controls = torch.stack(controls, dim=1)  # (B, Np-1, 2)
            target_states = torch.stack(target_states, dim=1)  # (B, Np, 8)

            loss = loss_function(states, controls, target_states)

            if not torch.isfinite(loss) or loss.item() > LOSS_SPIKE_THRESHOLD:
                skipped_batches += 1
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            avg_train_loss += loss.item()

        valid_batches = len(train_dataloader) - skipped_batches
        avg_train_loss = avg_train_loss / valid_batches if valid_batches > 0 else float("nan")
        train_losses.append(avg_train_loss)

        model.eval()
        avg_test_loss = 0.0

        with torch.no_grad():
            for reference_points in test_dataloader:
                reference_points = reference_points.float().to(device)
                B = reference_points.shape[0]
                current_state = reference_points[:, 0, :].clone()

                states, controls = [current_state], []
                target_states = [reference_points[:, 0, :]]

                for step in range(Np - 1):
                    ref_state = reference_points[:, step, :]

                    pos_dx = ref_state[:, 0] - current_state[:, 0]
                    pos_dy = ref_state[:, 1] - current_state[:, 1]
                    cur_yaw = current_state[:, 2]

                    cos_yaw, sin_yaw = torch.cos(cur_yaw), torch.sin(cur_yaw)
                    local_pos_x = pos_dx * cos_yaw + pos_dy * sin_yaw
                    local_pos_y = -pos_dx * sin_yaw + pos_dy * cos_yaw
                    pos_diff_local = torch.stack([local_pos_x, local_pos_y], dim=1)

                    yaw_diff = ref_state[:, 2] - cur_yaw
                    yaw_diff_normalized = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff)).unsqueeze(1)

                    input_current_state = torch.cat([pos_diff_local, yaw_diff_normalized, current_state[:, 3:]], dim=1)

                    preview_ref = reference_points[:, step + 1: step + 1 + H, :3]
                    dx = preview_ref[:, :, 0] - current_state[:, 0].unsqueeze(1)
                    dy = preview_ref[:, :, 1] - current_state[:, 1].unsqueeze(1)
                    cur_yaw_exp = cur_yaw.unsqueeze(1)

                    local_prev_x = dx * torch.cos(cur_yaw_exp) + dy * torch.sin(cur_yaw_exp)
                    local_prev_y = -dx * torch.sin(cur_yaw_exp) + dy * torch.cos(cur_yaw_exp)
                    rel_yaw_norm = torch.atan2(torch.sin(preview_ref[:, :, 2] - cur_yaw_exp),
                                               torch.cos(preview_ref[:, :, 2] - cur_yaw_exp))

                    preview_points = torch.stack([local_prev_x, local_prev_y, rel_yaw_norm], dim=-1).reshape(B, -1)

                    features = torch.cat([input_current_state, ref_state[:, 3:], preview_points], dim=1)
                    control_inputs = model.controller(features)
                    next_state = model.dynamics_model(current_state, control_inputs)

                    controls.append(control_inputs)
                    states.append(next_state)
                    target_states.append(reference_points[:, step + 1, :])

                    current_state = next_state

                states = torch.stack(states, dim=1)
                controls = torch.stack(controls, dim=1)
                target_states = torch.stack(target_states, dim=1)

                loss = loss_function(states, controls, target_states)
                avg_test_loss += loss.item()

        avg_test_loss /= len(test_dataloader)
        test_losses.append(avg_test_loss)

        elapsed = time.time() - start_time
        eta_secs = (elapsed / (epoch + 1)) * (epochs - epoch - 1)

        print(
            f"Epoch {epoch + 1:03d}/{epochs} | "
            f"Horizon (Np): {Np} | "
            f"Train Loss: {avg_train_loss:.2f} | "
            f"Test Loss: {avg_test_loss:.2f} | "
            f"Buffer Size: {len(train_dataset)} | "
            f"ETA: {str(datetime.timedelta(seconds=int(eta_secs)))}"
        )

        with open("DPCModel_Racing/loss_history.json", "w") as f:
            json.dump({"train_loss": train_losses, "test_loss": test_losses}, f, indent=4)

    torch.save(model.state_dict(), "DPCModel_Racing/DPC_Full_Model_Racing.pth")
    torch.save(model.controller.state_dict(), "DPCModel_Racing/DPC_Controller_Racing.pth")