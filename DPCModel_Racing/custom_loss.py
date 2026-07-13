import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomLoss(nn.Module):
    def __init__(self, params: dict):
        super(CustomLoss, self).__init__()
        self.register_buffer("W", torch.cat([params["Q"], params["R"]]))
        self.register_buffer("We", params["Qe"])
        self.L1_pen = params.get("L1_pen", 106.7)
        self.L2_pen = params.get("L2_pen", 9.9)
        self.a_ymax = 5.886

    def forward(self, states, controls, reference_states):
        dev_xpos = states[:, :-1, 0] - reference_states[:, :-1, 0]
        dev_ypos = states[:, :-1, 1] - reference_states[:, :-1, 1]

        # --- FIX: Normalize yaw error to [-pi, pi] using atan2 for consistency ---
        yaw_diff = states[:, :-1, 2] - reference_states[:, :-1, 2]
        dev_yaw = torch.atan2(torch.sin(yaw_diff), torch.cos(yaw_diff))
        # -------------------------------------------------------------------------

        dev_vlon = states[:, :-1, 3] - reference_states[:, :-1, 3]

        stage_residual = torch.stack([dev_xpos, dev_ypos, dev_yaw, dev_vlon, controls[:, :, 0], controls[:, :, 1]],
                                     dim=-1)
        stage_cost = 0.5 * ((stage_residual ** 2) * self.W).sum(dim=-1).mean()

        dev_xpos_e = states[:, -1, 0] - reference_states[:, -1, 0]
        dev_ypos_e = states[:, -1, 1] - reference_states[:, -1, 1]

        # --- FIX: Normalize terminal yaw error to [-pi, pi] ---
        yaw_diff_e = states[:, -1, 2] - reference_states[:, -1, 2]
        dev_yaw_e = torch.atan2(torch.sin(yaw_diff_e), torch.cos(yaw_diff_e))
        # ------------------------------------------------------

        dev_vlon_e = states[:, -1, 3] - reference_states[:, -1, 3]

        terminal_residual = torch.stack([dev_xpos_e, dev_ypos_e, dev_yaw_e, dev_vlon_e], dim=-1)
        terminal_cost = 0.5 * ((terminal_residual ** 2) * self.We).sum(dim=-1).mean()

        v_lon, psi_dot, a_lon = states[:, :-1, 3], states[:, :-1, 5], states[:, :-1, 7]
        a_lat = v_lon * psi_dot

        is_braking = a_lon < 0
        is_low_speed = v_lon <= 11.0
        a_xmax = torch.where(is_braking,
                             torch.where(is_low_speed, torch.full_like(a_lon, 4.5), torch.full_like(a_lon, 3.5)),
                             torch.where(is_low_speed, torch.full_like(a_lon, 3.0), torch.full_like(a_lon, 2.5)))

        h_val = (a_lon / (a_xmax + 1e-6)) ** 2 + (a_lat / self.a_ymax) ** 2
        acc_violation = F.relu(h_val - 1.0)
        penalty_cost = (self.L1_pen * acc_violation + self.L2_pen * (acc_violation ** 2)).mean()

        return stage_cost + terminal_cost + penalty_cost