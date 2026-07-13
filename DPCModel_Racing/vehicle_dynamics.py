import torch.nn as nn
import torch

class VehicleDynamicsModel(nn.Module):
    def __init__(self, params: dict):
        super(VehicleDynamicsModel, self).__init__()
        self.dt = params["T_RPC"]
        self.l, self.lf, self.lr = params["l"], params["lf"], params["lr"]
        self.m, self.Iz = params["m"], params["Iz"]
        self.rho, self.A, self.Cd = params["rho"], params["A"], params["Cd"]
        self.fr_0, self.fr_1, self.fr_4 = params["fr_0"], params["fr_1"], params["fr_4"]
        self.B_f, self.C_f, self.D_f, self.E_f = params["B_f"], params["C_f"], params["D_f"], params["E_f"]
        self.B_r, self.C_r, self.D_r, self.E_r = params["B_r"], params["C_r"], params["D_r"], params["E_r"]

    def integrate_runge_kutta(self, current_state: torch.Tensor, control_inputs: torch.Tensor) -> torch.Tensor:
        k_1 = self.dynamics_network(current_state, control_inputs)
        k_2 = self.dynamics_network(current_state + k_1 * self.dt / 2, control_inputs)
        k_3 = self.dynamics_network(current_state + k_2 * self.dt / 2, control_inputs)
        k_4 = self.dynamics_network(current_state + k_3 * self.dt, control_inputs)

        slope = 1/6 * (k_1 + 2 * k_2 + 2 * k_3 + k_4)
        return slope

    def dynamics_network(self, current_state: torch.Tensor, control_inputs: torch.Tensor) -> torch.Tensor:
        x_pos, y_pos, psi, v_lon, v_lat, psi_dot, delta_f, acc = torch.split(current_state, 1, dim=1)
        jerk, omega_f = torch.split(control_inputs, 1, dim=1)

        abs_v = torch.sqrt(v_lon ** 2 + v_lat ** 2)

        x_pos_dot = v_lon * torch.cos(psi) - v_lat * torch.sin(psi)
        y_pos_dot = v_lon * torch.sin(psi) + v_lat * torch.cos(psi)

        eps = 1e-3
        condition = v_lon > eps
        safe_v_lon = torch.clamp(v_lon, min=eps) # FIX: Prevents NaN in backward pass

        alpha_f = torch.where(
            condition,
            delta_f - torch.atan((v_lat + self.lf * psi_dot) / safe_v_lon),
            torch.zeros_like(v_lon)
        )

        alpha_r = torch.where(
            condition,
            torch.atan((self.lr * psi_dot - v_lat) / safe_v_lon),
            torch.zeros_like(v_lon)
        )

        F_f_tire = self.D_f * torch.sin(self.C_f * torch.atan(
            self.B_f * alpha_f - self.E_f * (self.B_f * alpha_f - torch.atan(self.B_f * alpha_f))))
        F_r_tire = self.D_r * torch.sin(self.C_r * torch.atan(
            self.B_r * alpha_r - self.E_r * (self.B_r * alpha_r - torch.atan(self.B_r * alpha_r))))

        F_z_r = self.m * 9.81 * self.lf / self.l
        F_z_f = self.m * 9.81 * self.lr / self.l

        fr = self.fr_0 + self.fr_1 * abs_v / 100 + self.fr_4 * (abs_v / 100) ** 4
        F_d = self.m * acc
        F_aero = 0.5 * self.rho * self.A * self.Cd * v_lon ** 2

        F_r_r, F_r_f = fr * F_z_r, fr * F_z_f

        F_xf = -F_r_f
        F_xr = F_d - F_r_r - F_aero

        Fmax_f = (F_z_f ** 2 + (self.C_f * F_z_f) ** 2) ** 0.5
        Fmax_r = (F_z_r ** 2 + (self.C_r * F_z_r) ** 2) ** 0.5
        Gy_f = torch.clamp(F_xf / Fmax_f, min=-0.98, max=0.98)
        Gy_r = torch.clamp(F_xr / Fmax_r, min=-0.98, max=0.98)
        F_yf = F_f_tire * torch.cos(torch.asin(Gy_f))
        F_yr = F_r_tire * torch.cos(torch.asin(Gy_r))

        v_lon_dot = 1 / self.m * (F_xr - F_yf * torch.sin(delta_f) + F_xf * torch.cos(delta_f) + self.m * v_lat * psi_dot)
        v_lat_dot = 1 / self.m * (F_yr + F_yf * torch.cos(delta_f) + F_xf * torch.sin(delta_f) - self.m * v_lon * psi_dot)

        psi_dot_dot = 1 / self.Iz * (self.lf * (F_yf * torch.cos(delta_f) + F_xf * torch.sin(delta_f)) - self.lr * F_yr)

        xdot = torch.cat([x_pos_dot, y_pos_dot, psi_dot, v_lon_dot, v_lat_dot, psi_dot_dot, omega_f, jerk], dim=1)
        return xdot

    def forward(self, current_state: torch.Tensor, control_inputs: torch.Tensor) -> torch.Tensor:
        next_state = current_state + self.dt * self.integrate_runge_kutta(current_state, control_inputs)
        x_pos = next_state[:, 0:1]
        y_pos = next_state[:, 1:2]
        yaw = next_state[:, 2:3]
        v_lon = next_state[:, 3:4]
        v_lat = next_state[:, 4:5]
        psi_dot = next_state[:, 5:6]
        delta_f = next_state[:, 6:7]
        acc = next_state[:, 7:8]

        yaw_wrapped = torch.fmod(yaw, 2 * torch.pi)
        yaw_wrapped = torch.where(yaw_wrapped < 0, yaw_wrapped + 2 * torch.pi, yaw_wrapped)

        delta_f_clamped = torch.clamp(delta_f, min=-0.61, max=0.61)

        return torch.cat([x_pos, y_pos, yaw_wrapped, v_lon, v_lat, psi_dot, delta_f_clamped, acc], dim=1)