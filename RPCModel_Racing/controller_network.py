import torch
import torch.nn as nn

class ControllerNetwork(nn.Module):
    def __init__(self, params: dict):
        super(ControllerNetwork, self).__init__()
        self.params = params
        input_dim = self.params["feature_dim"] + self.params["preview_horizon"] * 3

        self.layers = nn.Sequential(
            nn.Linear(in_features=input_dim, out_features=256),
            nn.GELU(),
            nn.Linear(in_features=256, out_features=256),
            nn.GELU(),
            nn.Linear(in_features=256, out_features=256),
            nn.GELU(),
            nn.Linear(in_features=256, out_features=2)
        )

        self.jerk_max, self.jerk_min = params["jerk_max"], params["jerk_min"]
        self.omega_f_max, self.omega_f_min = params["omega_f_max"], params["omega_f_min"]

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        output = self.layers(features)
        jerk, omega_f = output[:, 0], output[:, 1]

        jerk = torch.tanh(jerk) * (self.jerk_max - self.jerk_min) / 2 + (self.jerk_max + self.jerk_min) / 2
        omega_f = torch.tanh(omega_f) * (self.omega_f_max - self.omega_f_min) / 2 + (self.omega_f_max + self.omega_f_min) / 2

        return torch.stack([jerk, omega_f], dim=1)