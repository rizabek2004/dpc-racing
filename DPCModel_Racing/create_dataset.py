import json
import torch
import numpy as np
from torch.utils.data import Dataset


class RacingDataset(Dataset):
    def __init__(self, params: dict, tracks: list = None):
        super().__init__()
        self.wheelbase = params.get("wheelbase", params.get("l", 3.128))
        self.T_RPC = params["T_RPC"]

        # Max curriculum horizon is 60. Force N to fit max curriculum + preview window.
        self.max_Np = 60
        self.preview_horizon = params["preview_horizon"]
        self.N = self.max_Np + self.preview_horizon  # 70 points total

        traj_list = []
        if tracks is not None:
            for track in tracks:
                with open(track, "r") as f:
                    traj = json.load(f)
                traj_list.append(self.extract_trajectory(traj))

        self.datapoints = []
        for traj in traj_list:
            traj_len = traj.shape[1]
            # Sample starting indices across the entire track length
            for idx in range(traj_len):
                self.datapoints.append(self.collect_traj_points(idx, traj))

    def extract_trajectory(self, traj: dict) -> torch.Tensor:
        """
        Convert the pre-interpolated JSON trajectory to a (state_dim, traj_len) tensor.
        States: [x, y, psi, v_lon, v_lat, psi_dot, delta_f, acc]
        """
        x_pos = torch.tensor(traj["pos_x"], dtype=torch.float32)
        y_pos = torch.tensor(traj["pos_y"], dtype=torch.float32)
        psi = self._postprocess_yaw(torch.tensor(traj["ref_yaw"], dtype=torch.float32))
        v_lon = torch.tensor(traj["ref_v"], dtype=torch.float32)

        if "v_lat" in traj:
            v_lat = torch.tensor(traj["v_lat"], dtype=torch.float32)
        else:
            v_lat = torch.zeros_like(x_pos)

        dx = torch.diff(x_pos)
        dx = torch.cat([dx, dx[-1:]])
        dy = torch.diff(y_pos)
        dy = torch.cat([dy, dy[-1:]])
        dyaw = torch.diff(psi)
        dyaw = torch.cat([dyaw, dyaw[-1:]])
        dyaw = torch.atan2(torch.sin(dyaw), torch.cos(dyaw))

        ds = torch.sqrt(dx ** 2 + dy ** 2)
        ds = torch.where(ds == 0, torch.tensor(1e-6, dtype=ds.dtype), ds)

        kappa = dyaw / ds
        psi_dot = kappa * v_lon
        delta_f = torch.atan(kappa * self.wheelbase)
        acc = torch.tensor(traj["ref_acc"], dtype=torch.float32)

        return torch.stack(
            [x_pos, y_pos, psi, v_lon, v_lat, psi_dot, delta_f, acc], dim=0
        )

    def _postprocess_yaw(self, yaw: torch.Tensor) -> torch.Tensor:
        yaw = torch.fmod(yaw, 2 * torch.pi)
        yaw[yaw < 0] += 2 * torch.pi
        return yaw

    def collect_traj_points(self, start_idx: int, trajectory: torch.Tensor) -> torch.Tensor:
        """
        Extracts N sequential points using safe cyclic wrap-around.
        """
        traj_len = trajectory.shape[1]
        end_idx = start_idx + self.N

        if end_idx <= traj_len:
            chunk = trajectory[:, start_idx:end_idx]
        else:
            remainder = end_idx - traj_len
            chunk = torch.cat([trajectory[:, start_idx:], trajectory[:, :remainder]], dim=1)

        return chunk.T.contiguous()

    def add_dagger_data(self, new_sequences: list):
        """
        Allows Phase 2 dynamic distribution correction by appending visited state trajectories.
        Each sequence should be a tensor of shape (N, state_dim).
        """
        for seq in new_sequences:
            if seq.shape == (self.N, seq.shape[1]):
                self.datapoints.append(seq.clone().cpu())

    def __len__(self) -> int:
        return len(self.datapoints)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self.datapoints[idx]