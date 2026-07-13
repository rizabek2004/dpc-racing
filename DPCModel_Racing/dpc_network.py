import torch
import torch.nn as nn
from DPCModel_Racing.controller_network import ControllerNetwork
from DPCModel_Racing.vehicle_dynamics import VehicleDynamicsModel


class RPC_Network(nn.Module):
    def __init__(self, params: dict):
        super(RPC_Network, self).__init__()
        self.controller = ControllerNetwork(params)
        self.dynamics_model = VehicleDynamicsModel(params)