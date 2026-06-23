import numpy as np

import torch
import torch.nn as nn


class PlanarFlow(nn.Module):
    """
    # TODO
    """
    def __init__(self, data_dim: int = 2, random_seed: int = 0):
        super().__init__()
        torch.manual_seed(random_seed)

        self.u = nn.Parameter(torch.rand(data_dim)*.01)
        self.w = nn.Parameter(torch.rand(data_dim)*.01)
        self.b = nn.Parameter(torch.rand(1)*.01)

        self.h = nn.Tanh()
        self.h_prime = lambda x: 1 - self.h(x) ** 2


    def _constrain_u(self):
        uw = torch.dot(self.w, self.u)
        m = -1 + torch.log(1 + torch.exp(uw))
        w_norm = torch.norm(self.w)**2
        constrained_u = self.u + (m - uw) * self.w / (w_norm+1e-15)
        return constrained_u

    def forward(self, z):
        # 1. Constrain u
        constr_u = self._constrain_u()

        # Apply the transformation
        linear_term = torch.sum(self.w * z, dim=1, keepdim=True) + self.b
        z_next = z + constr_u * self.h(linear_term)

        # Calculate the log determinant
        psi = self.h_prime(linear_term) * self.w
        log_det = torch.log( torch.abs(1 + torch.sum(constr_u * psi, dim=1, keepdim=True) + 1e-15))

        return z_next, log_det



class NormalizingFlow(nn.Module):

    def __init__(self, n_flows, data_dim: int = 2, random_seed: int = 0):
        super().__init__()

        self.flows = nn.Sequential( *(PlanarFlow(data_dim, random_seed) for _ in range(n_flows)))


    def forward(self, z):
        sum_log_det = 0
        for flow in self.flows:
            z, log_det = flow(z)
            sum_log_det += log_det

        return z, sum_log_det