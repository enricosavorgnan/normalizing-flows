import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

"""
The implementation follows the paper by Rezende and Mohamed, 2015, Variational Inference with Normalizing Flows 
"""

class PlanarFlow(nn.Module):
    """
    The transformation is the following: f(z_i) = z_i + u * h(w^T @ z_i + b).
    Parameters are static (not stored here) for computational ease.
    """

    def __init__(self):
        super().__init__()
        self.h = nn.Tanh()
        self.h_prime = lambda z: 1- self.h(z) ** 2

    def forward(self, z, u, w, b):
        # 1. Enforce invertibility: w^T * u >= -1
        uw = torch.sum(w * u, dim = 1, keepdim = True)
        m = -1 + torch.log(1 + torch.exp(uw))
        w_norm = torch.sum(w**2, dim=1, keepdim=True)
        u_hat = u + (m - uw) * w / (w_norm+1e-10)

        # 2. Apply the Planar Flow transformation
        linear_term = torch.sum(w * z, dim=1, keepdim=True) + b
        z_next = z + u_hat * self.h(linear_term)

        # 3. Calculate the log determinant
        psi = self.h_prime(linear_term) * w
        log_det = torch.log( torch.abs(1 + torch.sum(u_hat * psi, dim=1, keepdim=True) + 1e-10 ))

        return z_next, log_det


class VAE(nn.Module):
    """
    A Variational Autoencoder with Normalizing Flow approximate posterior.
    """

    def __init__(self, n_layers: int = 3, n_flows: int = 10, input_dim: int = 784, latent_dim: int = 40, hidden_dim: list = [256, 128, 64], batch_size: int = 32):
        super().__init__()

        assert len(hidden_dim) == n_layers

        self.n_layers = n_layers
        self.n_flows = n_flows
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.batch_size = batch_size

        encoder_layers = []
        for i in range(self.n_layers):
            in_dim = self.input_dim if i == 0 else self.hidden_dim[i-1]
            out_dim = self.hidden_dim[i]
            encoder_layers.append(nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU()))
        self.encoder = nn.Sequential(*encoder_layers)

        self.mu_0 = nn.Linear(self.hidden_dim[-1], latent_dim)
        self.logvar_0 = nn.Linear(self.hidden_dim[-1], latent_dim)

        self.params_per_flow = 2 * self.latent_dim + 1 # Planar Flow. So params are w, u, b
        self.total_flow_params = self.n_flows * self.params_per_flow
        self.flow_params_0 = nn.Linear(self.hidden_dim[-1], self.total_flow_params)

        self.flow_layers = PlanarFlow()

        decoder_layers = []
        for i in range(self.n_layers):
            in_dim = self.latent_dim if i==0 else self.hidden_dim[-i]
            out_dim = self.hidden_dim[-i-1]
            decoder_layers.append(nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU()))
        decoder_layers.append(nn.Linear(self.hidden_dim[0], self.input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        self._init_weights()


    def _init_weights(self):
        """
        Initialize parameters.
        Parameters are drown from a Gaussian distribution with Mean 0.0 and Standard Deviation 0.01
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean = .0, std = .01)


    def _loglikelihood_gaussian(self, logvar, x):
        return -.5 * torch.sum( np.log(2*np.pi) + logvar + x ** 2, dim = 1)


    def loss(self, reconstructed_data, x, z, log_q0, sum_log_det):
        """
        Computes the loss as the Negative ELBO:
        LOSS = 𝔼_q [ln q₀(z₀)] - 𝔼_q [log p(x, z_k)] - 𝔼_q [∑_k ln |1 + u_k ^T ψ(z_k)|]
        """
        log_p_x_cond_z = -F.binary_cross_entropy_with_logits(reconstructed_data, x, reduction='sum')

        log_p_z = torch.sum(self._loglikelihood_gaussian(logvar=torch.zeros_like(z), x=z))

        log_q0_sum = log_q0.sum()
        log_det_sum = sum_log_det.sum()

        elbo = log_p_x_cond_z + log_p_z + log_det_sum - log_q0_sum

        return -elbo / self.batch_size


    def encode(self, x):
        h = self.encoder(x)
        return h


    def flow(self, z):
        # 1. Find μ₀, logσ₀, params₀
        mu_0, logvar_0, flow_params_0 = self.mu_0(z), self.logvar_0(z), self.flow_params_0(z)
        std_0 = torch.exp(.5 * logvar_0)
        flow_params_reshaped = flow_params_0.view(self.batch_size, self.n_flows, self.params_per_flow)

        # 2. Reparameterization trick
        eps = torch.randn_like(mu_0)
        z = mu_0 + std_0 * eps

        # 3. Infer initial loglikelihood
        log_q0 = self._loglikelihood_gaussian(logvar = logvar_0, x=eps)

        # 4. Apply the Planar Flow
        sum_log_det = 0
        for k in range(self.n_flows):
            params_k = flow_params_reshaped[:, k, :]

            u_k = params_k[:, :self.latent_dim]
            w_k = params_k[:, self.latent_dim:2*self.latent_dim]
            b_k = params_k[:, -1].unsqueeze(1)

            # Transform
            z, log_det_k = self.flow_layers(z, u_k, w_k, b_k)
            sum_log_det += log_det_k

        return z, log_q0, sum_log_det


    def decode(self, z):
        h = self.decoder(z)
        return h


    def forward(self, x):

        # 1. Encode data
        encoded_data = self.encode(x)

        # 2. Apply the Flow
        z, log_q0, sum_log_det = self.flow(encoded_data)

        # 3. Decode data
        reconstructed_data = self.decode(z)

        return z, log_q0, sum_log_det, reconstructed_data, encoded_data