import yaml

from energies_dglm import U1, U2, U3, U4
from model_dglm import NormalizingFlow
from plots_dglm import plot

import os
import argparse

import numpy as np
import math

from tqdm import tqdm

import torch
import torch.nn as nn


def flow_log_density(z, sum_log_det):
    log_q0 = -.5 * (z**2 + np.log(2*np.pi)).sum(dim = 1)
    return log_q0 - sum_log_det

def train_flow(cfg, energy, n_flows, device):
    flow = NormalizingFlow(data_dim=cfg['model']['data_dim'], n_flows=n_flows, random_seed=cfg['random_seed']).to(device)
    optimizer = torch.optim.Adam(flow.parameters(), lr=1e-2)

    training_loss = []

    for i, epoch in enumerate( tqdm( range( cfg['training']['n_epochs']) ) ):
        # 1. Generate a batch of samples from the initial density (Gaussian)
        z_0 = torch.randn(cfg['training']['batch_size'], cfg['model']['data_dim']).to(device)

        # 2. Flow samples through the model
        z_k, sum_log_det = flow(z_0)

        # 3. Evaluate exact density
        exact_log_density = -eval(energy)(z_k).to(device)

        # 4. Evaluate flow density
        approx_log_density = flow_log_density(z_0, sum_log_det)

        # 5. Compute loss
        loss = (approx_log_density - exact_log_density).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        training_loss.append(loss.item())

        # Update tqdm
        if i%1000 == 0:
            tqdm.write(f"\tEnergy: {energy}, Flows: {n_flows}, Epoch {i+1}/{cfg['training']['n_epochs']}, Loss: {loss.item():.4f}")

    torch.save(flow.state_dict(), os.path.join(cfg['training']['save_directory'], f'flow_dglm_{energy}_{n_flows}.pt'))

    return training_loss



def train(cfg):
    device = cfg['device']

    energies = cfg['model']['energies']
    n_flows = cfg['model']['n_flows']

    losses = []

    for energy_idx, energy in enumerate(energies):

        for n_flow in n_flows:
            loss = train_flow(cfg, energy=energy, n_flows = n_flow, device = device)

            losses.append(loss)

    return losses


def main(config_path):
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
    if not cfg['load_pretrained']:
        train(cfg)
        plot(cfg)
    else:
        plot(cfg)
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config_dglm.yaml', help="Path to config file")
    args = parser.parse_args()

    main(args.config)
