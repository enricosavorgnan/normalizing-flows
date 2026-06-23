from model_vae_nf import VAE

import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import plotly.express as px

import yaml
import argparse

from sklearn.manifold import TSNE

import torch
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms


def eval_and_plot(cfg):
    """
    This method provides information about a pre-trained model. To do so, the voice 'save / load_pretrained' should be set to true.
    In particular, a batch of data is sampled and sent to the pre-trained model.
    A comparison of the data and their reconstruction is plotted.
    A qualitative overview of the model's probability density function is plotted.
    """
    # 1. Load the model
    device = torch.device(cfg['device'])
    model = VAE(n_layers = cfg['model']['n_layers'],
                n_flows = cfg['model']['n_flows'],
                input_dim=cfg['model']['input_dim'],
                latent_dim=cfg['model']['latent_dim'],
                hidden_dim=cfg['model']['hidden_dim'],
                batch_size=cfg['model']['batch_size']).to(device)
    # If there exist a checkpoint, load it
    if cfg['save']['load_pretrained']:
        checkpoint = torch.load(os.path.join(cfg['save']['save_directory'], str(cfg['save']['final_model_name'])), map_location=device)
        model.load_state_dict(checkpoint)
    model.eval()
    print("Model loaded for evaluation.")

    # 2. Load the data
    transform = transforms.Compose([transforms.ToTensor(), transforms.Lambda(lambda x: (x > 0.5).float())])
    download = cfg['data']['download_data']
    test_dataset = datasets.MNIST(cfg['data']['data_path'], train=False, download=download, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=cfg['data']['batch_size'], shuffle=False)
    print("Data loaded for evaluation.")

    # 3. Obtain reconstructed data
    total_z_k = []
    total_z_0 = []
    total_targets = []
    with torch.no_grad():
        for test_batch_idx, (test_data, targets) in enumerate(test_loader):
            test_data = test_data.to(device).view(-1, 784)

            z_k_test, log_q0_test, sum_log_det_test, reconstructed_data_test, z_0_test = model(test_data)

            test_loss = model.loss(reconstructed_data_test, test_data, z_k_test, log_q0_test, sum_log_det_test)

            total_targets.append(targets)
            total_z_k.append(z_k_test)
            total_z_0.append(z_0_test)

    print(len(total_z_0))
    print(f"Test Loss: {test_loss / len(test_data):.4f}")


    # 4. Plot original vs reconstructed data in a 10x20 grid
    n = min(test_data.size(0), 100)
    originals = test_data[:n]
    reconstructions = torch.sigmoid(reconstructed_data_test)[:n]
    # Reshape to (N, 1, 28, 28)
    comparison = torch.stack([originals, reconstructions], dim=1).view(-1, 1, 28, 28)
    # Create the grid
    grid = torchvision.utils.make_grid(comparison.cpu(), nrow=20, padding=2, pad_value=1)
    # Prepare for Plotly (C, H, W) -> (H, W, C)
    grid_np = grid.permute(1, 2, 0).numpy()
    # Plot
    fig = px.imshow(grid_np, title="Original (Odd cols) vs Reconstructed (Even cols)")
    fig.update_layout(coloraxis_showscale=False, xaxis=dict(showticklabels=False), yaxis=dict(showticklabels=False))
    # Save the figure
    torchvision.utils.save_image(grid, os.path.join(cfg['evaluation']['save_directory'], "reconstruction_comparison.png"))


    # 5. Plot Latent Space Density (Aggregate Posterior)
    # total_z_k is a list of tensors, concatenate them
    z_k_test = torch.cat(total_z_k, dim=0)
    z_k_test = z_k_test.cpu().numpy()
    # Create a DataFrame for cleaner handling in Plotly
    df_latent = pd.DataFrame(z_k_test[:, 2:4], columns=['z1', 'z2'])
    # Create a Density Contour plot with Marginal Histograms
    fig = px.density_contour( df_latent,x='z1',y='z2',title="Latent Space Density: Aggregate Posterior q(z)", labels={'z1': 'Latent Dim 1', 'z2': 'Latent Dim 2'},marginal_x="histogram",marginal_y="histogram",)
    # Scatter points on top (with low opacity)
    fig.add_trace(px.scatter(df_latent, x='z1', y='z2', opacity=0.2).update_traces(marker=dict(size=3, color='black')).data[0])
    fig.update_layout(template="plotly_white",autosize=False,width=800,height=800,showlegend=False)
    # Save the figure
    fig.write_image(os.path.join(cfg['evaluation']['save_directory'], "latent_density_posterior.png"))


    # 6. Same but for the prior p(z)
    # total_z_0 is a list of tensors, concatenate them
    z_0_test = torch.cat(total_z_0, dim=0).cpu().numpy()
    # Create a DataFrame for cleaner handling in Plotly
    df_latent_z0 = pd.DataFrame(z_0_test[:, 2:4], columns=['z1', 'z2'])
    # Create a Density Contour plot with Marginal Histograms
    fig = px.density_contour( df_latent_z0,x='z1',y='z2',title="Latent Space Density: Aggregate Posterior q(z)", labels={'z1': 'Latent Dim 1', 'z2': 'Latent Dim 2'},marginal_x="histogram",marginal_y="histogram",)
    # Scatter points on top (with low opacity)
    fig.add_trace(px.scatter(df_latent_z0, x='z1', y='z2', opacity=0.2).update_traces(marker=dict(size=3, color='black')).data[0])
    fig.update_layout(template="plotly_white",autosize=False,width=800,height=800,showlegend=False)
    # Save the figure
    fig.write_image(os.path.join(cfg['evaluation']['save_directory'], "latent_density_prior.png"))


    # 6. t-SNE plot of the latent space colored by digit class
    targets = torch.cat(total_targets, dim=0).cpu().numpy()
    tsne = TSNE(n_components=2, random_state=42)
    z_k_2d = tsne.fit_transform(z_k_test)
    df_tsne = pd.DataFrame(z_k_2d, columns=['TSNE1', 'TSNE2'])
    df_tsne['Digit'] = targets
    fig = px.scatter(df_tsne, x='TSNE1', y='TSNE2', color='Digit', title="t-SNE of Latent Space Colored by Digit Class", labels={'TSNE1': 't-SNE Dim 1', 'TSNE2': 't-SNE Dim 2'})
    fig.update_layout(template="plotly_white",autosize=False,width=800,height=800)
    # Save the figure
    fig.write_image(os.path.join(cfg['evaluation']['save_directory'], "tsne_latent_space.png"))

    return


def train(cfg):
    # 1. Load device
    device = torch.device(cfg['device'])

    # 2. Load data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x > 0.5).float())
    ])
    download = cfg['data']['download_data']

    train_dataset = datasets.MNIST(cfg['data']['data_path'], train=True, download=download, transform=transform)
    test_dataset = datasets.MNIST(cfg['data']['data_path'], train=False, download=download, transform=transform)

    val_size = int(cfg['data']['validation_split'] * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_dataset, validation_dataset = torch.utils.data.random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=cfg['data']['batch_size'], shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=cfg['data']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=cfg['data']['batch_size'], shuffle=False)

    # 3. Initialize the model
    model = VAE(n_layers = cfg['model']['n_layers'],
                    n_flows = cfg['model']['n_flows'],
                    input_dim=cfg['model']['input_dim'],
                    latent_dim=cfg['model']['latent_dim'],
                    hidden_dim=cfg['model']['hidden_dim'],
                    batch_size=cfg['model']['batch_size']).to(device)
    # If there exist a checkpoint, load it
    if cfg['save']['load_pretrained']:
        checkpoint = torch.load(os.path.join(cfg['save']['save_directory'], str(cfg['save']['final_model_name'])), map_location=device)
        model.load_state_dict(checkpoint)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'])

    # 4. Training Loop
    model.train()
    os.makedirs(cfg['save']['save_directory'], exist_ok=True)

    for epoch in range(1, cfg['training']['n_epochs'] + 1):
        total_loss_train = 0
        total_loss_val = 0

        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')

        for batch_idx, (data, _) in enumerate(progress_bar):
            model.train()

            data = data.to(device).view(-1, 784)

            optimizer.zero_grad()

            # Forward
            z_k, log_q0, sum_log_det, reconstructed_data, _ = model(data)

            # Loss
            loss = model.loss(reconstructed_data, data, z_k, log_q0, sum_log_det)

            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.)

            optimizer.step()

            total_loss_train += loss.item()

            # Validation step
            model.eval()
            with torch.no_grad():
                for val_batch_idx, (val_data, _) in enumerate(validation_loader):
                    val_data = val_data.to(device).view(-1, 784)

                    z_k_val, log_q0_val, sum_log_det_val, reconstructed_data_val, _ = model(val_data)

                    val_loss = model.loss(reconstructed_data_val, val_data, z_k_val, log_q0_val, sum_log_det_val)

                    total_loss_val += val_loss.item()

            # Show progress (both training and validation loss)
            progress_bar.set_postfix({'Train Loss': total_loss_train / (batch_idx + 1),
                                      'Validation Loss': total_loss_val / (val_batch_idx + 1) })

        average_training_loss = total_loss_train / len(train_loader)
        average_validation_loss = total_loss_val / len(validation_loader)
        print(f"Epoch {epoch}:\t | Average Training Loss: {average_training_loss:.4f}\t | Average Validation Loss: {average_validation_loss:.4f}")

        # Checkpoint
        if epoch % cfg['save']['checkpoint_interval'] == 0 and epoch != 0:
            # assert final_model_name is a valid .pt file:
            assert cfg['save']['final_model_name'].endswith('.pt'), "Final model name must be a .pt file"

            torch.save(model.state_dict(), os.path.join(cfg['save']['save_directory'], str(cfg['save']['final_model_name']) ))

    model.eval()
    total_loss_test = 0
    with torch.no_grad():
        for test_batch_idx, (test_data, _) in enumerate(test_loader):
            test_data = test_data.to(device).view(-1, 784)

            z_k_test, log_q0_test, sum_log_det_test, reconstructed_data_test, _ = model(test_data)

            test_loss = model.loss(reconstructed_data_test, test_data, z_k_test, log_q0_test, sum_log_det_test)

            total_loss_test += test_loss

    print(f"Test Loss: {total_loss_test / len(test_loader):.4f}\t |\t Train Loss: {average_training_loss:.4f}\t |\t Validation Loss: {average_validation_loss:.4f}")

    torch.save(model.state_dict(), os.path.join(cfg['save']['save_directory'], "model_final.pt" ))

    return


def main(config_path):

    try:
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Config file {config_path} not found. Exiting.")
        return

    if cfg['do'] == "train":
        train(cfg)
        cfg['save']['load_pretrained'] = True
        with open(config_path, 'w') as f:
            yaml.dump(cfg, f)
    elif cfg['do'] == "eval":
        eval_and_plot(cfg)
    else:
        print(f"Nothing found to do. Check the file {config_path} at the key 'do'.")

    return




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config.yaml', help="Path to config file")
    args = parser.parse_args()

    main(args.config)

