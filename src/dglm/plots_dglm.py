import os
import torch
import numpy as np
import yaml
import math
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.interpolate import griddata

# Import project modules
# Ensure these files are in the same directory or accessible via path
from model_dglm import NormalizingFlow
import energies_dglm as energies_module

# --- Configuration Constants ---
PLOT_RESOLUTION = 300  # Resolution for the grid (300x300 points)
PLOT_LIMITS = 4.0      # Plot range [-4, 4]
SAMPLING_LIMITS = 6.0  # Source sampling range (slightly larger to account for flow expansion)
COLORSCALE = 'Thermal' # Professional visualization colorscale

def get_target_density(energy_name, resolution=PLOT_RESOLUTION, limits=PLOT_LIMITS, device='cpu'):
    """
    Computes the exact target density p(z) = exp(-U(z)) on a regular grid.
    """
    # 1. Create Regular Grid
    x = np.linspace(-limits, limits, resolution)
    y = np.linspace(-limits, limits, resolution)
    xx, yy = np.meshgrid(x, y)

    # 2. Convert to Tensor
    z = torch.tensor(np.concatenate((xx.reshape(-1, 1), yy.reshape(-1, 1)), axis=1),
                     dtype=torch.float, device=device)

    # 3. Get Energy Function dynamically
    try:
        energy_fn = getattr(energies_module, energy_name)
    except AttributeError:
        raise ValueError(f"Energy function '{energy_name}' not found in energies_dglm.py")

    # 4. Compute Density
    with torch.no_grad():
        energy_val = energy_fn(z)
        # Target density is unnormalized: p(z) = exp(-U(z))
        density = torch.exp(-energy_val).cpu().numpy().reshape(resolution, resolution)

    return xx, yy, density

def get_flow_density(flow, resolution=PLOT_RESOLUTION, limits=PLOT_LIMITS, samp_limits=SAMPLING_LIMITS, device='cpu'):
    """
    Computes the learned density q_K(z) by pushing a base Gaussian through the flow
    and using Change of Variables + Grid Interpolation.
    """
    flow.to(device)
    flow.eval()

    # 1. Create Source Grid (Base Distribution q0)
    x_src = np.linspace(-samp_limits, samp_limits, resolution)
    y_src = np.linspace(-samp_limits, samp_limits, resolution)
    xx_src, yy_src = np.meshgrid(x_src, y_src)

    z0 = torch.tensor(np.concatenate((xx_src.reshape(-1, 1), yy_src.reshape(-1, 1)), axis=1),
                      dtype=torch.float, device=device)

    # 2. Pass through Flow
    with torch.no_grad():
        zk, sum_log_det = flow(z0)

        # 3. Calculate q_K(zk) = q_0(z0) * exp(-sum_log_det)
        log_2pi = math.log(2 * math.pi)
        log_q0 = -0.5 * (log_2pi + z0.pow(2).sum(1))

        # --- FIX IS HERE ---
        # Ensure shapes match: (N) - (N)
        # sum_log_det is likely (N, 1), so we squeeze it to (N)
        log_qk = log_q0 - sum_log_det.squeeze()
        # -------------------

        qk = torch.exp(log_qk).cpu().numpy()
        zk_np = zk.cpu().numpy()

    # 4. Interpolate onto Regular Target Grid
    grid_x, grid_y = np.meshgrid(
        np.linspace(-limits, limits, resolution),
        np.linspace(-limits, limits, resolution)
    )

    density_interp = griddata(
        (zk_np[:, 0], zk_np[:, 1]),
        qk,
        (grid_x, grid_y),
        method='linear',
        fill_value=0.0
    )

    return grid_x, grid_y, density_interp

def plot(cfg):
    """
    Main orchestration function.
    Generates a matrix plot: Rows=Energies, Cols=Real PDF + Flow(K1, K2...)
    """
    energies = cfg['model']['energies']
    n_flows_list = cfg['model']['n_flows']
    save_dir = cfg['training'].get('save_directory', '.')
    device = 'cpu' # Use CPU for plotting to prevent OOM on large grids

    # Define Subplot Structure
    # Cols = 1 (Target) + len(n_flows)
    n_rows = len(energies)
    n_cols = 1 + len(n_flows_list)

    # Generate Subplot Titles
    titles = []
    for energy in energies:
        titles.append(f"{energy} Target")
        for k in n_flows_list:
            titles.append(f"U={energy}, K={k}")

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=titles,
        horizontal_spacing=0.02,
        vertical_spacing=0.1,
        shared_xaxes=True,
        shared_yaxes=True
    )

    print(f"Generating {n_rows}x{n_cols} comparison matrix...")

    for row_idx, energy_name in enumerate(energies):
        # --- 1. Plot Target Density (First Column) ---
        print(f"Processing {energy_name} Target...")
        xx, yy, density_tgt = get_target_density(energy_name, device=device)

        fig.add_trace(
            go.Heatmap(z=density_tgt, x=xx[0], y=yy[:,0], colorscale=COLORSCALE, showscale=False),
            row=row_idx + 1, col=1
        )

        # --- 2. Plot Flows (Subsequent Columns) ---
        for col_idx, n_flows in enumerate(n_flows_list):
            print(f"Processing {energy_name} Flow (K={n_flows})...")

            # Initialize and Load Model
            model_path = os.path.join(save_dir, f'flow_dglm_{energy_name}_{n_flows}.pt')

            if not os.path.exists(model_path):
                print(f"Warning: Checkpoint not found at {model_path}. Skipping subplot.")
                # Add a blank annotation placeholder
                fig.add_annotation(
                    text="Checkpoint<br>Missing",
                    xref=f"x{1 + col_idx + (row_idx * n_cols) + 1}",
                    yref=f"y{1 + col_idx + (row_idx * n_cols) + 1}",
                    showarrow=False
                )
                continue

            try:
                flow = NormalizingFlow(n_flows=n_flows, data_dim=cfg['model']['data_dim'])
                checkpoint = torch.load(model_path, map_location=device)

                # Handle state_dict if saved differently
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    flow.load_state_dict(checkpoint['model_state_dict'])
                else:
                    flow.load_state_dict(checkpoint)

                flow.to(device)

                # Compute Density
                xx_f, yy_f, density_flow = get_flow_density(flow, device=device)

                fig.add_trace(
                    go.Heatmap(z=density_flow, x=xx_f[0], y=yy_f[:,0], colorscale=COLORSCALE, showscale=False),
                    row=row_idx + 1, col=col_idx + 2
                )
            except Exception as e:
                print(f"Error processing {energy_name} K={n_flows}: {e}")

    # --- 3. Layout Formatting ---
    fig.update_layout(
        title_text="Variational Inference with Normalizing Flows",
        height=500 * n_rows,
        width=500 * n_cols,
        showlegend=False,
        template="plotly_white"
    )

    # Hide axis ticks for cleaner visual
    fig.update_xaxes(showticklabels=False, showgrid=False, zeroline=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, zeroline=False)

    # --- 4. Save and Show ---
    output_filename = cfg['path_plot']+'dglm_comparison_matrix.png'
    html_filename = cfg['path_plot']+'dglm_comparison_matrix.html'
    fig.write_image(output_filename)
    fig.write_html(html_filename)

    return