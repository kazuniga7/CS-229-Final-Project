import json
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

from utils.data_loader_utils import get_split_files, KIN_DIM, IMG_DIM
from models.mlp import MLP

DATA_DIR = "./data"
CHECKPOINTS_DIR = "./checkpoints"
RESULTS_DIR = "./results"
N_PER_CLASS = 100
GRID_POINTS = 300
SMOOTH_SIGMA = 5
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

TEMPORAL_RANGES = [(0.0, 1.0), (0.5, 1.0), (0.7, 1.0), (0.9, 1.0)]

# best window configs from tune_sliding_window.py
CONFIGS = {
    "img": dict(window_size=100, stride_frac=1.0, with_images=True, D=KIN_DIM + IMG_DIM),
    "kin": dict(window_size=10, stride_frac=0.5, with_images=False, D=KIN_DIM),
}


def _load_mlp_cfg(wi_str):
    path = os.path.join(RESULTS_DIR, f"best_mlp_config_{wi_str}.json")
    with open(path) as f:
        cfg = json.load(f)
    cfg['hidden_dims'] = tuple(cfg['hidden_dims'])
    return cfg


def _ckpt_key(window_size, stride_frac, temporal_range, wi_str):
    return f"sw_W{window_size}_SF{stride_frac}_TR{temporal_range[0]}-{temporal_range[1]}_{wi_str}_best.pt"


def _load_model(ckpt_path, input_dim, mlp_cfg):
    # load model weights and scaler from checkpoint
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = MLP(input_dim, hidden_dims=mlp_cfg['hidden_dims'], dropout=mlp_cfg['dropout'])
    model.load_state_dict(ckpt['model_state_dict'])
    model.scaler = ckpt['scaler']
    model.to(DEVICE)
    model.eval()
    return model


def _onset_curves(model, test_files, window_size, stride, with_images):
    failure_eps, success_eps = [], []
    for fname in test_files:
        if len(failure_eps) >= N_PER_CLASS and len(success_eps) >= N_PER_CLASS:
            break
        d = np.load(os.path.join(DATA_DIR, fname), allow_pickle=True)
        x = d["x"] if with_images else d["x"][:, :KIN_DIM]
        T, label = x.shape[0], int(d["y"])
        if T < window_size:
            continue

        # run sliding window across episode, collect P(success) at each position
        fractions, probs = [], []
        for t in range(0, T - window_size + 1, stride):
            window = x[t:t + window_size].flatten()[None].astype(np.float32)
            window_scaled = model.scaler.transform(window)
            with torch.no_grad():
                logit = model(torch.tensor(window_scaled, dtype=torch.float32).to(DEVICE))
            probs.append(torch.sigmoid(logit).item())
            fractions.append((t + window_size) / T)

        bucket = failure_eps if label == 0 else success_eps
        if len(bucket) < N_PER_CLASS:
            bucket.append((np.array(fractions), np.array(probs)))

    return failure_eps, success_eps


def _plot_onset(ax, failure_eps, success_eps):
    grid = np.linspace(0, 1, GRID_POINTS)

    # interpolate each episode to a common grid
    def to_grid(eps):
        return np.stack([np.interp(grid, f, p) for f, p in eps])

    # smooth the mean curves
    failure_mean = gaussian_filter1d(to_grid(failure_eps).mean(axis=0), sigma=SMOOTH_SIGMA)
    success_mean = gaussian_filter1d(to_grid(success_eps).mean(axis=0), sigma=SMOOTH_SIGMA)

    for f, p in failure_eps:
        ax.plot(f, p, color="red", alpha=0.04, linewidth=0.8)
    for f, p in success_eps:
        ax.plot(f, p, color="blue", alpha=0.04, linewidth=0.8)

    ax.plot(grid, failure_mean, color="red", linewidth=2.5, label=f"failure mean (n={len(failure_eps)})")
    ax.plot(grid, success_mean, color="blue", linewidth=2.5, label=f"success mean (n={len(success_eps)})")
    ax.axhline(0.5, color="black", linestyle="--", linewidth=1, label="threshold (0.5)")


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    _, _, test_files = get_split_files(DATA_DIR)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for wi_str, cfg in CONFIGS.items():
        window_size = cfg["window_size"]
        stride_frac = cfg["stride_frac"]
        with_images = cfg["with_images"]
        D = cfg["D"]
        stride = max(1, int(window_size * stride_frac))
        input_dim = window_size * D
        mlp_cfg = _load_mlp_cfg(wi_str)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"Failure onset curves — {wi_str}  (W={window_size}, stride={stride})  [P(success)]", fontsize=14)

        for ax, temporal_range in zip(axes.flatten(), TEMPORAL_RANGES):
            # load model trained on this temporal range
            ckpt_name = _ckpt_key(window_size, stride_frac, temporal_range, wi_str)
            ckpt_path = os.path.join(CHECKPOINTS_DIR, ckpt_name)
            print(f"\nloading {ckpt_name}")

            model = _load_model(ckpt_path, input_dim, mlp_cfg)
            failure_eps, success_eps = _onset_curves(model, test_files, window_size, stride, with_images)
            print(f"  collected {len(failure_eps)} failure, {len(success_eps)} success episodes")

            if not failure_eps or not success_eps:
                print(f"  not enough episodes, skipping plot")
                ax.set_title(f"train range = {temporal_range} (no data)")
                continue

            # plot onset curves
            _plot_onset(ax, failure_eps, success_eps)
            ax.set_title(f"train range = {temporal_range}")
            ax.set_xlabel("fraction through episode")
            ax.set_ylabel("P(success)")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.legend(fontsize=7)
            ax.grid(alpha=0.3)

        plt.tight_layout()
        out_path = os.path.join(RESULTS_DIR, f"onset_curves_{wi_str}.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"\nsaved to {out_path}")
        plt.show()
