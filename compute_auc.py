import os
import json
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from utils.data_loader_utils import (
    get_split_files, get_T_target, iter_batches,
    iter_sequence_batches, KIN_DIM, IMG_DIM,
)
from models.logistic_regression import LogisticRegression
from models.mlp import MLP
from models.lstm import LSTMClassifier

DATA_DIR        = "./data"
CHECKPOINTS_DIR = "./checkpoints"
RESULTS_DIR     = "./results"

if torch.cuda.is_available():
    DEVICE = "cuda"
elif torch.backends.mps.is_available():
    DEVICE = "mps"
else:
    DEVICE = "cpu"

print(f"Using device: {DEVICE}")

train_files, _, test_files = get_split_files(DATA_DIR)
results = {}

# LR has no saved checkpoints so we retrain each config before evaluating
print("\n--- Logistic Regression ---")
for mode, with_images, alpha, n_epochs in [
    ("downsample", False, 1e-4, 3),
    ("downsample", True,  1e-2, 7),
    ("pad",        False, 1e-2, 7),
    ("pad",        True,  1e-2, 7),
    ("manual",     False, 1e-2, 7),
    ("manual",     True,  1e-2, 7),
]:
    wi = "img" if with_images else "kin"
    key = f"LR {mode} {wi}"
    print(f"  {key} ...", end=" ", flush=True)

    T_target = get_T_target(DATA_DIR, mode)
    def batches(files):
        return iter_batches(files, DATA_DIR, mode, with_images, 256, T_target)

    model = LogisticRegression(alpha=alpha)
    model.fit(lambda: batches(train_files), n_epochs=n_epochs)

    scores, labels = [], []
    for X_batch, y_batch in batches(test_files):
        scores.extend(model.model.predict_proba(model.scaler.transform(X_batch))[:, 1].tolist())
        labels.extend(y_batch.tolist())

    auc = roc_auc_score(labels, scores)
    results[key] = auc
    print(f"AUC={auc:.4f}")


print("\n--- MLP ---")
for ckpt_name, mode, with_images in [
    ("mlp_hd256-128_lr1e-03_do0.2_cosFalse_kin_best.pt",       "downsample", False),
    ("mlp_hd512-256_lr1e-04_do0.2_cosTrue_img_best.pt",        "downsample", True),
    ("mlp_hd256-128_lr1e-03_do0.2_cosFalse_pad_kin_best.pt",   "pad",        False),
    ("mlp_hd256-128_lr1e-03_do0.2_cosFalse_pad_img_best.pt",   "pad",        True),
    ("mlp_hd256-128_lr1e-03_do0.2_cosFalse_manual_kin_best.pt","manual",     False),
    ("mlp_hd256-128_lr1e-03_do0.2_cosFalse_manual_img_best.pt","manual",     True),
]:
    wi = "img" if with_images else "kin"
    key = f"MLP {mode} {wi}"
    print(f"  {key} ...", end=" ", flush=True)

    # load checkpoint
    ckpt = torch.load(os.path.join(CHECKPOINTS_DIR, ckpt_name), map_location=DEVICE, weights_only=False)
    sd = ckpt["model_state_dict"]
    input_dim = next(iter(sd.values())).shape[1]
    hidden_dims = tuple(v.shape[0] for k, v in sd.items() if k.endswith(".weight") and v.shape[0] != 1)

    wi_str = "img" if with_images else "kin"
    mlp_cfg = json.load(open(os.path.join(RESULTS_DIR, f"best_mlp_config_{wi_str}.json")))

    model = MLP(input_dim, hidden_dims=tuple(mlp_cfg["hidden_dims"]), dropout=mlp_cfg["dropout"])
    model.load_state_dict(sd)
    model.scaler = ckpt["scaler"]
    model.to(DEVICE).eval()

    T_target = get_T_target(DATA_DIR, mode)
    scores, labels = [], []
    for X_batch, y_batch in iter_batches(test_files, DATA_DIR, mode, with_images, 256, T_target):
        X_scaled = model.scaler.transform(X_batch)
        with torch.no_grad():
            logits = model(torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE))
        scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())
        labels.extend(y_batch.tolist())

    auc = roc_auc_score(labels, scores)
    results[key] = auc
    print(f"AUC={auc:.4f}")

# windows are aggregated to episode level by taking the mean probability
print("\n--- Sliding Window MLP ---")
for ckpt_name, window_size, stride_frac, with_images in [
    ("sw_W10_SF0.5_TR0.5-1.0_kin_best.pt",  10,  0.5, False),
    ("sw_W100_SF1.0_TR0.0-1.0_img_best.pt", 100, 1.0, True),
]:
    wi = "img" if with_images else "kin"
    key = f"SW-MLP {wi}"
    print(f"  {key} ...", end=" ", flush=True)

    stride = max(1, int(window_size * stride_frac))

    # load checkpoint
    ckpt = torch.load(os.path.join(CHECKPOINTS_DIR, ckpt_name), map_location=DEVICE, weights_only=False)
    sd = ckpt["model_state_dict"]
    input_dim = next(iter(sd.values())).shape[1]
    hidden_dims = tuple(v.shape[0] for k, v in sd.items() if k.endswith(".weight") and v.shape[0] != 1)

    wi_str = "img" if with_images else "kin"
    mlp_cfg = json.load(open(os.path.join(RESULTS_DIR, f"best_mlp_config_{wi_str}.json")))

    model = MLP(input_dim, hidden_dims=tuple(mlp_cfg["hidden_dims"]), dropout=mlp_cfg["dropout"])
    model.load_state_dict(sd)
    model.scaler = ckpt["scaler"]
    model.to(DEVICE).eval()

    ep_scores, ep_labels = [], []
    for fname in test_files:
        d = np.load(os.path.join(DATA_DIR, fname), allow_pickle=True)
        x = d["x"] if with_images else d["x"][:, :KIN_DIM]
        T, label = x.shape[0], int(d["y"])
        if T < window_size:
            continue

        # run model on every window and average the probabilities
        win_probs = []
        for t in range(0, T - window_size + 1, stride):
            window = x[t:t + window_size].flatten()[None].astype(np.float32)
            window_scaled = model.scaler.transform(window)
            with torch.no_grad():
                logit = model(torch.tensor(window_scaled, dtype=torch.float32).to(DEVICE))
            win_probs.append(torch.sigmoid(logit).item())

        ep_scores.append(float(np.mean(win_probs)))
        ep_labels.append(label)

    auc = roc_auc_score(ep_labels, ep_scores)
    results[key] = auc
    print(f"AUC={auc:.4f}")


print("\n--- LSTM ---")
for ckpt_name, with_images, hidden_dim, dropout in [
    ("lstm_hd256_do0.3_cosFalse_kin_best.pt", False, 256, 0.3),
    ("lstm_hd512_do0.3_cosFalse_img_best.pt", True,  512, 0.3),
]:
    wi = "img" if with_images else "kin"
    key = f"LSTM {wi}"
    print(f"  {key} ...", end=" ", flush=True)

    D = KIN_DIM + IMG_DIM if with_images else KIN_DIM
    img_proj_dim = 64 if with_images else None

    # load checkpoint
    ckpt = torch.load(os.path.join(CHECKPOINTS_DIR, ckpt_name), map_location=DEVICE, weights_only=False)
    model = LSTMClassifier(
        input_dim=D, hidden_dim=hidden_dim, num_layers=2, dropout=dropout,
        kin_dim=KIN_DIM if with_images else None,
        img_dim=IMG_DIM if with_images else None,
        img_proj_dim=img_proj_dim,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.scaler = ckpt["scaler"]
    model.to(DEVICE).eval()

    scores, labels = [], []
    with torch.no_grad():
        for X_batch, lengths, y_batch in iter_sequence_batches(test_files, DATA_DIR, with_images):
            for i, l in enumerate(lengths):
                X_batch[i, :l] = model.scaler.transform(X_batch[i, :l])
            X_t = torch.tensor(X_batch, dtype=torch.float32).to(DEVICE)
            lengths_t = torch.tensor(lengths, dtype=torch.long).cpu()
            logits = model(X_t, lengths_t)
            scores.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            labels.extend(y_batch.tolist())

    auc = roc_auc_score(labels, scores)
    results[key] = auc
    print(f"AUC={auc:.4f}")


# summnary
print("\n\n=== AUC Summary ===")
for k, v in results.items():
    print(f"  {k:<35} {v:.4f}")
