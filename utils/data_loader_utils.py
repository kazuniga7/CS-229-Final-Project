import os
import numpy as np
from tqdm import tqdm

KIN_DIM = 42
IMG_DIM = 2048


def _episode_files(data_dir):
    return sorted(f for f in os.listdir(data_dir) if f.endswith(".npz"))


def _load_lengths(data_dir):
    # cache this so we don't have to re-read every file
    cache = os.path.join(data_dir, "_lengths.npy")
    if os.path.exists(cache):
        return np.load(cache)
    files = _episode_files(data_dir)
    lengths = []
    for fname in tqdm(files, desc="scanning lengths"):
        d = np.load(os.path.join(data_dir, fname), allow_pickle=True)
        lengths.append(d["x"].shape[0])
    lengths = np.array(lengths)
    np.save(cache, lengths)
    return lengths


def get_split_files(data_dir="./data", seed=42):
    files = np.array(_episode_files(data_dir))
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(files))
    n = len(files)
    # 80/10/10 split
    return files[idx[:int(0.8*n)]], files[idx[int(0.8*n):int(0.9*n)]], files[idx[int(0.9*n):]]


def get_seq_len(data_dir, mode):
    lengths = _load_lengths(data_dir)
    if mode == "pad":
        return int(np.quantile(lengths, 7 / 8))
    if mode == "downsample":
        return int(np.quantile(lengths, 1 / 8))
    return None


def _flatten_episode(x, mode, T):
    if mode == "pad":
        D = x.shape[1]
        out = np.zeros(T * D, dtype=np.float32)
        t = min(x.shape[0], T)
        out[:t * D] = x[:t].flatten()  # zero pad the rest
        return out
    if mode == "downsample":
        # pick T evenly spaced timesteps
        idx = np.round(np.linspace(0, x.shape[0] - 1, T)).astype(int)
        return x[idx].flatten().astype(np.float32)
    if mode == "manual":
        D = x.shape[1]
        diffs = np.diff(x, axis=0)
        mean_disp = diffs.mean(axis=0) if len(diffs) > 0 else np.zeros(D)
        # 5 features: first, last, mean, mean_displacement, std
        return np.concatenate([x[0], x[-1], x.mean(axis=0), mean_disp, x.std(axis=0)]).astype(np.float32)


def window_batches(files, data_dir, window_size, stride,
                   temporal_range, with_images, batch_size=256):
    X_buf, y_buf = [], []
    for fname in files:
        d = np.load(os.path.join(data_dir, fname), allow_pickle=True)
        x = d["x"] if with_images else d["x"][:, :KIN_DIM]
        T, label = x.shape[0], int(d["y"])
        start = int(temporal_range[0] * T)
        end = int(temporal_range[1] * T)
        for t in range(start, end - window_size + 1, stride):
            X_buf.append(x[t:t + window_size].flatten().astype(np.float32))
            y_buf.append(label)
            if len(X_buf) == batch_size:
                yield np.stack(X_buf), np.array(y_buf)
                X_buf, y_buf = [], []
    if X_buf:
        yield np.stack(X_buf), np.array(y_buf)


def _pad_batch(seqs, labels):
    # pad each sequence in the batch to the same length
    lengths = np.array([s.shape[0] for s in seqs])
    T_max, D = max(lengths), seqs[0].shape[1]
    X = np.zeros((len(seqs), T_max, D), dtype=np.float32)
    for i, s in enumerate(seqs):
        X[i, :s.shape[0]] = s
    return X, lengths, np.array(labels)


def sequence_batches(files, data_dir, with_images, batch_size=32):
    seqs, labels = [], []
    for fname in files:
        d = np.load(os.path.join(data_dir, fname), allow_pickle=True)
        x = d["x"] if with_images else d["x"][:, :KIN_DIM]
        seqs.append(x.astype(np.float32))
        labels.append(int(d["y"]))
        if len(seqs) == batch_size:
            yield _pad_batch(seqs, labels)
            seqs, labels = [], []
    if seqs:
        yield _pad_batch(seqs, labels)


def flat_batches(files, data_dir, mode, with_images, batch_size=256, seq_len=None):
    X_buf, y_buf = [], []
    for fname in files:
        d = np.load(os.path.join(data_dir, fname), allow_pickle=True)
        x = d["x"] if with_images else d["x"][:, :KIN_DIM]
        X_buf.append(_flatten_episode(x, mode, seq_len))
        y_buf.append(int(d["y"]))
        if len(X_buf) == batch_size:
            yield np.stack(X_buf), np.array(y_buf)
            X_buf, y_buf = [], []
    if X_buf:
        yield np.stack(X_buf), np.array(y_buf)
