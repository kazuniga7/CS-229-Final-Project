import csv
import itertools
import json
import os
import torch

from train_sliding_window import train_one_config as sw_train_one

DATA_DIR = "./data"
RESULTS_DIR = "./results"
CHECKPOINTS_DIR = "./checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

SW_WINDOW_SIZES = [10, 20, 50, 100]
SW_STRIDE_FRACS = [0.5, 1.0]
SW_TEMPORAL_RANGES = [(0.0, 1.0), (0.5, 1.0), (0.7, 1.0), (0.9, 1.0)]
SW_WITH_IMAGES = [True, False]
SW_EPOCHS = 10
TR_FULL = (0.0, 1.0)

DEFAULT_MLP_CONFIG = dict(hidden_dims=(512, 256), lr=1e-3, dropout=0.3, use_cosine=False)


def _load_mlp_config(with_images):
    # load best config from tune_mlp.py if available
    wi_str = "img" if with_images else "kin"
    path = os.path.join(RESULTS_DIR, f"best_mlp_config_{wi_str}.json")
    if os.path.exists(path):
        with open(path) as f:
            cfg = json.load(f)
        cfg['hidden_dims'] = tuple(cfg['hidden_dims'])
        print(f"  loaded mlp config from {path}")
        return cfg
    print(f"  mlp config not found — using default")
    return DEFAULT_MLP_CONFIG


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, "sliding_window_results.csv")
    fieldnames = ["config_key", "window_size", "stride_frac", "temporal_range",
                  "with_images", "val_acc", "val_f1", "test_acc", "test_f1", "checkpoint_path"]

    def _run_one(writer, f, window_size, stride_frac, temporal_range, with_images):
        mlp_config = _load_mlp_config(with_images)
        wi_str = "img" if with_images else "kin"
        key = f"sw_W{window_size}_SF{stride_frac}_TR{temporal_range[0]}-{temporal_range[1]}_{wi_str}"
        best_ckpt = os.path.join(CHECKPOINTS_DIR, f"{key}_best.pt")
        print(f"\n--- {key} ---")

        # train and evaluate
        val_acc, val_f1, test_acc, test_f1 = sw_train_one(
            window_size=window_size, stride_frac=stride_frac,
            temporal_range=temporal_range, with_images=with_images,
            mlp_config=mlp_config, n_epochs=SW_EPOCHS,
            best_ckpt_path=best_ckpt,
        )
        print(f"  val acc={val_acc:.3f}  f1={val_f1:.3f} | test acc={test_acc:.3f}  f1={test_f1:.3f}")
        writer.writerow(dict(
            config_key=key, window_size=window_size, stride_frac=stride_frac,
            temporal_range=str(temporal_range), with_images=with_images,
            val_acc=round(val_acc, 4), val_f1=round(val_f1, 4),
            test_acc=round(test_acc, 4), test_f1=round(test_f1, 4),
            checkpoint_path=best_ckpt,
        ))
        f.flush()
        return val_f1

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # phase 1: search window_size and stride_frac on full episode range
        print(f"\n-- phase 1: window/stride search on TR={TR_FULL} --")
        best_by_wi = {True: (None, None, -1.0), False: (None, None, -1.0)}
        for window_size, stride_frac, with_images in itertools.product(
            SW_WINDOW_SIZES, SW_STRIDE_FRACS, SW_WITH_IMAGES
        ):
            val_f1 = _run_one(writer, f, window_size, stride_frac, TR_FULL, with_images)
            # track best window/stride per modality
            _, _, best_f1 = best_by_wi[with_images]
            if val_f1 > best_f1:
                best_by_wi[with_images] = (window_size, stride_frac, val_f1)

        for wi, (ws, sf, f1) in best_by_wi.items():
            wi_str = "img" if wi else "kin"
            print(f"\nbest for {wi_str}: window_size={ws}  stride_frac={sf}  val_f1={f1:.4f}")

        # phase 2: apply best window/stride to remaining temporal ranges
        print(f"\n-- phase 2: best window/stride on remaining temporal ranges --")
        for temporal_range, with_images in itertools.product(SW_TEMPORAL_RANGES[1:], SW_WITH_IMAGES):
            window_size, stride_frac, _ = best_by_wi[with_images]
            _run_one(writer, f, window_size, stride_frac, temporal_range, with_images)

    print(f"\nsliding window results saved to {csv_path}")
