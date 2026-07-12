import csv
import itertools
import os
import torch

from utils.data_loader_utils import get_split_files, window_batches, KIN_DIM, IMG_DIM
from models.mlp import MLP

DATA_DIR = "./data"
RESULTS_DIR = "./results"
BATCH_SIZE = 256
N_EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

WINDOW_SIZES = [10, 20, 50, 100]
STRIDE_FRACS = [0.5, 1.0]
WITH_IMAGES = [True, False]
TEMPORAL_RANGES = [(0.0, 1.0), (0.5, 1.0), (0.7, 1.0), (0.9, 1.0)]


def train_one_config(window_size, stride_frac, temporal_range, with_images, mlp_config,
                     n_epochs=N_EPOCHS, best_ckpt_path=None):
    # load datta splits
    train_files, val_files, test_files = get_split_files(DATA_DIR)
    stride = int(window_size * stride_frac)
    D = KIN_DIM + IMG_DIM if with_images else KIN_DIM
    input_dim = window_size * D
    print(f"  {len(train_files)} train  {len(val_files)} val  {len(test_files)} test  input dim: {input_dim}")

    def batches(files):
        return window_batches(
            files, DATA_DIR, window_size, stride, temporal_range, with_images, BATCH_SIZE
        )

    model = MLP(input_dim, hidden_dims=mlp_config['hidden_dims'], dropout=mlp_config['dropout'])
    model.fit(
        lambda: batches(train_files), n_epochs=n_epochs, device=DEVICE,
        lr=mlp_config['lr'],
        val_fn=lambda: batches(val_files),
        use_cosine=mlp_config['use_cosine'],
        best_ckpt_path=best_ckpt_path,
    )

    val_acc, val_f1 = model.evaluate(lambda: batches(val_files), DEVICE)
    test_acc, test_f1 = model.evaluate(lambda: batches(test_files), DEVICE)
    return val_acc, val_f1, test_acc, test_f1


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    print(f"total combos: {len(WINDOW_SIZES) * len(STRIDE_FRACS) * len(WITH_IMAGES) * len(TEMPORAL_RANGES)}")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, "sliding_window_results.csv")
    fieldnames = ["window_size", "stride", "temporal_range", "with_images",
                  "val_acc", "val_f1", "test_acc", "test_f1"]

    default_mlp_config = dict(hidden_dims=(512, 256), lr=1e-3, dropout=0.3, use_cosine=False)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for window_size, stride_frac, temporal_range, with_images in itertools.product(
            WINDOW_SIZES, STRIDE_FRACS, TEMPORAL_RANGES, WITH_IMAGES
        ):
            stride = int(window_size * stride_frac)
            key = f"W{window_size}_S{stride}_TR{temporal_range[0]}-{temporal_range[1]}_{'img' if with_images else 'kin'}"
            print(f"\n--- {key} ---")

            val_acc, val_f1, test_acc, test_f1 = train_one_config(
                window_size, stride_frac, temporal_range, with_images, default_mlp_config
            )

            print(f"  val:  acc={val_acc:.3f}  f1={val_f1:.3f}")
            print(f"  test: acc={test_acc:.3f}  f1={test_f1:.3f}")

            # write row to csv
            writer.writerow(dict(
                window_size=window_size, stride=stride, temporal_range=str(temporal_range),
                with_images=with_images,
                val_acc=round(val_acc, 4), val_f1=round(val_f1, 4),
                test_acc=round(test_acc, 4), test_f1=round(test_f1, 4),
            ))
            f.flush()

    print(f"\nresults saved to {csv_path}")
