import torch

from utils.data_loader_utils import get_split_files, get_seq_len, flat_batches
from utils.train_utils import print_summary
from models.mlp import MLP

DATA_DIR = "./data"
BATCH_SIZE = 256
N_EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def train_one_config(hidden_dims, lr, dropout, use_cosine, mode, with_images,
                     n_epochs=N_EPOCHS, best_ckpt_path=None):
    # load data splits
    train_files, val_files, test_files = get_split_files(DATA_DIR)
    seq_len = get_seq_len(DATA_DIR, mode)
    print(f"  {len(train_files)} train  {len(val_files)} val  {len(test_files)} test")

    def batches(files):
        return flat_batches(files, DATA_DIR, mode, with_images, BATCH_SIZE, seq_len)

    # get input dim from a sample batch
    X_sample, _ = next(iter(batches(train_files[:1])))
    input_dim = X_sample.shape[1]
    print(f"  input dim: {input_dim}")

    model = MLP(input_dim, hidden_dims=hidden_dims, dropout=dropout)
    best_f1 = model.fit(
        lambda: batches(train_files), n_epochs=n_epochs, device=DEVICE, lr=lr,
        val_fn=lambda: batches(val_files),
        use_cosine=use_cosine, best_ckpt_path=best_ckpt_path,
    )

    val_acc, val_f1 = model.evaluate(lambda: batches(val_files), DEVICE)
    test_acc, test_f1 = model.evaluate(lambda: batches(test_files), DEVICE)
    return best_f1, val_acc, val_f1, test_acc, test_f1


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    results = {}
    for mode in ["pad", "downsample", "manual"]:
        for with_images in [True, False]:
            key = f"{mode}_{'img' if with_images else 'kin'}"
            print(f"\n--- {key} ---")
            _, val_acc, val_f1, test_acc, test_f1 = train_one_config(
                (512, 256), 1e-3, 0.3, False, mode, with_images
            )
            results[f"{key}_val"] = (val_acc, val_f1)
            results[f"{key}_test"] = (test_acc, test_f1)
            print(f"  val: acc={val_acc:.3f}  f1={val_f1:.3f}")
            print(f"  test: acc={test_acc:.3f}  f1={test_f1:.3f}")

    print_summary(results)
