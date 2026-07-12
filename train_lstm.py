import torch

from utils.data_loader_utils import get_split_files, sequence_batches, KIN_DIM, IMG_DIM
from utils.train_utils import print_summary
from models.lstm import LSTMClassifier

DATA_DIR = "./data"
BATCH_SIZE = 32
N_EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

IMG_PROJ_DIM = 64  # project 2048-dim r3m embeddings down before lstm


def train_one_config(hidden_dim, dropout, use_cosine, with_images,
                     n_epochs=N_EPOCHS, num_layers=2, lr=1e-4, best_ckpt_path=None):
    # load data splits
    train_files, val_files, test_files = get_split_files(DATA_DIR)
    D = KIN_DIM + IMG_DIM if with_images else KIN_DIM
    print(f"  {len(train_files)} train  {len(val_files)} val  {len(test_files)} test  input dim/step: {D}")

    def batches(files):
        return sequence_batches(files, DATA_DIR, with_images, BATCH_SIZE)

    model = LSTMClassifier(
        input_dim=D, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout,
        kin_dim=KIN_DIM if with_images else None,
        img_dim=IMG_DIM if with_images else None,
        img_proj_dim=IMG_PROJ_DIM if with_images else None,
    )
    best_f1 = model.fit(
        lambda: batches(train_files), n_epochs=n_epochs, device=DEVICE, lr=lr,
        val_fn=lambda: batches(val_files),
        use_cosine=use_cosine, best_ckpt_path=best_ckpt_path,
    )

    val_acc, val_f1 = model.evaluate(lambda: batches(val_files), DEVICE)
    test_acc, test_f1 = model.evaluate(lambda: batches(test_files), DEVICE)
    return best_f1, val_acc, val_f1, test_acc, test_f1


if __name__ == "__main__":
    CONFIGS = {
        "lstm_img": dict(with_images=True,  hidden_dim=256, n_epochs=20),
        "lstm_kin": dict(with_images=False, hidden_dim=512, n_epochs=20),
    }

    print(f"device: {DEVICE}")
    results = {}
    for key, cfg in CONFIGS.items():
        print(f"\n--- {key} ---")
        _, val_acc, val_f1, test_acc, test_f1 = train_one_config(
            hidden_dim=cfg["hidden_dim"], dropout=0.3, use_cosine=False,
            with_images=cfg["with_images"], n_epochs=cfg["n_epochs"],
        )
        results[f"{key}_val"] = (val_acc, val_f1)
        results[f"{key}_test"] = (test_acc, test_f1)
        print(f"  val: acc={val_acc:.3f}  f1={val_f1:.3f}")
        print(f"  test: acc={test_acc:.3f}  f1={test_f1:.3f}")

    print_summary(results, modes=("lstm",), suffixes=("img", "kin"))
