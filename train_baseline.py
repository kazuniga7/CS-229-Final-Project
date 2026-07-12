from utils.data_loader_utils import get_split_files, get_seq_len, flat_batches
from utils.train_utils import print_summary
from models.logistic_regression import LogisticRegression

DATA_DIR = "./data"
BATCH_SIZE = 256
N_EPOCHS = 3


def train_one_config(alpha, n_epochs, mode, with_images):
    # load data splits
    train_files, val_files, test_files = get_split_files(DATA_DIR)
    seq_len = get_seq_len(DATA_DIR, mode)
    print(f"  {len(train_files)} train  {len(val_files)} val  {len(test_files)} test")

    def batches(files):
        return flat_batches(files, DATA_DIR, mode, with_images, BATCH_SIZE, seq_len)

    model = LogisticRegression(alpha=alpha)
    model.fit(lambda: batches(train_files), n_epochs=n_epochs)

    val_acc, val_f1 = model.evaluate(lambda: batches(val_files))
    test_acc, test_f1 = model.evaluate(lambda: batches(test_files))
    return val_acc, val_f1, test_acc, test_f1


if __name__ == "__main__":
    results = {}
    for mode in ["pad", "downsample", "manual"]:
        for with_images in [True, False]:
            key = f"{mode}_{'img' if with_images else 'kin'}"
            print(f"\n--- {key} ---")
            val_acc, val_f1, test_acc, test_f1 = train_one_config(1e-4, N_EPOCHS, mode, with_images)
            results[f"{key}_val"] = (val_acc, val_f1)
            results[f"{key}_test"] = (test_acc, test_f1)
            print(f"  val: acc={val_acc:.3f}  f1={val_f1:.3f}")
            print(f"  test: acc={test_acc:.3f}  f1={test_f1:.3f}")

    print_summary(results)
