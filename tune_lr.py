import csv
import itertools
import os

from train_baseline import train_one_config as lr_train_one

DATA_DIR = "./data"
RESULTS_DIR = "./results"

LR_ALPHAS = [1e-4, 1e-2]
LR_EPOCHS = [3, 7]


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, "lr_results.csv")
    fieldnames = ["config_key", "alpha", "n_epochs", "mode", "with_images",
                  "val_acc", "val_f1", "test_acc", "test_f1"]

    # all combinations of alpha and n_epochs
    hp_combos = list(itertools.product(LR_ALPHAS, LR_EPOCHS))
    best_val_f1 = -1
    best_cfg = None

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # stage 1: tune on downsample mode
        print("\n-- stage 1: downsample mode --")
        for alpha, n_epochs in hp_combos:
            for with_images in [True, False]:
                wi_str = "img" if with_images else "kin"
                key = f"lr_a{alpha:.0e}_e{n_epochs}_{wi_str}"
                print(f"\n  [{key}]")

                val_acc, val_f1, test_acc, test_f1 = lr_train_one(
                    alpha=alpha, n_epochs=n_epochs, mode="downsample", with_images=with_images,
                )
                # write results
                writer.writerow(dict(config_key=key, alpha=alpha, n_epochs=n_epochs,
                                     mode="downsample", with_images=with_images,
                                     val_acc=round(val_acc, 4), val_f1=round(val_f1, 4),
                                     test_acc=round(test_acc, 4), test_f1=round(test_f1, 4)))
                f.flush()
                print(f"    val acc={val_acc:.3f}  f1={val_f1:.3f} | test acc={test_acc:.3f}  f1={test_f1:.3f}")

                # track best config across both modalities
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_cfg = dict(alpha=alpha, n_epochs=n_epochs)

        # stage 2: apply best config to pad and manual
        print(f"\n-- stage 2: best config {best_cfg} on pad + manual --")
        for mode in ["pad", "manual"]:
            for with_images in [True, False]:
                wi_str = "img" if with_images else "kin"
                key = f"lr_a{best_cfg['alpha']:.0e}_e{best_cfg['n_epochs']}_{mode}_{wi_str}"
                print(f"\n  [{key}]")

                val_acc, val_f1, test_acc, test_f1 = lr_train_one(
                    alpha=best_cfg['alpha'], n_epochs=best_cfg['n_epochs'],
                    mode=mode, with_images=with_images,
                )
                writer.writerow(dict(config_key=key, alpha=best_cfg['alpha'],
                                     n_epochs=best_cfg['n_epochs'],
                                     mode=mode, with_images=with_images,
                                     val_acc=round(val_acc, 4), val_f1=round(val_f1, 4),
                                     test_acc=round(test_acc, 4), test_f1=round(test_f1, 4)))
                f.flush()
                print(f"    val acc={val_acc:.3f}  f1={val_f1:.3f} | test acc={test_acc:.3f}  f1={test_f1:.3f}")

    print(f"\nlr results saved to {csv_path}")
