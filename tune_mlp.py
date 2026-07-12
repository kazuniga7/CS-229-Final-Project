import csv
import itertools
import json
import os
import torch

from train_mlp import train_one_config as mlp_train_one

DATA_DIR = "./data"
RESULTS_DIR = "./results"
CHECKPOINTS_DIR = "./checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

MLP_HIDDEN_DIMS = [(256, 128), (512, 256)]
MLP_LRS = [1e-4, 1e-3]
MLP_DROPOUTS = [0.2, 0.5]
MLP_COSINES = [True, False]
MLP_EPOCHS = 10
SHA_ROUNDS = [4, 3, 3]  # epochs per round, halve survivors each round


def _successive_halving(configs, train_fn, sha_rounds, writer, row_fn):
    remaining = list(configs)

    for round_idx, n_epochs in enumerate(sha_rounds):
        is_last = (round_idx == len(sha_rounds) - 1)
        round_scores = {}

        # train each surviving config for n_epochs
        for cfg in remaining:
            key = cfg['key']
            best_ckpt = os.path.join(CHECKPOINTS_DIR, f"{key}_best.pt")
            best_f1, val_acc, val_f1, test_acc, test_f1 = train_fn(cfg, n_epochs, best_ckpt)
            round_scores[key] = best_f1
            print(f"  [{key}] round {round_idx+1}  val_f1={best_f1:.4f}")

            # write final round results to csv
            if is_last:
                writer.writerow({
                    **row_fn(cfg),
                    'sha_round': round_idx + 1,
                    'val_acc': round(val_acc, 4), 'val_f1': round(val_f1, 4),
                    'test_acc': round(test_acc, 4), 'test_f1': round(test_f1, 4),
                    'checkpoint_path': best_ckpt,
                })

        if not is_last:
            # keep top half, eliminate the rest
            n_keep = max(1, len(remaining) // 2)
            survivors = sorted(round_scores, key=round_scores.get, reverse=True)[:n_keep]
            eliminated = [c for c in remaining if c['key'] not in set(survivors)]
            for cfg in eliminated:
                writer.writerow({
                    **row_fn(cfg),
                    'sha_round': round_idx + 1,
                    'val_acc': '', 'val_f1': round(round_scores[cfg['key']], 4),
                    'test_acc': '', 'test_f1': '', 'checkpoint_path': '',
                })
            remaining = [c for c in remaining if c['key'] in set(survivors)]
            print(f"  round {round_idx+1} done — {len(remaining)} survivors ...")

    best_key = max(round_scores, key=round_scores.get)
    best_cfg = next(c for c in remaining if c['key'] == best_key)
    return best_cfg, round_scores[best_key]


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, "mlp_results.csv")
    fieldnames = ["config_key", "hidden_dims", "lr", "dropout", "use_cosine",
                  "mode", "with_images", "sha_round",
                  "val_acc", "val_f1", "test_acc", "test_f1", "checkpoint_path"]

    # all combinations of hyperparameters
    hp_combos = list(itertools.product(MLP_HIDDEN_DIMS, MLP_LRS, MLP_DROPOUTS, MLP_COSINES))
    overall_best_f1 = -1
    overall_best_cfg = None

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # stage 1: sha on downsample mode, separately per modality
        print("\n-- stage 1: sha on downsample mode --")
        for with_images in [True, False]:
            wi_str = "img" if with_images else "kin"
            print(f"\n  with_images={with_images}  ({len(hp_combos)} configs)")

            # build config list
            configs = []
            for hidden_dims, lr, dropout, use_cosine in hp_combos:
                hd = f"{hidden_dims[0]}-{hidden_dims[1]}"
                key = f"mlp_hd{hd}_lr{lr:.0e}_do{dropout}_cos{use_cosine}_{wi_str}"
                configs.append(dict(key=key, hidden_dims=hidden_dims, lr=lr,
                                    dropout=dropout, use_cosine=use_cosine, with_images=with_images))

            def train_fn(cfg, n_ep, ckpt, wi=with_images):
                return mlp_train_one(hidden_dims=cfg['hidden_dims'], lr=cfg['lr'],
                                     dropout=cfg['dropout'], use_cosine=cfg['use_cosine'],
                                     mode="downsample", with_images=wi,
                                     n_epochs=n_ep, best_ckpt_path=ckpt)

            def row_fn(cfg):
                hd = cfg['hidden_dims']
                return dict(config_key=cfg['key'], hidden_dims=f"{hd[0]}-{hd[1]}",
                            lr=cfg['lr'], dropout=cfg['dropout'], use_cosine=cfg['use_cosine'],
                            mode="downsample", with_images=cfg['with_images'])

            best_cfg, best_f1 = _successive_halving(configs, train_fn, SHA_ROUNDS, writer, row_fn)
            f.flush()
            print(f"  best: {best_cfg['key']}  f1={best_f1:.4f}")

            # track best across both modalities
            if best_f1 > overall_best_f1:
                overall_best_f1 = best_f1
                overall_best_cfg = best_cfg

        # stage 2: apply best config to pad and manual
        if overall_best_cfg is not None:
            hd = overall_best_cfg['hidden_dims']
            print(f"\n-- stage 2: best config {overall_best_cfg['key']} on pad + manual --")

            for mode in ["pad", "manual"]:
                for with_images in [True, False]:
                    wi_str = "img" if with_images else "kin"
                    key = f"mlp_hd{hd[0]}-{hd[1]}_lr{overall_best_cfg['lr']:.0e}_do{overall_best_cfg['dropout']}_cos{overall_best_cfg['use_cosine']}_{mode}_{wi_str}"
                    best_ckpt = os.path.join(CHECKPOINTS_DIR, f"{key}_best.pt")
                    print(f"\n  [{key}]")

                    _, val_acc, val_f1, test_acc, test_f1 = mlp_train_one(
                        hidden_dims=overall_best_cfg['hidden_dims'],
                        lr=overall_best_cfg['lr'],
                        dropout=overall_best_cfg['dropout'],
                        use_cosine=overall_best_cfg['use_cosine'],
                        mode=mode, with_images=with_images,
                        n_epochs=MLP_EPOCHS, best_ckpt_path=best_ckpt,
                    )
                    # write results
                    writer.writerow(dict(
                        config_key=key, hidden_dims=f"{hd[0]}-{hd[1]}",
                        lr=overall_best_cfg['lr'], dropout=overall_best_cfg['dropout'],
                        use_cosine=overall_best_cfg['use_cosine'],
                        mode=mode, with_images=with_images, sha_round="N/A",
                        val_acc=round(val_acc, 4), val_f1=round(val_f1, 4),
                        test_acc=round(test_acc, 4), test_f1=round(test_f1, 4),
                        checkpoint_path=best_ckpt,
                    ))
                    f.flush()
                    print(f"    val acc={val_acc:.3f}  f1={val_f1:.3f} | test acc={test_acc:.3f}  f1={test_f1:.3f}")

            # save best config for use in tune_sliding_window.py
            best_config_out = dict(
                key=overall_best_cfg['key'],
                hidden_dims=list(overall_best_cfg['hidden_dims']),
                lr=overall_best_cfg['lr'],
                dropout=overall_best_cfg['dropout'],
                use_cosine=overall_best_cfg['use_cosine'],
            )
            best_cfg_path = os.path.join(RESULTS_DIR, "best_mlp_config_kin.json")
            with open(best_cfg_path, "w") as jf:
                json.dump(best_config_out, jf, indent=2)
            print(f"\nbest mlp config saved to {best_cfg_path}")

    print(f"\nmlp results saved to {csv_path}")
