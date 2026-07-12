import csv
import itertools
import os
import torch

from train_lstm import train_one_config as lstm_train_one

DATA_DIR = "./data"
RESULTS_DIR = "./results"
CHECKPOINTS_DIR = "./checkpoints"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

LSTM_HIDDEN_DIMS = [128, 256, 512]
LSTM_DROPOUTS = [0.3, 0.5]
LSTM_COSINES = [True, False]
LSTM_EPOCHS = 10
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
            print(f"  round {round_idx+1} done — {len(remaining)} survivors")

    best_key = max(round_scores, key=round_scores.get)
    best_cfg = next(c for c in remaining if c['key'] == best_key)
    return best_cfg, round_scores[best_key]


if __name__ == "__main__":
    print(f"device: {DEVICE}")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

    csv_path = os.path.join(RESULTS_DIR, "lstm_results.csv")
    fieldnames = ["config_key", "hidden_dim", "dropout", "use_cosine", "with_images",
                  "sha_round", "val_acc", "val_f1", "test_acc", "test_f1", "checkpoint_path"]

    # all combinations of hyperparameters
    hp_combos = list(itertools.product(LSTM_HIDDEN_DIMS, LSTM_DROPOUTS, LSTM_COSINES))

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for with_images in [True, False]:
            wi_str = "img" if with_images else "kin"
            print(f"\n-- sha  with_images={with_images}  ({len(hp_combos)} configs) --")

            # build config list
            configs = []
            for hidden_dim, dropout, use_cosine in hp_combos:
                key = f"lstm_hd{hidden_dim}_do{dropout}_cos{use_cosine}_{wi_str}"
                configs.append(dict(key=key, hidden_dim=hidden_dim,
                                    dropout=dropout, use_cosine=use_cosine, with_images=with_images))

            def train_fn(cfg, n_ep, ckpt, wi=with_images):
                return lstm_train_one(hidden_dim=cfg['hidden_dim'], dropout=cfg['dropout'],
                                      use_cosine=cfg['use_cosine'], with_images=wi,
                                      n_epochs=n_ep, best_ckpt_path=ckpt)

            def row_fn(cfg):
                return dict(config_key=cfg['key'], hidden_dim=cfg['hidden_dim'],
                            dropout=cfg['dropout'], use_cosine=cfg['use_cosine'],
                            with_images=cfg['with_images'])

            best_cfg, best_f1 = _successive_halving(configs, train_fn, SHA_ROUNDS, writer, row_fn)
            f.flush()
            print(f"  best: {best_cfg['key']}  f1={best_f1:.4f}")

    print(f"\nlstm results saved to {csv_path}")
