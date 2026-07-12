import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(512, 256), dropout=0.3):
        super().__init__()
        layers = []
        in_d = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(in_d, h), nn.ReLU(), nn.Dropout(dropout)]
            in_d = h
        layers.append(nn.Linear(in_d, 1))
        self.net = nn.Sequential(*layers)
        self.scaler = StandardScaler()

    def forward(self, x):
        return self.net(x).squeeze(1)

    def fit(self, data_fn, n_epochs, device, lr=1e-3, val_fn=None,
            use_cosine=False, best_ckpt_path=None):
        self.to(device)
        print(f"training mlp on {device} ...")
        loss_fn = nn.BCEWithLogitsLoss()
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        best_f1 = 0.0

        # fit scaler
        for X, _ in tqdm(data_fn(), desc="fitting scaler", leave=False):
            self.scaler.partial_fit(X)

        # cosine lr decay
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
            if use_cosine else None
        )

        # training loop
        for epoch in range(n_epochs):
            self.train()
            total_loss, preds, labels = 0.0, [], []
            for X, y in tqdm(data_fn(), desc=f"epoch {epoch+1}", leave=False):
                X_t = torch.tensor(self.scaler.transform(X), dtype=torch.float32).to(device)
                y_t = torch.tensor(y, dtype=torch.float32).to(device)
                opt.zero_grad()
                logits = self(X_t)
                loss = loss_fn(logits, y_t)
                loss.backward()
                opt.step()
                total_loss += loss.item()
                preds.extend((logits.detach().cpu().numpy() > 0).astype(int))
                labels.extend(y)

            if scheduler is not None:
                scheduler.step()

            acc = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds, zero_division=0)
            msg = f"  epoch {epoch+1}/{n_epochs}  loss={total_loss/len(preds)*256:.4f}  train acc={acc:.3f}  f1={f1:.3f}"

            # evaluate on val set
            val_f1 = 0.0
            if val_fn is not None:
                val_acc, val_f1 = self.evaluate(val_fn, device)
                msg += f"  |  val acc={val_acc:.3f}  f1={val_f1:.3f}"
                if best_ckpt_path is not None and val_f1 > best_f1:
                    best_f1 = val_f1
                    torch.save({'model_state_dict': self.state_dict(), 'scaler': self.scaler}, best_ckpt_path)
                    print(f"  saved new best checkpoint (f1={val_f1:.3f}) ...")

            print(msg)

        return best_f1

    def evaluate(self, data_fn, device):
        self.eval()  # no dropout
        preds, labels = [], []
        with torch.no_grad():
            for X, y in data_fn():
                X_t = torch.tensor(self.scaler.transform(X), dtype=torch.float32).to(device)
                logits = self(X_t).cpu().numpy()
                preds.extend((logits > 0).astype(int))
                labels.extend(y)
        return accuracy_score(labels, preds), f1_score(labels, preds, zero_division=0)
