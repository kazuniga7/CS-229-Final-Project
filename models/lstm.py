import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=2, dropout=0.3,
                 kin_dim=None, img_dim=None, img_proj_dim=None):
        super().__init__()
        self.kin_dim = kin_dim
        self.img_dim = img_dim

        # squish image embeddings down to img_proj_dim before the lstm
        if img_proj_dim is not None and img_dim is not None and kin_dim is not None:
            self.img_proj = nn.Linear(img_dim, img_proj_dim)
            lstm_in = kin_dim + img_proj_dim
        else:
            self.img_proj = None
            lstm_in = input_dim

        self.lstm = nn.LSTM(
            lstm_in, hidden_dim, num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.classifier = nn.Linear(hidden_dim, 1)
        self.scaler = StandardScaler()

    def forward(self, x, lengths):
        if self.img_proj is not None:
            x_kin = x[:, :, :self.kin_dim]
            x_img = x[:, :, self.kin_dim:]
            x = torch.cat([x_kin, self.img_proj(x_img)], dim=-1)

        # pack for variable-length sequences
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths, batch_first=True, enforce_sorted=False
        )
        _, (h_n, _) = self.lstm(packed)
        return self.classifier(h_n[-1]).squeeze(1)

    def fit(self, data_fn, n_epochs, device, lr=1e-3, val_fn=None,
            use_cosine=False, best_ckpt_path=None):
        self.to(device)
        print(f"training lstm on {device} ...")
        loss_fn = nn.BCEWithLogitsLoss()
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        best_f1 = 0.0

        # fit scaler — iterate over each sequence individually
        for X, lengths, _ in tqdm(data_fn(), desc="fitting scaler", leave=False):
            for i, l in enumerate(lengths):
                self.scaler.partial_fit(X[i, :l])

        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
            if use_cosine else None
        )

        # training loop
        for epoch in range(n_epochs):
            self.train()
            total_loss, preds, labels = 0.0, [], []
            for X, lengths, y in tqdm(data_fn(), desc=f"epoch {epoch+1}", leave=False):
                for i, l in enumerate(lengths):
                    X[i, :l] = self.scaler.transform(X[i, :l])

                X_t = torch.tensor(X, dtype=torch.float32).to(device)
                lens_t = torch.tensor(lengths, dtype=torch.long).cpu()
                y_t = torch.tensor(y, dtype=torch.float32).to(device)

                opt.zero_grad()
                logits = self(X_t, lens_t)
                loss = loss_fn(logits, y_t)
                loss.backward()
                opt.step()

                total_loss += loss.item()
                preds.extend((logits.detach().cpu().numpy() >= 0).astype(int))
                labels.extend(y.tolist())

            if scheduler is not None:
                scheduler.step()

            acc = accuracy_score(labels, preds)
            f1 = f1_score(labels, preds, zero_division=0)
            n_batches = len(labels) / 32
            msg = f"  epoch {epoch+1}/{n_epochs}  loss={total_loss/n_batches:.4f}  train acc={acc:.3f}  f1={f1:.3f}"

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
        self.eval()
        preds, labels = [], []
        with torch.no_grad():
            for X, lengths, y in data_fn():
                for i, l in enumerate(lengths):
                    X[i, :l] = self.scaler.transform(X[i, :l])

                X_t = torch.tensor(X, dtype=torch.float32).to(device)
                lens_t = torch.tensor(lengths, dtype=torch.long).cpu()

                logits = self(X_t, lens_t)
                preds.extend((logits.cpu().numpy() >= 0).astype(int))
                labels.extend(y.tolist())

        return accuracy_score(labels, preds), f1_score(labels, preds, zero_division=0)
