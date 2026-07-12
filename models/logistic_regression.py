from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm


class LogisticRegression:
    def __init__(self, alpha=1e-4, random_state=42):
        self.model = SGDClassifier(
            loss="log_loss",
            alpha=alpha,
            n_jobs=-1,
            random_state=random_state,
        )
        self.scaler = StandardScaler()

    def fit(self, data_fn, n_epochs):
        for X, _ in tqdm(data_fn(), desc="  fitting scaler"):
            self.scaler.partial_fit(X)

        for epoch in range(n_epochs):
            for X, y in tqdm(data_fn(), desc=f"  epoch {epoch+1}/{n_epochs}"):
                self.model.partial_fit(self.scaler.transform(X), y, classes=[0, 1])

    def evaluate(self, data_fn):
        preds, labels = [], []
        for X, y in data_fn():
            preds.extend(self.model.predict(self.scaler.transform(X)))
            labels.extend(y)
        return accuracy_score(labels, preds), f1_score(labels, preds)
