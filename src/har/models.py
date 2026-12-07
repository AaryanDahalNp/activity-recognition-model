"""The four models. All are deliberately small and use one fixed configuration.

M0 majority class (floor)            M1 logistic regression on 56 hand-made features
M2 logistic regression on UCI's 561 features (UCI only)     M3 small 1D CNN on raw windows
"""
from torch import nn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_sklearn(model_name, cfg, seed):
    """M0/M1/M2. StandardScaler sits INSIDE the pipeline so it is fit on training rows only."""
    if model_name == "m0":
        return DummyClassifier(strategy="prior")        # always predicts the training majority
    lr = cfg["logreg"]
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=lr["C"], max_iter=lr["max_iter"], random_state=seed))


class CNN1D(nn.Module):
    """3 x [Conv1d(k=5, 64) -> BatchNorm -> ReLU -> MaxPool(2)] -> global avg pool
    -> Dropout(0.3) -> Linear. About 44k parameters (spec limit: 100k)."""

    def __init__(self, n_classes, in_ch=6, filters=64, kernel=5, blocks=3, dropout=0.3):
        super().__init__()
        layers, c = [], in_ch
        for _ in range(blocks):
            layers += [nn.Conv1d(c, filters, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(filters), nn.ReLU(), nn.MaxPool1d(2)]
            c = filters
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(filters, n_classes))

    def forward(self, x):                       # x: [B, 6, 128]
        return self.head(self.features(x).mean(dim=-1))   # mean over time = global avg pool


def n_params(model):
    return sum(p.numel() for p in model.parameters())
