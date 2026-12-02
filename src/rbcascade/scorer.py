"""Predict P(cheap answer is wrong) from label-free, decision-time features."""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

_TEXT = HashingVectorizer(n_features=2**16, ngram_range=(1, 2), alternate_sign=False, norm="l2")


def dense_features(df):
    """Small hand-made features. Also the inputs to the online correction model."""
    agree = df["agree_helper"].to_numpy(dtype=float)
    return np.column_stack([
        np.nan_to_num(agree, nan=0.0),
        np.isnan(agree).astype(float),
        df["cheap_ans"].isna().to_numpy(dtype=float),       # cheap model ignored the format
        np.log1p(df["cheap_resp"].str.len().to_numpy()),
        np.log1p(df["prompt"].str.len().to_numpy()),
    ])


def all_features(df):
    text = _TEXT.transform(df["prompt"] + " [ANSWER] " + df["cheap_resp"])
    return sp.hstack([text, sp.csr_matrix(dense_features(df))]).tocsr()


class Scorer:
    """Offline scorer, trained once on labelled source data (as FrugalGPT/UCCI do)."""

    def __init__(self, C=1.0):
        self.model = LogisticRegression(C=C, max_iter=2000)

    def fit(self, df):
        self.model.fit(all_features(df), 1 - df["cheap_ok"].to_numpy())
        return self

    def p_wrong(self, df):
        return self.model.predict_proba(all_features(df))[:, 1]


def ece(p, y, bins=10):
    """Expected calibration error: average gap between stated and actual error rate."""
    p, y = np.asarray(p), np.asarray(y)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return total


def auroc(p, y):
    y = np.asarray(y)
    return roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan")
