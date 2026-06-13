"""Real logistic-regression detector + real FedAvg federated averaging.

FedAvg here is genuine: each bank does local gradient-descent epochs from the
current global weights, and the server averages the resulting weight vectors
(size-weighted). For linear models this is exactly Federated Averaging — no data
ever leaves a bank, only the weight vectors. Swap in XGBoost / a GNN for the
"novel pattern" branch in production (see CLAUDE.md).
"""
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def train_lr(X, y, steps=400, lr=0.8, w0=None):
    n = X.shape[0]
    d = X.shape[1] if n else (len(w0) - 1 if w0 is not None else 6)
    w = np.zeros(d + 1) if w0 is None else w0.copy()
    if n == 0:
        return w
    Xb = np.hstack([X, np.ones((n, 1))])
    for _ in range(steps):
        p = _sigmoid(Xb @ w)
        w -= lr * (Xb.T @ (p - y)) / n
    return w


def predict(w, X):
    if X.shape[0] == 0:
        return np.empty((0,))
    Xb = np.hstack([X, np.ones((X.shape[0], 1))])
    return _sigmoid(Xb @ w)


def fedavg(banks_Xy, rounds=8, local_steps=30, lr=0.8):
    nonempty = [Xy for Xy in banks_Xy if Xy[0].shape[0] > 0]
    d = nonempty[0][0].shape[1] if nonempty else 6
    g = np.zeros(d + 1)
    sizes = [Xy[1].shape[0] for Xy in banks_Xy]
    tot = sum(sizes) or 1
    for _ in range(max(0, rounds)):
        locals_ = [train_lr(X, y, local_steps, lr, g) if y.shape[0] else g.copy()
                   for (X, y) in banks_Xy]
        g = sum(w * (s / tot) for w, s in zip(locals_, sizes))
    return g


def metrics(y, scores, thr=0.5):
    d = (scores >= thr).astype(int)
    TP = int(((d == 1) & (y == 1)).sum())
    FP = int(((d == 1) & (y == 0)).sum())
    FN = int(((d == 0) & (y == 1)).sum())
    rec = TP / (TP + FN) if (TP + FN) else 0.0
    prec = TP / (TP + FP) if (TP + FP) else 0.0
    return dict(TP=TP, FP=FP, FN=FN, recall=rec, precision=prec)
