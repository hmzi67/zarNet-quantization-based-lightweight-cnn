"""Accuracy, macro-F1 over the classes present, per-class recall, ECE, temperature scaling and selective
prediction at a confidence threshold."""

from __future__ import annotations

import numpy as np

from .data import CLASSES


def softmax(z: np.ndarray, t: float = 1.0) -> np.ndarray:
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature that minimizes the negative log-likelihood (grid search, 0.05 to 20)."""
    if len(y) == 0:
        return 1.0
    ts = np.exp(np.linspace(np.log(0.05), np.log(20), 400))
    nll = [-np.log(softmax(logits, t)[np.arange(len(y)), y] + 1e-12).mean() for t in ts]
    return float(ts[int(np.argmin(nll))])


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def score(logits: np.ndarray, y, temp: float, tau: float) -> dict | None:
    """Metrics for one set. Selective prediction answers an image when its max-softmax >= tau;
    'confidently_wrong' is the share of ALL images that are answered and wrong."""
    from sklearn.metrics import f1_score

    y = np.asarray(y)
    if len(y) == 0:
        return None
    p, pc = softmax(logits), softmax(logits, temp)
    pred, conf = p.argmax(1), p.max(1)
    present = sorted(set(y.tolist()))
    ok = pred == y
    ans = conf >= tau
    return {
        "n": int(len(y)),
        "accuracy": float(ok.mean()),
        "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "recall": {CLASSES[c]: float(ok[y == c].mean()) for c in present},
        "predicted_as": {
            CLASSES[c]: {CLASSES[k]: float((pred[y == c] == k).mean()) for k in range(len(CLASSES))}
            for c in present
        },
        "ece_raw": ece(p, y),
        "ece_temp": ece(pc, y),
        "temperature": temp,
        "tau": tau,
        "coverage": float(ans.mean()),
        "selective_accuracy": float(ok[ans].mean()) if ans.any() else None,
        "confidently_wrong": float((~ok & ans).mean()),
    }
