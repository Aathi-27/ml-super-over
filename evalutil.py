"""Scoring helpers. Every candidate model is scored by these functions only, so
two runs on the same split are directly comparable."""
from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]


def macro_f1(y_true, y_pred, labels=LABELS) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, labels=labels, average="macro",
                          zero_division=0))


def report(y_true, y_pred, labels=LABELS) -> dict:
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "macro_f1": round(float(np.mean(f)), 6),
        "per_class": {
            lab: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                  "f1": round(float(f[i]), 4), "support": int(s[i])}
            for i, lab in enumerate(labels)},
        "confusion": {"labels": labels, "matrix": cm.tolist()},
        "n": int(len(y_true)),
    }


def pretty(rep: dict) -> str:
    lines = [f"macro-F1 = {rep['macro_f1']:.4f}   (n={rep['n']:,})",
             f"{'class':8s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'support':>9s}"]
    for lab, d in rep["per_class"].items():
        lines.append(f"{lab:8s} {d['precision']:6.3f} {d['recall']:6.3f} "
                     f"{d['f1']:6.3f} {d['support']:9,d}")
    return "\n".join(lines)


def tune_multipliers(proba: np.ndarray, y_true, labels=LABELS,
                     rounds: int = 3, grid=(0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0)):
    """Per-class multipliers on predicted probabilities, tuned to maximise
    macro-F1. Rare classes need a boost: argmax alone under-predicts them, and
    macro-F1 weights every class equally."""
    w = np.ones(len(labels))
    best = macro_f1(y_true, np.array(labels)[np.argmax(proba * w, axis=1)], labels)
    for _ in range(rounds):
        improved = False
        for i in range(len(labels)):
            cur = w[i]
            for g in grid:
                w[i] = cur * g
                score = macro_f1(y_true, np.array(labels)[np.argmax(proba * w, axis=1)], labels)
                if score > best + 1e-6:
                    best, cur, improved = score, w[i], True
            w[i] = cur
        if not improved:
            break
    return w, best


def log_run(path: str, name: str, rep: dict, extra: dict | None = None):
    """Append one line per scored candidate to a shared leaderboard file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = {"ts": datetime.now().isoformat(timespec="seconds"), "name": name,
           "macro_f1": rep["macro_f1"], "n": rep["n"]}
    row.update({f"f1_{k}": v["f1"] for k, v in rep["per_class"].items()})
    if extra:
        row.update(extra)
    df = pd.DataFrame([row])
    if os.path.exists(path):
        old = pd.read_csv(path)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(path, index=False)
    return row
