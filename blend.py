"""Blend the LightGBM model with a second family, and check calibration.

The playbook's upload #4 is "best blend" and this was never run, so it is written
to be cheap and safe on one CPU:

  * model 1: the trained LightGBM booster (default out/model_best, or --model DIR)
  * model 2: multinomial logistic on the numeric features via SGD (seconds, not
    minutes, and no categorical ids, so it errs differently from the trees)
  * blend weight searched on the tune slice only, with the per-class multipliers
    re-tuned at each weight; the test slice is scored once per weight and never
    used for the choice

Also prints a reliability table for the LightGBM probabilities (bins of predicted
confidence vs observed frequency) so a badly calibrated model is visible before
the leaderboard disagrees with the harness.

    python3 src/blend.py --model out/model_best --max-epochs 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalutil as ev
import prep

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEADER = f"{ROOT}/out/leaderboard.csv"


def reliability(proba, y, labels=ev.LABELS, bins=10):
    """Per-class reliability: mean predicted probability vs observed rate."""
    out = {}
    idx = {l: i for i, l in enumerate(labels)}
    for lab in labels:
        j = idx[lab]
        p = proba[:, j]
        hit = (np.array(y) == lab).astype(float)
        edges = np.linspace(0, 1, bins + 1)
        rows = []
        for b in range(bins):
            m = (p >= edges[b]) & (p < edges[b + 1] if b < bins - 1 else p <= edges[b + 1])
            if m.sum() == 0:
                continue
            rows.append({"bin": f"{edges[b]:.1f}-{edges[b+1]:.1f}", "n": int(m.sum()),
                         "mean_p": round(float(p[m].mean()), 3),
                         "observed": round(float(hit[m].mean()), 3)})
        out[lab] = rows
    return out


def brier(proba, y, labels=ev.LABELS):
    Y = np.zeros_like(proba)
    idx = {l: i for i, l in enumerate(labels)}
    for i, v in enumerate(y):
        Y[i, idx[v]] = 1.0
    return float(np.mean(np.sum((proba - Y) ** 2, axis=1)))


def second_family(Xtr, ytr, Xtu, Xte, max_epochs=5, alpha=1e-5, seed=7):
    """Class-weighted multinomial logistic on standardised numeric features."""
    from sklearn.linear_model import SGDClassifier
    from sklearn.preprocessing import StandardScaler
    num = [c for c in Xtr.columns if str(Xtr[c].dtype) != "category"]
    sc = StandardScaler()
    A = sc.fit_transform(np.nan_to_num(Xtr[num].to_numpy(dtype="float32"), nan=0.0))
    B = sc.transform(np.nan_to_num(Xtu[num].to_numpy(dtype="float32"), nan=0.0))
    C = sc.transform(np.nan_to_num(Xte[num].to_numpy(dtype="float32"), nan=0.0))
    counts = pd.Series(ytr).value_counts()
    w = pd.Series(ytr).map({k: len(ytr) / (len(ev.LABELS) * counts[k]) for k in counts.index}).values
    clf = SGDClassifier(loss="log_loss", alpha=alpha, max_iter=max_epochs, tol=None,
                        random_state=seed, average=True)
    clf.fit(A, ytr, sample_weight=w)
    order = list(clf.classes_)
    def probs(X):
        p = clf.predict_proba(X)
        out = np.zeros((len(X), len(ev.LABELS)))
        for k, lab in enumerate(order):
            out[:, ev.LABELS.index(lab)] = p[:, k]
        # rows whose probabilities normalised to zero come back NaN; make them flat
        out = np.nan_to_num(out, nan=1.0 / len(ev.LABELS))
        return out / out.sum(axis=1, keepdims=True)
    return probs(B), probs(C), num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=f"{ROOT}/out/model_best")
    ap.add_argument("--max-epochs", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=1e-5)
    ap.add_argument("--tag", default="blend")
    a = ap.parse_args()

    import lightgbm as lgb
    meta, Xtr, Xtu, Xte = prep.load()
    ytr = np.array(meta["ytr"]); ytu = np.array(meta["ytu"]); yte = np.array(meta["yte"])
    lab = np.array(ev.LABELS)
    mm = json.load(open(f"{a.model}/meta.json"))
    feats = mm["features"]
    cats = mm["cats"]
    b = lgb.Booster(model_file=f"{a.model}/model.txt")
    it = int(mm.get("best_iteration") or 0) or None

    def lgb_probs(X):
        X = X[feats].copy()
        for c, v in cats.items():
            if c in X:
                X[c] = pd.Categorical(X[c].astype(object), categories=v)
        return b.predict(X, num_iteration=it)

    ptu_l = lgb_probs(Xtu)
    pte_l = lgb_probs(Xte)
    print("lgbm tune macro-F1 (argmax):", round(ev.report(ytu, lab[np.argmax(ptu_l, 1)])["macro_f1"], 4))
    print("lgbm reliability:", json.dumps(reliability(ptu_l, ytu)["four"], default=str))
    print("lgbm brier (tune):", round(brier(ptu_l, ytu), 4))

    ptu_s, pte_s, num = second_family(Xtr, ytr, Xtu, Xte, max_epochs=a.max_epochs, alpha=a.alpha)
    print("second family tune macro-F1 (argmax):",
          round(ev.report(ytu, lab[np.argmax(ptu_s, 1)])["macro_f1"], 4),
          f"({len(num)} numeric features)")

    rows, best = [], None
    for w in np.round(np.arange(0.0, 1.0001, 0.1), 2):
        ptu = w * ptu_l + (1 - w) * ptu_s
        pte = w * pte_l + (1 - w) * pte_s
        mult, tuned = ev.tune_multipliers(ptu, ytu)
        rep = ev.report(yte, lab[np.argmax(pte * mult, 1)])
        rows.append({"w_lgbm": float(w), "tune_macro_f1": round(tuned, 4),
                     "test_macro_f1": rep["macro_f1"]})
        print(rows[-1], flush=True)
        if best is None or tuned > best["tune_macro_f1"] + 1e-6:
            best = {"w_lgbm": float(w), "tune_macro_f1": tuned, "test_macro_f1": rep["macro_f1"],
                    "multipliers": dict(zip(ev.LABELS, np.round(mult, 3).tolist())),
                    "report": rep, "mult": mult.tolist()}
    print("\nbest by tune slice:", {k: best[k] for k in ("w_lgbm", "tune_macro_f1", "test_macro_f1")})
    print(ev.pretty(best["report"]))
    json.dump({"model": a.model, "second_family": {"type": "sgd_logistic", "alpha": a.alpha,
                                                   "max_epochs": a.max_epochs, "features": num},
               "grid": rows, "best": {k: best[k] for k in ("w_lgbm", "tune_macro_f1",
                                                           "test_macro_f1", "multipliers")},
               "lgbm_brier_tune": round(brier(ptu_l, ytu), 4),
               "reliability": reliability(ptu_l, ytu)},
              open(f"{ROOT}/out/{a.tag}_result.json", "w"), indent=1)
    ev.log_run(LEADER, f"{a.tag}_w{best['w_lgbm']}", best["report"],
               {"source": "blend.py", "tune_macro_f1": best["tune_macro_f1"]})
    np.save(f"{ROOT}/out/{a.tag}_pte_lgbm.npy", pte_l)
    np.save(f"{ROOT}/out/{a.tag}_pte_sgd.npy", pte_s)
    print(f"\nsaved out/{a.tag}_result.json and the test probability matrices")


if __name__ == "__main__":
    main()
