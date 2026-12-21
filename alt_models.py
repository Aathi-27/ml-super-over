"""Alternate model classes on the same 99 features, same 2025 holdout, same
2024-fitted multipliers. CatBoost (ordered target statistics for the id columns)
and XGBoost (native categorical splits), both trained in resumable chunks so a
run fits in a short process window.

    python3 src/alt_models.py --model cat --iters 400 --chunk 50 --budget 100
    python3 src/alt_models.py --model xgb --iters 400 --chunk 50 --budget 100

State lives in the work dir: state.json (done_iters), model file, val probs.
Scoring uses multipliers_2024.json so the number is comparable with mso.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evalutil as ev

LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]
DATA_DIR = os.path.join(os.path.dirname(HERE), "src", "out", "mso_p")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load(work, data_dir=None):
    d = data_dir or DATA_DIR
    meta = json.load(open(os.path.join(d, "feat_meta.json")))
    feats, cats = meta["features"], meta["cats"]
    Xtr = pd.read_parquet(os.path.join(d, "Xtrain.parquet"))[feats]
    Xva = pd.read_parquet(os.path.join(d, "Xval.parquet"))[feats]
    ytr = np.load(os.path.join(d, "ytrain.npy"), allow_pickle=True)
    yva = np.load(os.path.join(d, "yval.npy"), allow_pickle=True)
    return Xtr, Xva, ytr, yva, feats, cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["cat", "xgb"], required=True)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--work", required=True)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--multipliers", default=os.path.join(
        os.path.dirname(HERE), "multipliers_2024.json"))
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    st_path = os.path.join(a.work, "state.json")
    st = json.load(open(st_path)) if os.path.exists(st_path) else {}
    done = int(st.get("done_iters", 0))
    log(f"{a.model}: {done}/{a.iters} iterations done")

    Xtr, Xva, ytr, yva, feats, cats = load(a.work, a.data_dir)
    cats_present = [c for c in cats if c in feats]
    log(f"train {Xtr.shape} val {Xva.shape} cats {len(cats_present)}")

    ytr_i = pd.Categorical(ytr, categories=LABELS).codes
    yva_i = pd.Categorical(yva, categories=LABELS).codes
    # class weights, same recipe as mso.py (power 1.0)
    counts = pd.Series(ytr).value_counts()
    freq = counts / len(ytr)
    cw = {k: (1.0 / freq[k]) for k in counts.index}
    scale = float(np.mean([cw[k] for k in counts.index]))
    w = pd.Series(ytr).map({k: cw[k] / scale for k in cw}).values

    if a.model == "cat":
        from catboost import CatBoostClassifier, Pool
        for c in cats_present:
            Xtr[c] = Xtr[c].astype(str)
            Xva[c] = Xva[c].astype(str)
        train_pool = Pool(Xtr, ytr_i, weight=w, cat_features=cats_present)
        model_path = os.path.join(a.work, "model.cbm")
        remaining = a.iters - done
        n = min(a.chunk, remaining)
        if st.get("sec_per_iter"):
            fit = int(max(5, (a.budget - 25) / st["sec_per_iter"]))
            n = max(5, min(n, fit))
        log(f"fitting {n} iterations")
        m = CatBoostClassifier(
            iterations=n, learning_rate=st.get("lr", 0.12), depth=6,
            loss_function="MultiClass", classes_count=len(LABELS),
            random_seed=7, thread_count=1, verbose=25,
            bootstrap_type="Bernoulli", subsample=0.8, rsm=0.8,
            l2_leaf_reg=3.0, allow_writing_files=False)
        if done and os.path.exists(model_path):
            m.load_model(model_path)
            m.fit(train_pool, init_model=model_path, verbose=25)
        else:
            m.fit(train_pool, verbose=25)
        m.save_model(model_path)
        took = time.time() - t0
        st["done_iters"] = done + n
        st["sec_per_iter"] = round(took / max(n, 1), 3)
        st["model_path"] = model_path
    else:
        import xgboost as xgb
        dtr = xgb.DMatrix(Xtr, label=ytr_i, weight=w, enable_categorical=True)
        params = dict(objective="multi:softprob", num_class=len(LABELS),
                      eta=0.08, max_depth=7, min_child_weight=20,
                      subsample=0.85, colsample_bytree=0.7, reg_lambda=1.0,
                      tree_method="hist", max_cat_to_onehot=1,
                      nthread=1, seed=7, eval_metric="mlogloss")
        model_path = os.path.join(a.work, "model.json")
        remaining = a.iters - done
        n = min(a.chunk, remaining)
        if st.get("sec_per_iter"):
            fit = int(max(5, (a.budget - 30) / st["sec_per_iter"]))
            n = max(5, min(n, fit))
        log(f"fitting {n} rounds")
        bst = xgb.train(params, dtr, num_boost_round=n,
                        xgb_model=model_path if (done and os.path.exists(model_path)) else None,
                        verbose_eval=25)
        bst.save_model(model_path)
        took = time.time() - t0
        st["done_iters"] = done + n
        st["sec_per_iter"] = round(took / max(n, 1), 3)
        st["model_path"] = model_path

    json.dump(st, open(st_path, "w"), indent=1)
    log(f"{st['done_iters']}/{a.iters} done, {st['sec_per_iter']} s/iter, "
        f"{time.time() - t0:.0f}s this call")
    if st["done_iters"] < a.iters:
        log("unfinished, call again")
        return

    if len(Xva) == 0:
        # full-data run: no holdout, so emit test probabilities for blending
        Xte = pd.read_parquet(os.path.join(a.data_dir or DATA_DIR, "Xtest.parquet"))[feats]
        if a.model == "cat":
            from catboost import CatBoostClassifier
            m = CatBoostClassifier(); m.load_model(st["model_path"])
            for c in cats_present:
                Xte[c] = Xte[c].astype(str)
            Pt = m.predict_proba(Xte)
        else:
            import xgboost as xgb
            bst = xgb.Booster(); bst.load_model(st["model_path"])
            Pt = bst.predict(xgb.DMatrix(Xte, enable_categorical=True))
        np.save(os.path.join(a.work, "ptest.npy"), Pt)
        log(f"test probabilities saved for {len(Pt)} rows")
        return

    # score on the 2025 holdout with the 2024 multipliers
    if a.model == "cat":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier()
        m.load_model(st["model_path"])
        proba = m.predict_proba(Xva)
    else:
        import xgboost as xgb
        bst = xgb.Booster()
        bst.load_model(st["model_path"])
        dva = xgb.DMatrix(Xva, enable_categorical=True)
        proba = bst.predict(dva)
    np.save(os.path.join(a.work, "pval.npy"), proba)
    src = json.load(open(a.multipliers))
    src = src.get("multipliers", src)
    mult = np.array([float(src[l]) for l in LABELS])
    rep_raw = ev.report(yva, np.array(LABELS)[np.argmax(proba, 1)])
    rep = ev.report(yva, np.array(LABELS)[np.argmax(proba * mult, 1)])
    print("\nargmax:\n" + ev.pretty(rep_raw))
    print("\nwith the 2024 multipliers:\n" + ev.pretty(rep))
    json.dump({"model": a.model, "iters": a.iters,
               "argmax": rep_raw["macro_f1"], "with_multipliers": rep["macro_f1"],
               "per_class": {k: v["f1"] for k, v in rep["per_class"].items()}},
              open(os.path.join(a.work, "score.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
