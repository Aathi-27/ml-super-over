"""Write the submitted file: tree probabilities blended with the neural nets.

    python3 blend_submit.py --work out/f --tree-tag fullfix \
        --nets nnfull:0.15 nnCfull:0.25 --tree-weight 0.60 \
        --multipliers multipliers_2024.json --out submission.csv

Tree probabilities come from the LightGBM model in <work>/model_<tree-tag>/,
net probabilities from <work>/model_<net-tag>/ptest.npy. Weights are the ones
recorded in the README for the uploaded file.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--tree-tag", default="fullfix")
    ap.add_argument("--nets", nargs="*", default=[], help="tag:weight pairs")
    ap.add_argument("--tree-weight", type=float, default=1.0)
    ap.add_argument("--multipliers", required=True)
    ap.add_argument("--resid-test", default=None,
                    help="residual feature parquet for the test rows (needed for the residual tree)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import lightgbm as lgb

    meta = json.load(open(f"{a.work}/feat_meta.json"))
    feats = meta["features"]
    b = lgb.Booster(model_file=f"{a.work}/model_{a.tree_tag}/model.txt")
    X = pd.read_parquet(f"{a.work}/Xtest.parquet")[feats]
    if a.resid_test:
        R = pd.read_parquet(a.resid_test)
        rcols = [c for c in R.columns if c != "id"]
        X = pd.concat([X.reset_index(drop=True), R[rcols].reset_index(drop=True)], axis=1)
        feats = feats + rcols
    P = a.tree_weight * b.predict(X)
    total = a.tree_weight
    for spec in a.nets:
        tag, w = spec.split(":")
        w = float(w)
        P = P + w * np.load(f"{a.work}/model_{tag}/ptest.npy")
        total += w
    P = P / total

    src = json.load(open(a.multipliers))
    src = src.get("multipliers", src)
    mult = np.array([float(src[l]) for l in LABELS])
    pred = np.array(LABELS)[np.argmax(P * mult, 1)]

    te = pd.read_csv(os.path.join(a.data, "test.csv"), usecols=["id"])
    smp = pd.read_csv(os.path.join(a.data, "sample_submission.csv"))
    pm = pd.Series(pred, index=te["id"].astype(str).values)
    out = pd.DataFrame({smp.columns[0]: smp[smp.columns[0]].astype(str)})
    out[smp.columns[1]] = out[smp.columns[0]].map(pm)
    assert len(out) == len(smp) and out[smp.columns[1]].isna().sum() == 0
    out.to_csv(a.out, index=False)
    print("wrote", a.out, "rows", len(out))
    print(out[smp.columns[1]].value_counts().to_dict())


if __name__ == "__main__":
    main()
