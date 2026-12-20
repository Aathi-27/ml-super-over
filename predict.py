"""
Submission module. Takes whatever column names the organizers used and emits
the exact sample-submission shape.

    python3 src/predict.py --train data/train.csv --test data/test.csv \
        --sample data/sample_submission.csv --out out/submission.csv

What it does, in order:
  1. Reads the sample submission -> the output shape (column names, order, ids).
  2. Reads the test header, discovers which column is which (schema.py), and
     reports anything it could not map instead of guessing silently.
  3. Rebuilds the same features used in training, from profiles built on the
     provided training file only.
  4. Predicts, applies the tuned per-class multipliers, and writes labels in
     whatever encoding the sample/train file uses (string names or integer codes,
     inferred from the training file).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalutil as ev
import features as F
import schema as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# label-name synonyms the organizers might use
NAME_SYNONYMS = {
    "dot": {"dot", "0", "dotball", "none", "no run", "norun", "zero"},
    "single": {"single", "1", "one", "1run", "onerun"},
    "double": {"double", "2", "two", "2runs", "tworuns", "three", "3"},
    "four": {"four", "4", "boundary4", "fours"},
    "six": {"six", "6", "sixer", "maximum", "sixes"},
    "wicket": {"wicket", "w", "out", "dismissal", "wickets", "wt"},
    "extra": {"extra", "extras", "wide", "wd", "noball", "nb", "bye", "legbye"},
}


def infer_label_map(train_can: pd.DataFrame, raw_labels: pd.Series) -> dict:
    """Map our canonical class names onto the label values used in the file.

    Handles both string labels ('dot', 'single', ...) and integer codes (0..6).
    For integer codes the class of each code is inferred from the deliveries
    themselves: mean batter runs, extras rate and wicket rate.
    """
    vals = raw_labels.dropna()
    as_str = vals.astype(str).str.strip().str.lower()
    num = pd.to_numeric(vals, errors="coerce")
    is_numeric = num.notna().mean() > 0.95

    if not is_numeric:
        mapping = {}
        for lab in ev.LABELS:
            hit = None
            for v in as_str.unique():
                if v == lab or v in NAME_SYNONYMS[lab] or lab in v:
                    hit = v
                    break
            if hit is not None:
                mapping[lab] = hit
        return mapping

    # integer codes: profile each code from the ball data
    d = pd.DataFrame({
        "code": num,
        "bat": pd.to_numeric(train_can.get("runs_batter"), errors="coerce").fillna(0),
        "extras": pd.to_numeric(train_can.get("runs_extras"), errors="coerce").fillna(0),
        "wkt": pd.to_numeric(train_can.get("wicket"), errors="coerce").fillna(0),
    }).dropna(subset=["code"])
    g = d.groupby("code").agg(n=("bat", "size"), bat=("bat", "mean"),
                              extras=("extras", "mean"), wkt=("wkt", "mean"))
    mapping, used = {}, set()
    # wicket first: codes where a wicket is (nearly) always present
    for code, row in g.sort_values("wkt", ascending=False).iterrows():
        if row["wkt"] > 0.6:
            mapping["wicket"] = int(code) if float(code).is_integer() else code
            used.add(code)
            break
    for code, row in g.sort_values("extras", ascending=False).iterrows():
        if code in used:
            continue
        if row["extras"] > 0.5:
            mapping["extra"] = int(code) if float(code).is_integer() else code
            used.add(code)
            break
    rest = g.drop(index=list(used))
    targets = {"six": 6, "four": 4, "double": 2, "single": 1, "dot": 0}
    for lab, want in targets.items():
        if lab in mapping:
            continue
        rest = rest[~rest.index.isin(mapping.values())]
        if rest.empty:
            break
        code = (rest["bat"] - want).abs().idxmin()
        mapping[lab] = int(code) if float(code).is_integer() else code
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--model", default=f"{ROOT}/out/model_best")
    ap.add_argument("--out", default=f"{ROOT}/out/submission.csv")
    ap.add_argument("--profiles", default=None, help="reuse a pickled profile table")
    ap.add_argument("--report", default=None, help="write the discovery report here")
    a = ap.parse_args()

    meta = json.load(open(f"{a.model}/meta.json"))
    import lightgbm as lgb
    booster = lgb.Booster(model_file=f"{a.model}/model.txt")
    feats = meta["features"]
    cats = meta["cats"]
    mult = np.array([meta["class_multipliers"][l] for l in ev.LABELS])

    report = {"files": {"train": a.train, "test": a.test, "sample": a.sample},
              "model": a.model}

    # ---------------- read + discover
    train_raw = pd.read_csv(a.train, low_memory=False)
    test_raw = pd.read_csv(a.test, low_memory=False)
    m_tr, rep_tr = S.discover(train_raw.columns)
    m_te, rep_te = S.discover(test_raw.columns)
    report["train_discovery"] = rep_tr
    report["test_discovery"] = rep_te
    print("--- train columns mapped ---")
    print("\n".join(rep_tr["mapped"]))
    print("unmapped in train:", rep_tr["unmapped_columns"])
    print("missing in train:", rep_tr["missing_fields"])
    print("--- test columns mapped ---")
    print("\n".join(rep_te["mapped"]))
    print("unmapped in test:", rep_te["unmapped_columns"])
    print("missing in test:", rep_te["missing_fields"])

    train = S.to_canonical(train_raw, m_tr)
    test = S.to_canonical(test_raw, m_te)

    # ---------------- label mapping (what value do we have to emit?)
    label_map = {}
    if "label" in m_tr:
        label_map = infer_label_map(train, train_raw[m_tr["label"]])
    report["label_map"] = label_map
    print("label values in file:", label_map)

    # ---------------- features
    if a.profiles and os.path.exists(a.profiles):
        prof = pickle.load(open(a.profiles, "rb"))
    else:
        prof = F.build_profiles(train)
    Xte = F.build_features(test, prof)
    if isinstance(cats, dict):
        for c, v in cats.items():
            if c in Xte:
                Xte[c] = pd.Categorical(Xte[c].astype(object), categories=v)
    Xte = Xte[feats]

    proba = booster.predict(Xte)
    pred = np.array(ev.LABELS)[np.argmax(proba * mult, axis=1)]
    report["prediction_counts"] = pd.Series(pred).value_counts().to_dict()

    # ---------------- emit in the sample's shape
    out = pd.DataFrame()
    if a.sample and os.path.exists(a.sample):
        sample = pd.read_csv(a.sample)
        report["sample_columns"] = list(sample.columns)
        id_col = sample.columns[0]
        label_col = sample.columns[1] if len(sample.columns) > 1 else "label"
        # ids: align by the discovered id field when possible
        if "id" in m_te:
            ids = test_raw[m_te["id"]].astype(str)
        else:
            ids = test_raw.index.astype(str)
        pred_by_id = pd.Series(pred, index=ids.values)
        out[id_col] = sample[id_col].astype(str)
        out[label_col] = out[id_col].map(pred_by_id)
        miss = out[label_col].isna().sum()
        if miss:
            print(f"WARNING: {miss} sample ids not found in test; filling with the most common class")
            out[label_col] = out[label_col].fillna(pd.Series(pred).mode()[0])
        extra_cols = [c for c in sample.columns if c not in (id_col, label_col)]
        for c in extra_cols:
            out[c] = sample[c].values
    else:
        out["id"] = test_raw[m_te["id"]].astype(str) if "id" in m_te else test_raw.index.astype(str)
        out["label"] = pred

    label_col = out.columns[1]
    if label_map:
        # emit exactly the values the file uses: class names, or the integer
        # codes the training file assigned to each class
        mapped = out[label_col].map(label_map)
        miss = mapped.isna().sum()
        if miss:
            print(f"WARNING: {miss} predictions had no label mapping; left as class names")
        out[label_col] = mapped.fillna(out[label_col])
    out.to_csv(a.out, index=False)
    report["output"] = {"path": a.out, "rows": int(len(out)),
                        "columns": list(out.columns),
                        "value_counts": out[label_col].astype(str).value_counts().to_dict()}
    print(f"\nwrote {a.out}  rows={len(out)}  cols={list(out.columns)}")
    print(out.head().to_string())
    if a.report:
        json.dump(report, open(a.report, "w"), indent=1, default=str)
        print(f"report -> {a.report}")


if __name__ == "__main__":
    main()
