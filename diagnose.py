"""Read the actual distributions before choosing a model.

The organizers' data is simulated, so nothing from the Cricsheet baseline is
assumed to transfer. This prints the facts the model choice depends on, in a few
seconds, and writes them to <work>/diagnose.json:

  * shapes, dtypes, missing %, cardinality per column
  * which canonical fields mapped and which are missing
  * label distribution overall, by over, by innings
  * train/test drift per numeric field (quantiles side by side) and per category
  * whether the batter/bowler ids look informative (spread of per-id outcome
    rates) or random - that decides whether the raw-id categoricals belong in
  * hard warnings: label column missing, ids that do not line up with the sample,
    test overs the train file never covers, classes absent from train

    python3 src/diagnose.py --train data/real/train.csv --test data/real/test.csv \
        --sample data/real/sample_submission.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schema as S

NUM_Q = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99]


def profile(df: pd.DataFrame, name: str) -> dict:
    out = {"rows": int(len(df)), "cols": int(len(df.columns)), "columns": {}}
    for c in df.columns:
        s = df[c]
        out["columns"][str(c)] = {
            "dtype": str(s.dtype), "missing_pct": round(float(s.isna().mean()), 4),
            "nunique": int(s.nunique(dropna=True)),
            "sample_values": [str(v) for v in s.dropna().unique()[:3]],
        }
    print(f"\n=== {name}: {len(df):,} rows, {len(df.columns)} cols ===")
    for c, d in out["columns"].items():
        print(f"  {c:28s} {d['dtype']:10s} miss {d['missing_pct']:5.1%}  "
              f"nunique {d['nunique']:6d}  e.g. {d['sample_values'][:2]}")
    return out


def drift(tr: pd.DataFrame, te: pd.DataFrame, cols) -> dict:
    out = {}
    for c in cols:
        if c not in tr or c not in te:
            continue
        a = pd.to_numeric(tr[c], errors="coerce").dropna()
        b = pd.to_numeric(te[c], errors="coerce").dropna()
        if len(a) < 10 or len(b) < 10:
            continue
        qa = a.quantile(NUM_Q).round(2).tolist()
        qb = b.quantile(NUM_Q).round(2).tolist()
        spread = float(np.nanmax(np.abs(np.array(qa) - np.array(qb))))
        out[c] = {"train_q": qa, "test_q": qb, "max_quantile_gap": round(spread, 3),
                  "train_mean": round(float(a.mean()), 3), "test_mean": round(float(b.mean()), 3)}
    top = sorted(out.items(), key=lambda kv: -kv[1]["max_quantile_gap"])[:8]
    print("\n--- train vs test drift (largest quantile gaps first) ---")
    for c, d in top:
        print(f"  {c:24s} gap {d['max_quantile_gap']:8.3f}  "
              f"train mean {d['train_mean']:8.2f}  test mean {d['test_mean']:8.2f}")
    return out


def id_signal(df: pd.DataFrame, key: str, label_col: str, min_balls=200) -> dict | None:
    """Do outcomes vary by id more than chance would? Spread of per-id dot rates."""
    if key not in df.columns or label_col not in df.columns:
        return None
    d = df[[key, label_col]].dropna()
    if d[key].nunique() < 5:
        return None
    g = d.groupby(key, observed=True)[label_col]
    n = g.size()
    big = n[n >= min_balls].index
    if len(big) < 5:
        return None
    dot = g.apply(lambda s: float((s == "dot").mean()))[big]
    wk = g.apply(lambda s: float((s == "wicket").mean()))[big]
    p = float((d[label_col] == "dot").mean())
    sd_theory = float(np.sqrt(p * (1 - p) / min_balls))
    return {"key": key, "ids": int(len(big)), "median_balls": float(n[big].median()),
            "dot_rate_sd": round(float(dot.std()), 4),
            "chance_sd_at_min_balls": round(sd_theory, 4),
            "dot_rate_range": [round(float(dot.min()), 3), round(float(dot.max()), 3)],
            "wicket_rate_range": [round(float(wk.min()), 3), round(float(wk.max()), 3)],
            "spread_vs_chance": round(float(dot.std() / sd_theory), 2) if sd_theory else None,
            "verdict": "informative" if dot.std() > 2 * sd_theory else "weak/random"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--work", default=None)
    a = ap.parse_args()

    rep = {"files": {"train": a.train, "test": a.test, "sample": a.sample}}
    tr_raw = pd.read_csv(a.train, low_memory=False)
    te_raw = pd.read_csv(a.test, low_memory=False)
    rep["train"] = profile(tr_raw, "train")
    rep["test"] = profile(te_raw, "test")

    m_tr, r_tr = S.discover(tr_raw.columns)
    m_te, r_te = S.discover(te_raw.columns)
    rep["mapping"] = {"train": m_tr, "test": m_te,
                      "missing_train": r_tr["missing_fields"],
                      "missing_test": r_te["missing_fields"],
                      "unmapped_train": r_tr["unmapped_columns"]}
    print("\nmapped train:", {k: v for k, v in m_tr.items()})
    print("missing train:", r_tr["missing_fields"])
    print("unmapped train:", r_tr["unmapped_columns"])

    tr = S.to_canonical(tr_raw, m_tr)
    te = S.to_canonical(te_raw, m_te)
    warnings = []

    # ---- label distribution, overall and by over / innings
    if "label" in m_tr:
        import predict as P
        lmap = P.infer_label_map(tr, tr_raw[m_tr["label"]])
        inv = {str(v): k for k, v in lmap.items()}
        tr["_y"] = tr["label"].astype(str).map(inv).fillna(tr["label"].astype(str))
        rep["label_map"] = lmap
        vc = tr["_y"].value_counts(normalize=True).round(4)
        print("\nlabel share:", vc.to_dict())
        rep["label_share"] = {str(k): float(v) for k, v in vc.items()}
        by_over = (tr.groupby(tr["over_no"].round(), observed=True)["_y"]
                   .value_counts(normalize=True).unstack(fill_value=0).round(3))
        print("\nlabel share by over:\n" + by_over.to_string())
        rep["label_by_over"] = by_over.to_dict()
        by_inn = (tr.groupby(tr["innings_no"].round(), observed=True)["_y"]
                  .value_counts(normalize=True).unstack(fill_value=0).round(3))
        print("\nlabel share by innings:\n" + by_inn.to_string())
        rep["label_by_innings"] = by_inn.to_dict()
        missing_classes = [c for c in ["dot", "single", "double", "four", "six", "wicket", "extra"]
                           if c not in set(tr["_y"])]
        if missing_classes:
            warnings.append(f"train has no rows for {missing_classes}")
        if len(lmap) < 7:
            warnings.append(f"label map covers {len(lmap)}/7 classes: {lmap}")
    else:
        warnings.append("no label column in the train file")

    # ---- drift
    rep["drift"] = drift(tr, te, [c for c in
                                  ["over_no", "ball_in_over", "innings_no", "score_before",
                                   "wickets_before", "target", "runs_batter", "runs_total",
                                   "balls_remaining"] if c in tr and c in te])

    # ---- does the id carry signal
    ids = {}
    for key in ["batter_id", "bowler_id", "venue", "batting_team"]:
        s = id_signal(tr, key, "_y") if "_y" in tr else None
        if s:
            ids[key] = s
            print(f"\n{key}: {s['verdict']} (dot-rate sd {s['dot_rate_sd']} vs chance "
                  f"{s['chance_sd_at_min_balls']}, {s['ids']} ids with >=200 balls)")
    rep["id_signal"] = ids

    # ---- hard checks
    if "over_no" in m_te and "over_no" in m_tr:
        tlo, thi = te["over_no"].min(), te["over_no"].max()
        unseen = sorted(set(te["over_no"].dropna().round().unique()) -
                        set(tr["over_no"].dropna().round().unique()))
        if unseen:
            warnings.append(f"test has overs the train file never covers: {unseen}")
        rep["over_ranges"] = {"train": [float(tr["over_no"].min()), float(tr["over_no"].max())],
                              "test": [float(tlo), float(thi)]}
    if a.sample and os.path.exists(a.sample):
        smp = pd.read_csv(a.sample)
        id_col = smp.columns[0]
        ids_te = te_raw[m_te["id"]].astype(str) if "id" in m_te else te_raw.index.astype(str)
        s_ids = smp[id_col].astype(str)
        rep["sample"] = {"rows": int(len(smp)), "cols": list(map(str, smp.columns)),
                         "ids_missing_from_test": int((~s_ids.isin(set(ids_te))).sum()),
                         "test_ids_missing_from_sample": int((~ids_te.isin(set(s_ids))).sum())}
        if rep["sample"]["ids_missing_from_test"]:
            warnings.append(f"{rep['sample']['ids_missing_from_test']} sample ids are not in the test file")
        if rep["sample"]["test_ids_missing_from_sample"]:
            warnings.append(f"{rep['sample']['test_ids_missing_from_sample']} test ids are not in the sample")
        print("\nsample:", rep["sample"])
    rep["warnings"] = warnings
    print("\n--- warnings ---")
    for w in warnings:
        print("  *", w)
    if not warnings:
        print("  none")
    work = a.work or os.path.dirname(os.path.abspath(a.train))
    out = os.path.join(work, "diagnose.json")
    json.dump(rep, open(out, "w"), indent=1, default=str)
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
