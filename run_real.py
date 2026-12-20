"""Day-of driver: organizers' files in, submission out, resumable stage by stage.

Every stage is idempotent and recorded in <work>/state.json, and the whole thing
runs under a time budget, so it can be driven by repeating the same command until
it reports DONE. That is the shape the 21 Dec clock needs: no stage ever has to
fit inside one command window.

    # run as far as possible in ~100 s, then call again
    python3 src/run_real.py --train data/real/train.csv --test data/real/test.csv \
        --sample data/real/sample_submission.csv --work out/real --budget 100

    # force a stage again after fixing the mapping
    python3 src/run_real.py ... --redo features

Stages
  inspect   read the files, discover the schema, report what mapped, save canonical
            parquet, infer the label encoding, check ids against the sample
  features  filter train to the test file's over/innings range, split by match
            (time-ordered when a date exists), build leave-one-match-out features
  train     chunked LightGBM, best round kept by validation logloss
  finalize  tune per-class multipliers on validation, write the model directory
  predict   write the submission in the sample's exact shape and verify it

Notes
  * Train only on the provided file. The Cricsheet model is never used here.
  * Player-history features go through features.build_profiles (leave-one-match-out).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chunked
import evalutil as ev
import features as F
import schema as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# feature groups for ablations: --drop-feature-groups ids,form,...
GROUPS = {
    "ids": ["batter_id", "bowler_id"],
    "career": ["bat_sr", "bat_avg", "bat_dot_pct", "bat_boundary_pct", "bat_out_rate",
               "bat_balls_log", "bat_death_sr", "bat_death_boundary_pct",
               "bat_death_out_rate", "bat_death_balls_log", "bowl_econ", "bowl_sr",
               "bowl_dot_pct", "bowl_wk_rate", "bowl_balls_log", "bowl_death_econ",
               "bowl_death_wk_rate", "bowl_death_dot_pct", "bowl_death_balls_log",
               "pair_balls", "pair_sr", "pair_out_rate"],
    "form": ["bat_form_sr5", "bat_form_balls5", "bowl_form_econ5", "bowl_form_balls5"],
    "momentum": ["last6_runs", "last12_runs", "last18_runs", "last12_boundaries",
                 "last12_dots", "over_runs_so_far", "over_balls_so_far",
                 "partnership_runs", "partnership_balls", "partnership_rr",
                 "batter_balls_innings", "batter_runs_innings", "batter_sr_innings",
                 "bowler_balls_innings", "bowler_over_number"],
    "venue_team": ["venue_avg_score", "venue_death_rr", "venue_n_log",
                   "team_bat_death_rr", "opp_bowl_death_econ"],
    "interactions": ["ix_over_x_wickets", "ix_over_x_rrr", "ix_bat_sr_x_balls_left",
                     "ix_bowl_econ_x_over", "ix_pressure_x_wickets",
                     "ix_death_sr_vs_econ", "ix_bat_sr_x_bowl_wk"],
    "pressure": ["pressure_index", "wicket_pressure", "balls_per_required_boundary",
                 "balls_per_wicket_left"],
}


def config_params(name: str) -> dict:
    from configs import CONFIGS
    cfg = dict(CONFIGS[name])
    cfg.pop("drop_ids", None)
    p = dict(objective="multiclass", num_class=len(ev.LABELS), num_threads=1,
             verbose=-1, seed=7, metric="multi_logloss")
    p.update(cfg)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--sample", default=None)
    ap.add_argument("--work", default=f"{ROOT}/out/real")
    ap.add_argument("--config", default="B")
    ap.add_argument("--total-rounds", type=int, default=400)
    ap.add_argument("--chunk-rounds", type=int, default=60)
    ap.add_argument("--budget", type=float, default=100.0, help="seconds this call may use")
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--drop-feature-groups", default="")
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--no-extra-features", action="store_true",
                    help="do not use the file's unmapped columns (pitch, field, ...) as features")
    ap.add_argument("--tag", default=None, help="name suffix for model dir / submission")
    ap.add_argument("--redo", default="", help="comma list of stages to force")
    ap.add_argument("--out-sub", default=None)
    a = ap.parse_args()

    t_start = time.time()
    os.makedirs(a.work, exist_ok=True)
    st_path = f"{a.work}/state.json"
    st = chunked.read_state(st_path)
    st.setdefault("stages", {})
    redo = {x.strip() for x in a.redo.split(",") if x.strip()}
    for r in redo:
        st["stages"].pop(r, None)
    tag = a.tag or a.config
    drop = [g.strip() for g in a.drop_feature_groups.split(",") if g.strip()]

    def done(name):
        return st["stages"].get(name) and name not in redo

    def remaining():
        return a.budget - (time.time() - t_start)

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # ------------------------------------------------------------- inspect
    if not done("inspect"):
        log("stage inspect")
        tr_raw = pd.read_csv(a.train, low_memory=False)
        te_raw = pd.read_csv(a.test, low_memory=False)
        m_tr, rep_tr = S.discover(tr_raw.columns)
        m_te, rep_te = S.discover(te_raw.columns)
        print("--- train columns ---"); print("\n".join(rep_tr["mapped"]))
        print("unmapped:", rep_tr["unmapped_columns"], "| missing:", rep_tr["missing_fields"])
        print("--- test columns ---"); print("\n".join(rep_te["mapped"]))
        print("unmapped:", rep_te["unmapped_columns"], "| missing:", rep_te["missing_fields"])
        info = {"rows_train": int(len(tr_raw)), "rows_test": int(len(te_raw)),
                "cols_train": list(map(str, tr_raw.columns)),
                "cols_test": list(map(str, te_raw.columns)),
                "map_train": m_tr, "map_test": m_te,
                "missing_train": rep_tr["missing_fields"],
                "missing_test": rep_te["missing_fields"]}
        if "over_no" in m_tr:
            ov = pd.to_numeric(tr_raw[m_tr["over_no"]], errors="coerce")
            info["train_over_range"] = [float(ov.min()), float(ov.max())]
        if "over_no" in m_te:
            ov = pd.to_numeric(te_raw[m_te["over_no"]], errors="coerce")
            info["test_over_range"] = [float(ov.min()), float(ov.max())]
        if "label" in m_tr:
            lc = tr_raw[m_tr["label"]].value_counts(dropna=False)
            info["train_label_counts"] = {str(k): int(v) for k, v in lc.items()}
            print("label counts:", info["train_label_counts"])
        if a.sample and os.path.exists(a.sample):
            smp = pd.read_csv(a.sample)
            info["sample_rows"] = int(len(smp))
            info["sample_cols"] = list(map(str, smp.columns))
            print("sample:", info["sample_rows"], "rows, cols", info["sample_cols"])
            id_te = te_raw[m_te["id"]].astype(str) if "id" in m_te else te_raw.index.astype(str)
            s_ids = smp[smp.columns[0]].astype(str)
            info["ids_test_not_in_sample"] = int((~id_te.isin(set(s_ids))).sum())
            info["ids_sample_not_in_test"] = int((~s_ids.isin(set(id_te))).sum())
            info["dup_ids_in_test"] = int(id_te.duplicated().sum())
            print("ids test-only:", info["ids_test_not_in_sample"],
                  "sample-only:", info["ids_sample_not_in_test"],
                  "dups in test:", info["dup_ids_in_test"])
        if "label" not in m_tr:
            sys.exit("no label column found in the train file - wrong file?")
        # columns the schema did not map are still evidence: on simulated data the
        # generative variables (pitch, field, ...) often live there
        used_tr = set(m_tr.values()); used_te = set(m_te.values())
        extra_tr = [c for c in tr_raw.columns if c not in used_tr]
        extra_te = [c for c in te_raw.columns if c not in used_te]
        tr_raw[extra_tr].to_parquet(f"{a.work}/extra_train.parquet")
        te_raw[extra_te].to_parquet(f"{a.work}/extra_test.parquet")
        info["extra_train_cols"] = [str(c) for c in extra_tr]
        info["extra_test_cols"] = [str(c) for c in extra_te]
        print("unmapped columns kept as extra features:", extra_tr)

        tr_can = S.to_canonical(tr_raw, m_tr)
        te_can = S.to_canonical(te_raw, m_te)
        import predict as P
        lmap = P.infer_label_map(tr_can, tr_raw[m_tr["label"]])
        info["label_map"] = lmap
        print("label encoding:", lmap)
        tr_can.to_parquet(f"{a.work}/train_can.parquet")
        te_can.to_parquet(f"{a.work}/test_can.parquet")
        json.dump(info, open(f"{a.work}/inspect.json", "w"), indent=1, default=str)
        st["stages"]["inspect"] = True
        chunked.write_state(st_path, st)
        if remaining() < 5:
            log("budget spent after inspect; call again")
            return

    info = json.load(open(f"{a.work}/inspect.json"))
    lmap = {k: v for k, v in (info.get("label_map") or {}).items()}

    # ------------------------------------------------------------ features
    if not done("features"):
        log("stage features")
        tr = pd.read_parquet(f"{a.work}/train_can.parquet")
        te = pd.read_parquet(f"{a.work}/test_can.parquet")
        use_extra = (not a.no_extra_features) and os.path.exists(f"{a.work}/extra_train.parquet")
        Etr = pd.read_parquet(f"{a.work}/extra_train.parquet") if use_extra else None
        Ete = pd.read_parquet(f"{a.work}/extra_test.parquet") if use_extra else None
        if use_extra and (Etr is None or Etr.shape[1] == 0):
            use_extra = False
            log("no unmapped columns to add as extra features")
        inv = {str(v): k for k, v in lmap.items()}
        # to_canonical renamed the label column to `label`; map its values to class names
        lab_vals = tr["label"].astype(str)
        ymap = lab_vals.map(inv)
        if ymap.isna().mean() > 0.01:
            log(f"WARNING {ymap.isna().mean():.1%} labels unmapped; lowercasing as-is")
            ymap = ymap.fillna(lab_vals.str.strip().str.lower())
        y = ymap.values
        print("class counts:", pd.Series(y).value_counts().to_dict())

        # train only on the overs/innings the test file actually asks about
        keep = np.ones(len(tr), bool)
        if "over_no" in te.columns and te["over_no"].notna().any():
            lo, hi = te["over_no"].min(), te["over_no"].max()
            keep &= (tr["over_no"] >= lo).values & (tr["over_no"] <= hi).values
            log(f"train filtered to over {lo:g}-{hi:g} (test range): {keep.sum():,} rows")
        if "innings_no" in te.columns and te["innings_no"].notna().any():
            inns = set(te["innings_no"].dropna().unique())
            if len(inns) < tr["innings_no"].nunique():
                keep &= tr["innings_no"].isin(inns).values
                log(f"train filtered to innings {sorted(inns)}")
        tr, y = tr[keep].reset_index(drop=True), y[keep]
        if use_extra:
            Etr = Etr[keep].reset_index(drop=True)

        if a.max_train_rows and len(tr) > a.max_train_rows:
            idx = np.random.default_rng(7).choice(len(tr), a.max_train_rows, replace=False)
            tr, y = tr.iloc[idx].reset_index(drop=True), y[idx]
            if use_extra:
                Etr = Etr.iloc[idx].reset_index(drop=True)
            log(f"train subsampled to {len(tr):,} rows")

        groups = tr["match_id"].astype(str)
        uniq = pd.unique(groups)
        if len(uniq) < 3:
            # no usable match column: hold out every 5th row instead
            is_val = (np.arange(len(tr)) % 5 == 0)
            log("split: no usable match_id, every 5th row -> validation")
        elif "date" in tr.columns and tr["date"].notna().any():
            order = (tr.groupby("match_id", observed=True)["date"].min()
                     .sort_values().index.astype(str).tolist())
            order = [g for g in order if g in set(uniq)]
            n_val = max(1, int(round(len(order) * a.val_frac)))
            val_g = set(order[-n_val:])
            is_val = groups.isin(val_g).values
            log(f"split: time-ordered by date, last {n_val}/{len(order)} matches -> validation")
        else:
            rng = np.random.default_rng(7)
            u = np.array(uniq, dtype=object)
            rng.shuffle(u)
            n_val = max(1, int(round(len(u) * a.val_frac)))
            val_g = set(u[:n_val])
            is_val = groups.isin(val_g).values
            log(f"split: random by match, {n_val}/{len(u)} -> validation")
        trn, val = tr[~is_val], tr[is_val]
        ytr, yva = y[~is_val], y[is_val]
        log(f"rows train={len(trn):,} val={len(val):,}")

        if use_extra:
            Etrn, Eva = Etr[~is_val].reset_index(drop=True), Etr[is_val].reset_index(drop=True)
            Ete = Ete.reset_index(drop=True)
        prof = F.build_profiles(trn, order_col="date")
        Xtr, Xva, Xte = F.build_features(trn, prof), F.build_features(val, prof), F.build_features(te, prof)
        cats = {c: list(Xtr[c].cat.categories) for c in F.CAT_FEATURES}
        for X in (Xva, Xte):
            for c, v in cats.items():
                X[c] = pd.Categorical(X[c].astype(object), categories=v)
        # ---- unmapped columns from the file: numeric ones as-is, low-cardinality
        # ones as categoricals. Aligned by position, so the same keep/subsample
        # mask has already been applied to them.
        extra_num, extra_cat = [], []
        if use_extra:
            for c in Etrn.columns:
                a_tr = Etrn[c]
                a_te = Ete[c] if c in Ete else pd.Series([np.nan] * len(Ete))
                # positional assignment only: these frames carry different index labels
                if pd.api.types.is_numeric_dtype(a_tr):
                    if a_tr.nunique(dropna=True) > 1:
                        Xtr[f"x_{c}"] = pd.to_numeric(a_tr, errors="coerce").to_numpy("float32")
                        Xva[f"x_{c}"] = pd.to_numeric(Eva[c], errors="coerce").to_numpy("float32")
                        Xte[f"x_{c}"] = pd.to_numeric(a_te, errors="coerce").to_numpy("float32")
                        extra_num.append(f"x_{c}")
                elif a_tr.nunique(dropna=True) <= 200:
                    vals = list(pd.unique(a_tr.dropna().astype(str)))
                    key = f"x_{c}"
                    Xtr[key] = pd.Categorical(a_tr.astype(str).to_numpy(), categories=vals)
                    Xva[key] = pd.Categorical(Eva[c].astype(str).to_numpy(), categories=vals)
                    Xte[key] = pd.Categorical(a_te.astype(str).to_numpy(), categories=vals)
                    cats[key] = vals
                    extra_cat.append(key)
            if extra_num or extra_cat:
                log(f"extra features from unmapped columns: {len(extra_num)} numeric, "
                    f"{len(extra_cat)} categorical {extra_cat}")
        feats = [f for f in F.NUM_FEATURES + F.CAT_FEATURES
                 if not any(f in GROUPS.get(g, []) for g in drop)] + extra_num + extra_cat
        if drop:
            log(f"dropping feature groups {drop}: {len(F.NUM_FEATURES)+len(F.CAT_FEATURES)-len(feats)} features out")
        Xtr[feats].to_parquet(f"{a.work}/Xtr.parquet")
        Xva[feats].to_parquet(f"{a.work}/Xva.parquet")
        Xte[feats].to_parquet(f"{a.work}/Xte.parquet")
        np.save(f"{a.work}/ytr.npy", np.array(ytr, dtype=object))
        np.save(f"{a.work}/yva.npy", np.array(yva, dtype=object))
        json.dump({"features": feats, "cats": {k: v for k, v in cats.items() if k in feats},
                   "extra_num": extra_num, "extra_cat": extra_cat,
                   "rows": [len(trn), len(val), len(te)], "drop_groups": drop},
                  open(f"{a.work}/feat_meta.json", "w"), indent=1)
        st["stages"]["features"] = True
        chunked.write_state(st_path, st)
        if remaining() < 20:
            log("budget spent after features; call again")
            return

    fm = json.load(open(f"{a.work}/feat_meta.json"))
    feats = fm["features"]
    cats = fm["cats"]

    # --------------------------------------------------------------- train
    if not done("train"):
        log("stage train")
        Xtr = pd.read_parquet(f"{a.work}/Xtr.parquet")
        Xva = pd.read_parquet(f"{a.work}/Xva.parquet")
        ytr = np.load(f"{a.work}/ytr.npy", allow_pickle=True)
        yva = np.load(f"{a.work}/yva.npy", allow_pickle=True)
        ytr_c = pd.Categorical(ytr, categories=ev.LABELS).codes
        yva_c = pd.Categorical(yva, categories=ev.LABELS).codes
        params = config_params(a.config)
        w = None
        if not a.no_class_weights:
            counts = pd.Series(ytr).value_counts()
            w = pd.Series(ytr).map({k: len(ytr) / (len(ev.LABELS) * counts[k])
                                    for k in counts.index}).values
        s = chunked.train_chunk(Xtr, ytr_c, cats, params, f"{a.work}/train_state.json",
                                f"{a.work}/model.txt", a.total_rounds,
                                chunk_rounds=a.chunk_rounds, weight=w,
                                Xva=Xva, yva=yva_c,
                                budget_s=max(20.0, remaining() - 5))
        log(f"rounds {s.get('done_rounds')}/{a.total_rounds} "
            f"best {s.get('best_rounds')} val_logloss {s.get('best_val_logloss')} "
            f"({s.get('seconds_per_round')} s/round)")
        if s.get("done_rounds", 0) < a.total_rounds:
            log("train not finished; call again")
            return
        st["stages"]["train"] = True
        chunked.write_state(st_path, st)
        if remaining() < 10:
            return

    # ------------------------------------------------------------ finalize
    if not done("finalize"):
        log("stage finalize")
        import lightgbm as lgb
        Xva = pd.read_parquet(f"{a.work}/Xva.parquet")
        yva = np.load(f"{a.work}/yva.npy", allow_pickle=True)
        ts = chunked.read_state(f"{a.work}/train_state.json")
        best_rounds = int(ts.get("best_rounds") or ts.get("done_rounds"))
        b = lgb.Booster(model_file=f"{a.work}/model_best.txt")
        pva = b.predict(Xva, num_iteration=best_rounds)
        rep_raw = ev.report(yva, np.array(ev.LABELS)[np.argmax(pva, 1)])
        mult, tuned = ev.tune_multipliers(pva, yva)
        rep_tuned = ev.report(yva, np.array(ev.LABELS)[np.argmax(pva * mult, 1)])
        print("\nvalidation argmax:\n" + ev.pretty(rep_raw))
        print("\nvalidation + multipliers:\n" + ev.pretty(rep_tuned))
        print("multipliers:", dict(zip(ev.LABELS, np.round(mult, 3).tolist())))
        mdir = f"{a.work}/model_{tag}"
        os.makedirs(mdir, exist_ok=True)
        b.save_model(f"{mdir}/model.txt")
        json.dump({"config": a.config, "params": config_params(a.config),
                   "features": feats, "cats": cats,
                   "class_multipliers": dict(zip(ev.LABELS, mult.tolist())),
                   "labels": ev.LABELS, "best_rounds": best_rounds,
                   "val_macro_f1_argmax": rep_raw["macro_f1"],
                   "val_macro_f1_tuned": rep_tuned["macro_f1"],
                   "label_map": lmap, "trained_rows": fm["rows"][0],
                   "train_file": a.train, "tag": tag,
                   "drop_groups": fm.get("drop_groups", [])},
                  open(f"{mdir}/meta.json", "w"), indent=1)
        ev.log_run(f"{ROOT}/out/leaderboard.csv", f"real_{tag}", rep_tuned,
                   {"source": "run_real.py", "val_macro_f1_argmax": rep_raw["macro_f1"]})
        st["stages"]["finalize"] = True
        st["model_dir"] = mdir
        chunked.write_state(st_path, st)
        if remaining() < 10:
            return

    # ------------------------------------------------------------- predict
    if not done("predict"):
        log("stage predict")
        import lightgbm as lgb
        mdir = st["model_dir"]
        meta = json.load(open(f"{mdir}/meta.json"))
        b = lgb.Booster(model_file=f"{mdir}/model.txt")
        Xte = pd.read_parquet(f"{a.work}/Xte.parquet")[meta["features"]]
        for c, v in meta["cats"].items():
            if c in Xte:
                Xte[c] = pd.Categorical(Xte[c].astype(object), categories=v)
        proba = b.predict(Xte)
        mult = np.array([meta["class_multipliers"][l] for l in ev.LABELS])
        pred = np.array(ev.LABELS)[np.argmax(proba * mult, axis=1)]
        te_raw = pd.read_csv(a.test, low_memory=False)
        m_te, _ = S.discover(te_raw.columns)
        ids = te_raw[m_te["id"]].astype(str) if "id" in m_te else te_raw.index.astype(str)
        pred_by_id = pd.Series(pred, index=ids.values)
        out_path = a.out_sub or f"{a.work}/submission_{tag}.csv"
        if a.sample and os.path.exists(a.sample):
            smp = pd.read_csv(a.sample)
            id_col, lab_col = smp.columns[0], smp.columns[1]
            out = pd.DataFrame({id_col: smp[id_col].astype(str)})
            out[lab_col] = out[id_col].map(pred_by_id)
            miss = int(out[lab_col].isna().sum())
            if miss:
                log(f"WARNING {miss} sample ids missing from test; filling with the most common class")
                out[lab_col] = out[lab_col].fillna(pd.Series(pred).mode()[0])
            for c in smp.columns[2:]:
                out[c] = smp[c].values
        else:
            out = pd.DataFrame({"id": ids, "label": pred})
            id_col, lab_col = "id", "label"
        if lmap:
            out[lab_col] = out[lab_col].map(lmap).fillna(out[lab_col])
        out.to_csv(out_path, index=False)

        # ---- verification: the checks that must pass before an upload
        checks = {"rows": int(len(out)),
                  "rows_match_sample": None if not (a.sample and os.path.exists(a.sample))
                  else int(len(out)) == int(info.get("sample_rows", -1)),
                  "nan_labels": int(out[lab_col].isna().sum()),
                  "dup_ids": int(out[id_col].duplicated().sum()),
                  "value_counts": {str(k): int(v) for k, v in out[lab_col].astype(str).value_counts().items()},
                  "label_values_match_train": sorted(set(out[lab_col].astype(str))) ==
                  sorted({str(v) for v in lmap.values()}) if lmap else None}
        print("\nsubmission checks:", json.dumps(checks, indent=1))
        print(out.head(3).to_string())
        st["stages"]["predict"] = True
        st["submission"] = out_path
        st["checks"] = checks
        chunked.write_state(st_path, st)

    print("\nDONE", json.dumps({k: st["stages"].get(k, False) for k in
                                ["inspect", "features", "train", "finalize", "predict"]}))
    print("submission:", st.get("submission"))


if __name__ == "__main__":
    main()
