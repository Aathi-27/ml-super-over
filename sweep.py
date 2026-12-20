"""Sweep / ablation runner on the fixed public split. Resumable and budgeted.

Each job is "CONFIG" or "CONFIG:group+group" where the groups come from
run_real.GROUPS and are dropped from the feature set. Jobs train in chunks and
are scored on the tune slice (multipliers tuned there) and reported on the fixed
test slice. Repeat the same command until it prints DONE.

    python3 src/sweep.py --jobs B,C,D --rounds 250 --budget 100
    python3 src/sweep.py --jobs B:career+form,B:interactions,B:venue_team --rounds 250

Pre-written day-of ablation set (each answers one upload decision):
    B                      full feature set, the reference
    B:career+form          no player history at all (is the profile work worth it)
    B:interactions         no hand-built interactions
    B:venue_team           no venue/team aggregates (what survives on a new venue set)
    C                      no raw player ids
    D                      no ids, deeper trees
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
import prep
from configs import CONFIGS
from run_real import GROUPS, config_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SWEEP = f"{ROOT}/out/sweep"


def parse_job(job: str):
    if ":" in job:
        cfg, drops = job.split(":", 1)
        drops = [d for d in drops.split("+") if d]
    else:
        cfg, drops = job, []
    name = cfg + ("_" + "_".join(drops) if drops else "")
    return name, cfg, drops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default="B")
    ap.add_argument("--rounds", type=int, default=250)
    ap.add_argument("--chunk-rounds", type=int, default=100)
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--redo", default="")
    a = ap.parse_args()

    t0 = time.time()
    meta, Xtr_all, Xtu_all, Xte_all = prep.load()
    ytr = np.array(meta["ytr"]); ytu = np.array(meta["ytu"]); yte = np.array(meta["yte"])
    ytr_c = pd.Categorical(ytr, categories=ev.LABELS).codes
    ytu_c = pd.Categorical(ytu, categories=ev.LABELS).codes
    lab = np.array(ev.LABELS)
    redo = {x.strip() for x in a.redo.split(",") if x.strip()}

    def remaining():
        return a.budget - (time.time() - t0)

    for job in [j.strip() for j in a.jobs.split(",") if j.strip()]:
        name, cfg_name, drops = parse_job(job)
        wdir = f"{SWEEP}/{name}"
        os.makedirs(wdir, exist_ok=True)
        res_path = f"{wdir}/result.json"
        if os.path.exists(res_path) and name not in redo:
            continue
        if name in redo and os.path.exists(res_path):
            os.remove(res_path)
        feats = [f for f in meta["features"]
                 if not any(f in GROUPS.get(g, []) for g in drops)]
        if cfg_name == "C" or cfg_name == "D":
            feats = [f for f in feats if f not in ("batter_id", "bowler_id")]
        cats = [c for c in F.CAT_FEATURES if c in feats]
        Xtr, Xtu, Xte = Xtr_all[feats], Xtu_all[feats], Xte_all[feats]
        params = config_params(cfg_name)

        st = {}
        while True:
            st = chunked.train_chunk(Xtr, ytr_c, cats, params, f"{wdir}/train_state.json",
                                     f"{wdir}/model.txt", a.rounds,
                                     chunk_rounds=a.chunk_rounds, Xva=Xtu, yva=ytu_c,
                                     budget_s=max(20.0, remaining() - 10))
            print(f"{name}: rounds {st.get('done_rounds')}/{a.rounds} "
                  f"best {st.get('best_rounds')} val_logloss {st.get('best_val_logloss')} "
                  f"({st.get('seconds_per_round')} s/round)", flush=True)
            if st.get("done_rounds", 0) >= a.rounds or remaining() < 25:
                break
        if st.get("done_rounds", 0) < a.rounds:
            print(f"{name}: unfinished, call again", flush=True)
            return
        import lightgbm as lgb
        b = lgb.Booster(model_file=f"{wdir}/model_best.txt")
        it = int(st.get("best_rounds") or st["done_rounds"])
        ptu = b.predict(Xtu, num_iteration=it)
        pte = b.predict(Xte, num_iteration=it)
        rep_tu = ev.report(ytu, lab[np.argmax(ptu, 1)])
        mult, tuned = ev.tune_multipliers(ptu, ytu)
        rep_te = ev.report(yte, lab[np.argmax(pte * mult, 1)])
        rep_te_raw = ev.report(yte, lab[np.argmax(pte, 1)])
        out = {"job": name, "config": cfg_name, "drops": drops, "features": len(feats),
               "rounds": int(st["done_rounds"]), "best_rounds": it,
               "tune_macro_f1_argmax": rep_tu["macro_f1"], "tune_macro_f1_tuned": tuned,
               "test_macro_f1_argmax": rep_te_raw["macro_f1"],
               "test_macro_f1_tuned": rep_te["macro_f1"],
               "multipliers": dict(zip(ev.LABELS, np.round(mult, 3).tolist())),
               "test_report": rep_te}
        json.dump(out, open(res_path, "w"), indent=1)
        ev.log_run(f"{ROOT}/out/leaderboard.csv", f"sweep_{name}", rep_te,
                   {"source": "sweep.py", "test_macro_f1_argmax": rep_te_raw["macro_f1"],
                    "tune_macro_f1": tuned})
        print(ev.pretty(rep_te), flush=True)
        np.save(f"{wdir}/pte.npy", pte)
        np.save(f"{wdir}/ptu.npy", ptu)
        if remaining() < 10:
            print("budget spent; call again", flush=True)
            return
    print("\nDONE")


if __name__ == "__main__":
    main()
