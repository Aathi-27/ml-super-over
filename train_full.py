"""Tree on the residual matchup features, trained on every season, in fixed chunks.

Reproducible: the chunk schedule is part of the model (LightGBM restarts its
per-iteration sampling at every chunk boundary), so --chunk-plan is pinned and a
planned chunk always runs to its full size.

    python3 train_full.py --work out/f --resid-train out/resid_train.parquet \
        --resid-test out/resid_test.parquet --tag residfull --rounds 300
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chunked
from configs import CONFIGS

LAB = ["dot", "single", "double", "four", "six", "wicket", "extra"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--resid-train", required=True)
    ap.add_argument("--resid-test", required=True)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--chunk-plan", default="80,80,80,60")
    ap.add_argument("--tag", default="residfull")
    ap.add_argument("--config", default="B")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    meta = json.load(open(f"{a.work}/feat_meta.json"))
    feats = list(meta["features"])
    cats = [c for c in meta["cats"] if c in feats]
    Xtr = pd.read_parquet(f"{a.work}/Xtrain.parquet")
    Xva = pd.read_parquet(f"{a.work}/Xval.parquet")
    ytr = np.load(f"{a.work}/ytrain.npy", allow_pickle=True)
    yva = np.load(f"{a.work}/yval.npy", allow_pickle=True)
    X = pd.concat([Xtr.reset_index(drop=True), Xva.reset_index(drop=True)],
                  axis=0).reset_index(drop=True)
    y = np.concatenate([ytr, yva])
    Xte = pd.read_parquet(f"{a.work}/Xtest.parquet")

    Rtr = pd.read_parquet(a.resid_train)
    Rte = pd.read_parquet(a.resid_test)
    rcols = [c for c in Rtr.columns if c != "id"]
    X = pd.concat([X, Rtr[rcols].reset_index(drop=True)], axis=1)
    Xte = pd.concat([Xte.reset_index(drop=True), Rte[rcols].reset_index(drop=True)], axis=1)
    feats = feats + rcols

    yi = pd.Categorical(y, categories=LAB).codes.astype(np.int32)
    freq = np.bincount(yi, minlength=7) / len(yi)
    w = 1.0 / freq
    w = w / w.mean()
    sw = w[yi].astype(np.float32)
    params = dict(objective="multiclass", num_class=7, verbose=-1, num_threads=1,
                  seed=a.seed, **CONFIGS[a.config])

    os.makedirs(a.work, exist_ok=True)
    st_path = f"{a.work}/train_state_{a.tag}.json"
    mpath = f"{a.work}/model_{a.tag}.txt"
    plan = [int(x) for x in a.chunk_plan.split(",") if x.strip()]
    s = chunked.read_state(st_path)
    while s.get("done_rounds", 0) < a.rounds:
        s = chunked.train_chunk(X[feats], yi, cats, params, st_path, mpath, a.rounds,
                                weight=sw, budget_s=1e9, chunk_plan=plan)
        print("rounds", s.get("done_rounds"), "/", a.rounds,
              "chunk", s.get("chunk_seconds"), "s", flush=True)
        if s.get("done_rounds", 0) >= a.rounds:
            break

    import lightgbm as lgb
    b = lgb.Booster(model_file=mpath)
    os.makedirs(f"{a.work}/model_{a.tag}", exist_ok=True)
    b.save_model(f"{a.work}/model_{a.tag}/model.txt")
    P = b.predict(Xte[feats])
    np.save(f"{a.work}/ptest_{a.tag}.npy", P)
    print("test probabilities", P.shape,
          pd.Series(np.array(LAB)[np.argmax(P, 1)]).value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
