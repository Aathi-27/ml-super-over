"""Residual matchup features: shrunk (observed - expected) outcome rates.

The expected term is a player-free context model (bowl style, field plan, over,
innings, bat hand, how settled the batter is), fitted leave-one-season-out so a
row never sees its own season. The residual is then accumulated by match order,
so a training row only ever sees earlier matches; test rows see every training
match, which is the same information a training row would have one match later.

Usage:
    python3 resid.py --split train --data data/real --out out/resid_train.parquet
    python3 resid.py --split test  --data data/real --out out/resid_test.parquet
"""
import argparse, time
import numpy as np
import pandas as pd

LAB = ["dot", "single", "double", "four", "six", "wicket", "extra"]
AGG = {"dot": [0], "bound": [3, 4], "wkt": [5], "one": [1, 2]}
SH = {"bat_style": 40, "bat_plan": 40, "bat_set": 60, "bowl_role": 80,
      "bat_style_plan": 80, "pair": 30}


def log(*a):
    print(*a, flush=True)


def flat(*arrs):
    return pd.factorize(pd.MultiIndex.from_arrays([pd.Series(a) for a in arrs]),
                        sort=False)[0].astype(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], required=True)
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()

    cols = ["id", "match_id", "season", "innings", "over", "ball", "field_plan",
            "batter_id", "bowler_id", "batter_balls"]
    tr = pd.read_csv(f"{a.data}/train.csv", usecols=cols + ["label"], low_memory=False)
    if a.split == "test":
        _hdr = pd.read_csv(f"{a.data}/test.csv", nrows=1)
        te = pd.read_csv(f"{a.data}/test.csv",
                         usecols=[c for c in cols if c in _hdr.columns], low_memory=False)
        te["label"] = "dot"
        te["match_id"] = -1
        allr = pd.concat([tr, te], ignore_index=True)
    else:
        allr = tr
    n_tr = len(tr)
    pl = pd.read_csv(f"{a.data}/players.csv")
    for c in ["role", "bowl_style", "bat_hand"]:
        pl[c] = pl[c].fillna("unk")
    allr = allr.merge(pl[["player_id", "role", "bowl_style"]].rename(
        columns={"player_id": "bowler_id", "role": "bowl_role", "bowl_style": "bs"}),
        on="bowler_id", how="left")
    allr = allr.merge(pl[["player_id", "bat_hand"]].rename(
        columns={"player_id": "batter_id", "bat_hand": "bh"}), on="batter_id", how="left")
    for c in ["bs", "bh", "bowl_role"]:
        allr[c] = allr[c].fillna("unk")
    log(f"{len(allr)} rows, {n_tr} train")

    Y = np.zeros((n_tr, 7), np.float32)
    yi = pd.Categorical(tr["label"].astype(str), categories=LAB).codes
    Y[np.arange(n_tr), yi] = 1.0

    ob = np.clip(allr["over"].to_numpy(), 16, 20)
    st = np.clip(allr["batter_balls"].to_numpy() // 6, 0, 2)
    bucket = flat(allr["bs"].astype(str), allr["field_plan"].astype(str), ob,
                  allr["innings"], allr["bh"].astype(str), st)
    nb = int(bucket.max()) + 1
    btr, bte = bucket[:n_tr], bucket[n_tr:]
    tot = np.zeros((nb, 7))
    for c in range(7):
        tot[:, c] = np.bincount(btr, weights=Y[:, c], minlength=nb)
    tot_n = np.bincount(btr, minlength=nb).astype(float)

    keys = {
        "bat_style": flat(allr["batter_id"], allr["bs"]),
        "bat_plan": flat(allr["batter_id"], allr["field_plan"]),
        "bat_set": flat(allr["batter_id"], st),
        "bowl_role": flat(allr["bowler_id"], allr["bowl_role"]),
        "bat_style_plan": flat(allr["batter_id"], allr["bs"], allr["field_plan"]),
        "pair": flat(allr["batter_id"], allr["bowler_id"]),
    }

    if a.split == "test":
        # test rows are later than every training row: use the full training history
        E_te = (tot[bte] + 0.5) / ((tot_n[bte] + 3.5)[:, None])
        E_tr = (tot[btr] + 0.5) / ((tot_n[btr] + 3.5)[:, None])
        R = Y - E_tr
        out = pd.DataFrame({"id": allr["id"].astype(str).values[n_tr:]})
        for name, kc in keys.items():
            ktr, kte = kc[:n_tr], kc[n_tr:]
            K = int(kc.max()) + 1
            cnt = np.bincount(ktr, minlength=K).astype(float)
            for an, cls in AGG.items():
                s = np.bincount(ktr, weights=R[:, cls].sum(1), minlength=K)
                out[f"r_{name}_{an}"] = (s[kte] / (cnt[kte] + SH[name])).astype(np.float32)
            out[f"n_{name}"] = np.log1p(cnt[kte]).astype(np.float32)
    else:
        # leave-one-season-out expected term, expanding accumulation by match order
        suniq, sinv = np.unique(allr["season"].to_numpy(), return_inverse=True)
        seas = np.zeros((len(suniq), nb, 7))
        for c in range(7):
            np.add.at(seas[:, :, c], (sinv, bucket), Y_pad(allr, Y, c))
        seas_n = np.zeros((len(suniq), nb))
        np.add.at(seas_n, (sinv, bucket), 1.0)
        E = (tot[bucket] - seas[sinv, bucket] + 0.5) / \
            ((tot_n[bucket] - seas_n[sinv, bucket] + 3.5)[:, None])
        R = Y - E[:n_tr]
        match = pd.factorize(tr["match_id"], sort=False)[0].astype(np.int64)
        out = pd.DataFrame({"id": tr["id"].astype(str)})
        for name, kc in keys.items():
            K = int(kc.max()) + 1
            idx = match * K + kc
            uidx, inv = np.unique(idx, return_inverse=True)
            um, uk = uidx // K, uidx % K
            cnt = np.bincount(inv, minlength=len(uidx)).astype(float)
            order = np.lexsort((um, uk))

            def prior(vals):
                v = vals[order]
                cs = pd.Series(v).groupby(uk[order], sort=False).cumsum().to_numpy()
                p = cs - v
                res = np.empty_like(p)
                res[order] = p
                return res[inv]

            pcnt = prior(cnt)
            for an, cls in AGG.items():
                s = np.bincount(inv, weights=R[:, cls].sum(1), minlength=len(uidx))
                out[f"r_{name}_{an}"] = (prior(s) / (pcnt + SH[name])).astype(np.float32)
            out[f"n_{name}"] = np.log1p(pcnt).astype(np.float32)

    out.to_parquet(a.out, index=False)
    log(f"wrote {a.out} {out.shape} in {time.time()-t0:.0f}s")


def Y_pad(allr, Y, c):
    """label indicator over all rows (test rows contribute nothing)."""
    z = np.zeros(len(allr))
    z[:len(Y)] = Y[:, c]
    return z


if __name__ == "__main__":
    main()
