"""Small neural net with entity embeddings for the categorical and id columns.

Different inductive bias from the trees: the ids get learned dense vectors, so a
batter and a bowler with similar outcome profiles end up near each other, and the
numeric features go through a shared trunk instead of axis-aligned splits.

Resumable per epoch, so a run fits in a short process window:

    python3 src/nn_model.py --work src/out/mso_p --epochs 12 --tag nn

Scores on the 2025 holdout, all rows and test-matched slices, with the shipped
2024 multipliers.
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
MULT24 = np.array([1.8, 1.8, 1.02, 1.0, 1.0, 0.84, 0.7])
DATA = os.path.join(HERE, "data", "real")


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def test_matched_scores(P, y, season, mult, seeds=20):
    meta = pd.read_csv(os.path.join(DATA, "train.csv"), usecols=["match_id", "season"])
    match = meta[meta.season == season].match_id.values
    uniq = np.unique(match)
    by = {m: np.where(match == m)[0] for m in uniq}
    L = np.array(LABELS)
    out = []
    for s in range(seeds):
        r = np.random.default_rng(100 + s)
        idx = np.array([r.choice(by[m]) for m in uniq])
        out.append(ev.report(y[idx], L[np.argmax(P[idx] * mult, 1)])["macro_f1"])
    return float(np.mean(out)), float(np.std(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="src/out/mso_p")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--tag", default="nn")
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--emb", type=int, default=12)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fixed-epochs", type=int, default=0,
                    help="train exactly this many epochs, no validation (full-data run)")
    a = ap.parse_args()
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    t0 = time.time()
    meta = json.load(open(f"{a.work}/feat_meta.json"))
    feats, cats = meta["features"], meta["cats"]
    cats = [c for c in cats if c in feats]
    nums = [c for c in feats if c not in cats]
    Xtr = pd.read_parquet(f"{a.work}/Xtrain.parquet")[feats]
    Xva = pd.read_parquet(f"{a.work}/Xval.parquet")[feats]
    ytr = np.load(f"{a.work}/ytrain.npy", allow_pickle=True)
    yva = np.load(f"{a.work}/yval.npy", allow_pickle=True)

    cards = []
    Ctr, Cva = [], []
    for c in cats:
        codes_tr = Xtr[c].cat.codes.values + 1
        codes_va = Xva[c].cat.codes.values + 1
        mx = codes_tr.max() if len(codes_va) == 0 else max(codes_tr.max(), codes_va.max())
        cards.append(int(mx) + 1)
        Ctr.append(codes_tr)
        Cva.append(codes_va)
    Ctr = np.stack(Ctr, 1).astype("int64")
    Cva = (np.stack(Cva, 1).astype("int64") if len(Xva)
           else np.zeros((0, len(cats)), dtype="int64"))

    Ntr = Xtr[nums].astype("float32").values
    Nva = Xva[nums].astype("float32").values
    med = np.nanmedian(Ntr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Ntr = np.where(np.isnan(Ntr), med, Ntr)
    Nva = np.where(np.isnan(Nva), med, Nva)
    mu, sd = Ntr.mean(0), Ntr.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Ntr = ((Ntr - mu) / sd).astype("float32")
    Nva = ((Nva - mu) / sd).astype("float32")
    log(f"train {Ntr.shape} val {Nva.shape} cats {len(cats)} cards {cards}")

    ytr_i = pd.Categorical(ytr, categories=LABELS).codes.astype("int64")
    yva_i = pd.Categorical(yva, categories=LABELS).codes.astype("int64")
    counts = np.bincount(ytr_i, minlength=len(LABELS))
    cw = len(ytr_i) / (len(LABELS) * np.maximum(counts, 1))
    cw = cw / cw.mean()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.embs = nn.ModuleList([nn.Embedding(c, min(a.emb, (c + 1) // 2))
                                       for c in cards])
            edim = sum(e.embedding_dim for e in self.embs)
            self.trunk = nn.Sequential(
                nn.Linear(edim + len(nums), 256), nn.BatchNorm1d(256), nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, len(LABELS)))

        def forward(self, c, n):
            e = torch.cat([emb(c[:, i]) for i, emb in enumerate(self.embs)], 1)
            return self.trunk(torch.cat([e, n], 1))

    out_dir = f"{a.work}/model_{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    st_path = f"{out_dir}/state.json"
    st = json.load(open(st_path)) if os.path.exists(st_path) else {}
    net = Net()
    ckpt = f"{out_dir}/net.pt"
    if st.get("epochs_done") and os.path.exists(ckpt):
        net.load_state_dict(torch.load(ckpt))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.wd)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))

    Xc = torch.from_numpy(Ctr); Xn = torch.from_numpy(Ntr); Y = torch.from_numpy(ytr_i)
    n = len(Y); bs = 4096
    done = int(st.get("epochs_done", 0))
    ep_time = st.get("sec_per_epoch")
    while done < a.epochs:
        if ep_time and time.time() - t0 + ep_time > a.budget:
            log("budget reached, call again")
            break
        t1 = time.time()
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = net(Xc[idx], Xn[idx])
            loss = lossf(out, Y[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        done += 1
        ep_time = time.time() - t1
        if len(yva_i):
            net.eval()
            with torch.no_grad():
                pv = torch.softmax(net(torch.from_numpy(Cva), torch.from_numpy(Nva)), 1).numpy()
            ll = float(-np.mean(np.log(np.clip(pv[np.arange(len(yva_i)), yva_i], 1e-9, 1.0))))
        else:
            ll = float("nan")
        better = len(yva_i) > 0 and ll < st.get("best_val_logloss", 9e9) - 1e-6
        if better:
            st["best_val_logloss"] = round(ll, 6)
            st["best_epoch"] = done
            torch.save(net.state_dict(), f"{out_dir}/net_best.pt")
        st.update(epochs_done=done, sec_per_epoch=round(ep_time, 1),
                  last_epoch_loss=round(tot / n, 4), last_val_logloss=round(ll, 6))
        json.dump(st, open(st_path, "w"), indent=1)
        torch.save(net.state_dict(), ckpt)
        log(f"epoch {done}/{a.epochs} loss {tot/n:.4f} val {ll:.4f}"
            f"{' *' if better else ''} ({ep_time:.0f}s)")
    if done < a.epochs:
        return

    if a.fixed_epochs or len(Xva) == 0:
        Xte = pd.read_parquet(f"{a.work}/Xtest.parquet")[feats]
        Cte, Nte = [], []
        for c in cats:
            Cte.append(Xte[c].cat.codes.values + 1)
        Cte = np.stack(Cte, 1).astype("int64")
        Nte = Xte[nums].astype("float32").values
        Nte = np.where(np.isnan(Nte), med, Nte)
        Nte = ((Nte - mu) / sd).astype("float32")
        net.eval()
        with torch.no_grad():
            Pt = torch.softmax(net(torch.from_numpy(Cte), torch.from_numpy(Nte)), 1).numpy()
        np.save(f"{out_dir}/ptest.npy", Pt)
        log(f"test probabilities saved for {len(Pt)} rows")
        return

    if len(yva_i) and os.path.exists(f"{out_dir}/net_best.pt"):
        net.load_state_dict(torch.load(f"{out_dir}/net_best.pt"))
        log(f"using best epoch {st.get('best_epoch')} (val logloss {st.get('best_val_logloss')})")
    net.eval()
    with torch.no_grad():
        P = torch.softmax(net(torch.from_numpy(Cva), torch.from_numpy(Nva)), 1).numpy()
    L = np.array(LABELS)
    if len(yva_i) == 0:
        log("no holdout: skipping scores")
        return
    raw = ev.report(yva, L[np.argmax(P, 1)])
    wm = ev.report(yva, L[np.argmax(P * MULT24, 1)])
    print("\nargmax:\n" + ev.pretty(raw))
    print("\nwith the 2024 multipliers:\n" + ev.pretty(wm))
    m_tm, s_tm = test_matched_scores(P, yva, int(meta["val_season"]), MULT24)
    log(f"all-rows {wm['macro_f1']:.4f} | test-matched {m_tm:.4f} (sd {s_tm:.4f})")
    np.save(f"{out_dir}/pval.npy", P)
    json.dump({"tag": a.tag, "epochs": a.epochs, "argmax": raw["macro_f1"],
               "all_rows": wm["macro_f1"], "test_matched": m_tm,
               "per_class": {k: v["f1"] for k, v in wm["per_class"].items()}},
              open(f"{out_dir}/score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
