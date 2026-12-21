"""ML Super Over: dataset-specific model.

Written for the actual files, not a guessed schema. Two things about this dataset
drive every choice here:

  * test.csv is ONE random ball from each of 30,000 matches, shuffled, with no
    match_id. So nothing may depend on neighbouring deliveries: no "last 6 balls",
    no partnership, no runs-this-over-from-history. Everything is built from the
    columns the row itself carries, plus the player/venue/team tables.
  * test is the 2026 season and some players never appear in train, so player
    skill comes from players.csv career stats as well as from train history.

Validation holds out the latest season (2025) rather than random matches, so the
local number means something for a future season.

    python3 mso.py --stage features
    python3 mso.py --stage train --rounds 300 --budget 100     # repeat until DONE
    python3 mso.py --stage predict
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chunked
import evalutil as ev

DATA = os.path.join(HERE, "data", "real")
WORK = os.path.join(HERE, "out", "mso")
LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]
PAR_RATE = 8.5


# --------------------------------------------------------------- this_over text
_TOKEN = re.compile(r"(wd|nb|W|[0-9]|\.)")


def parse_this_over(s: pd.Series) -> pd.DataFrame:
    """'1 . 4 wd W' -> balls, runs, wickets, wides, dots, boundaries."""
    out = pd.DataFrame(index=s.index)
    balls = runs = wkts = wides = dots = fours = sixes = 0
    rows = []
    for v in s.fillna("").astype(str).values:
        toks = _TOKEN.findall(v)
        b = len(toks)
        r = sum(int(t) for t in toks if t.isdigit())
        w = sum(1 for t in toks if t == "W")
        wd = sum(1 for t in toks if t in ("wd", "nb"))
        d = sum(1 for t in toks if t in ("0", "."))
        f = sum(1 for t in toks if t == "4")
        x = sum(1 for t in toks if t == "6")
        rows.append((b, r, w, wd, d, f, x))
    arr = np.array(rows, dtype="float32")
    for i, c in enumerate(["ov_balls", "ov_runs", "ov_wkts", "ov_extras",
                           "ov_dots", "ov_fours", "ov_sixes"]):
        out[c] = arr[:, i]
    # a wide is one run the batter did not hit, and it is not a legal ball.
    # ov_runs is runs off the bat only; the over's real cost needs both.
    out["ov_extra_runs"] = out["ov_extras"].astype("float32")
    out["ov_total_runs"] = out["ov_runs"] + out["ov_extra_runs"]
    out["ov_legal_balls"] = (out["ov_balls"] - out["ov_extras"]).astype("float32")
    out.loc[s.isna(), :] = np.nan     # 17% of test rows have no over so far
    return out


def parse_this_over_recent(s: pd.Series) -> pd.DataFrame:
    """What happened most recently in this over: the last token, runs of extras,
    and how long ago the last extra or double was. Measured on the real files:
    24.9% extra when the previous ball of the over was an extra, 3.1% otherwise."""
    rows = []
    for v in s.fillna("").astype(str).values:
        toks = _TOKEN.findall(v)
        n = len(toks)
        last = toks[-1] if toks else ""
        # consecutive extras at the end of the over
        run = 0
        for t in reversed(toks):
            if t in ("wd", "nb"):
                run += 1
            else:
                break
        since_extra = since_double = np.nan
        for i in range(n - 1, -1, -1):
            if np.isnan(since_extra) and toks[i] in ("wd", "nb"):
                since_extra = n - i
            if np.isnan(since_double) and toks[i] in ("2", "3"):
                since_double = n - i
            if not np.isnan(since_extra) and not np.isnan(since_double):
                break
        rows.append((n, run, since_extra, since_double,
                     sum(1 for t in toks if t in ("2", "3")),
                     1.0 if last == "W" else 0.0,
                     1.0 if last in ("4", "6") else 0.0,
                     1.0 if last in ("0", ".") else 0.0,
                     1.0 if last in ("wd", "nb") else 0.0))
    arr = np.array(rows, dtype="float32")
    cols = ["rec_tokens", "rec_extra_run", "rec_since_extra", "rec_since_double",
            "rec_doubles", "rec_last_wicket", "rec_last_boundary", "rec_last_dot",
            "rec_last_extra"]
    out = pd.DataFrame(arr, index=s.index, columns=cols)
    out.loc[s.isna(), :] = np.nan
    return out


def add_features(df: pd.DataFrame, players: pd.DataFrame, venues: pd.DataFrame,
                 teams: pd.DataFrame, season: pd.Series,
                 extra_ix: bool = False) -> tuple[pd.DataFrame, list, list]:
    X = pd.DataFrame(index=df.index)
    bpo = 6.0
    iov = 20.0

    X["over"] = df["over"].astype("float32")
    X["ball"] = df["ball"].astype("float32")
    X["delivery"] = df["delivery"].astype("float32")
    X["over_index"] = (df["over"] - 15).clip(lower=0).astype("float32")
    X["innings"] = df["innings"].astype("float32")
    X["is_chasing"] = (df["innings"] == 2).astype("float32")
    X["score"] = df["score"].astype("float32")
    X["wickets"] = df["wickets"].astype("float32")
    X["wickets_left"] = (10 - df["wickets"]).clip(lower=0).astype("float32")
    X["balls_remaining"] = df["balls_remaining"].astype("float32")
    legal_before = (iov * bpo - df["balls_remaining"]).clip(lower=0)
    X["balls_bowled"] = legal_before.astype("float32")
    X["crr"] = (X["score"] * 6 / X["balls_bowled"].replace(0, np.nan)).astype("float32")
    needed = (df["target"] - df["score"]).clip(lower=0)
    X["runs_needed"] = needed.astype("float32")
    X["rrr"] = (needed * 6 / X["balls_remaining"].replace(0, np.nan)).astype("float32")
    X["run_rate_gap"] = (X["rrr"] - X["crr"]).astype("float32")
    X["runs_above_par"] = (X["score"] - X["balls_bowled"] / 6 * PAR_RATE).astype("float32")
    rate = X["rrr"].where(X["is_chasing"] == 1, X["crr"])
    X["pressure_index"] = (((rate - PAR_RATE) / PAR_RATE) * (1 + X["wickets"] / 10)).astype("float32")
    X["balls_per_wicket_left"] = (X["balls_remaining"] / X["wickets_left"].replace(0, np.nan)).astype("float32")
    X["balls_per_required_boundary"] = (X["balls_remaining"] / (needed / 4).replace(0, np.nan)).clip(upper=99).astype("float32")

    # striker / non-striker / bowler state in this innings or match
    X["batter_runs"] = df["batter_runs"].astype("float32")
    X["batter_balls"] = df["batter_balls"].astype("float32")
    X["batter_sr"] = (100 * df["batter_runs"] / df["batter_balls"].replace(0, np.nan)).astype("float32")
    X["non_striker_runs"] = df["non_striker_runs"].astype("float32")
    X["non_striker_balls"] = df["non_striker_balls"].astype("float32")
    X["bowler_balls"] = df["bowler_balls"].astype("float32")
    X["bowler_runs"] = df["bowler_runs"].astype("float32")
    X["bowler_wickets"] = df["bowler_wickets"].astype("float32")
    X["bowler_econ"] = (df["bowler_runs"] * 6 / df["bowler_balls"].replace(0, np.nan)).astype("float32")
    X["bowler_sr_balls"] = (df["bowler_balls"] / df["bowler_wickets"].replace(0, np.nan)).astype("float32")
    X["bowler_over_no"] = (df["bowler_balls"] // 6 + 1).astype("float32")
    X["partnership_runs"] = (df["batter_runs"] + df["non_striker_runs"]).astype("float32")
    X["fielders_out"] = df["fielders_out"].astype("float32")
    X["temperature_c"] = df["temperature_c"].astype("float32")
    X["humidity"] = df["humidity"].astype("float32")
    X["dew"] = pd.to_numeric(df["dew"], errors="coerce").astype("float32")

    # the over so far and the previous ball: the only momentum the test row has
    X = X.join(parse_this_over(df["this_over"]))
    if extra_ix:
        X = X.join(parse_this_over_recent(df["this_over"]))
        # bowler state BEFORE this over: the columns are match-cumulative
        balls_before_over = (df["bowler_balls"] - (df["ball"] - 1)).clip(lower=0)
        X["bowler_balls_before_over"] = balls_before_over.astype("float32")
        X["bowler_runs_before_over"] = (df["bowler_runs"] - X["ov_runs"]).clip(lower=0).astype("float32")
        X["bowler_wkts_before_over"] = (df["bowler_wickets"] - X["ov_wkts"]).clip(lower=0).astype("float32")
        X["bowler_econ_before_over"] = (X["bowler_runs_before_over"] * 6 /
                                        X["bowler_balls_before_over"].replace(0, np.nan)).astype("float32")

    # economy counts every run conceded over legal balls only: wides are not balls
    X["ov_run_rate"] = (X["ov_total_runs"] * 6 /
                        X["ov_legal_balls"].replace(0, np.nan)).astype("float32")
    # a new over is delivery 1, not ball 1: a wide keeps the legal ball number
    X["over_start"] = (df["delivery"].astype("float32") == 1).astype("float32")
    # fixed mapping, so train and test always encode a token the same way
    PV = {".": 0, "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "W": 5,
          "wd": 7, "nb": 7}
    pv = df["prev_ball"].astype(str).map(PV).fillna(8).astype("float32")
    X["prev_ball_code"] = pv
    X["prev_ball_code_x_over_start"] = ((pv + 1) * X["over_start"]).astype("float32")
    X["prev_is_wicket"] = (df["prev_ball"].astype(str) == "W").astype("float32")
    X["prev_is_boundary"] = df["prev_ball"].astype(str).isin(["4", "6"]).astype("float32")
    X["prev_is_extra"] = df["prev_ball"].astype(str).isin(["wd", "nb"]).astype("float32")
    X["prev_is_dot"] = df["prev_ball"].astype(str).isin(["0", "."]).astype("float32")

    cats = {}
    for c in ["pitch", "field_plan", "league", "prev_ball"]:
        if c in df.columns:
            vals = sorted(df[c].dropna().astype(str).unique().tolist())
            X[c] = pd.Categorical(df[c].astype(str), categories=vals)
            cats[c] = vals

    # ---- players.csv: the prior for players the training seasons never saw
    pmap = players.set_index("player_id")
    for role, col in [("batter_id", "bat"), ("bowler_id", "bowl")]:
        ids = df[role].astype(str)
        j = pmap.reindex(ids.values)
        if col == "bat":
            X["p_bat_sr"] = pd.to_numeric(j["career_strike_rate"], errors="coerce").to_numpy("float32")
            X["p_bat_avg"] = pd.to_numeric(j["career_bat_avg"], errors="coerce").to_numpy("float32")
        else:
            X["p_bowl_econ"] = pd.to_numeric(j["career_economy"], errors="coerce").to_numpy("float32")
            X["p_bowl_sr"] = pd.to_numeric(j["career_bowl_sr"], errors="coerce").to_numpy("float32")
    # player attributes (same for both roles; taken from the striker's row)
    jb = pmap.reindex(df["batter_id"].astype(str).values)
    jw = pmap.reindex(df["bowler_id"].astype(str).values)
    X["p_born"] = pd.to_numeric(jb["born"], errors="coerce").to_numpy("float32")
    X["p_debut"] = pd.to_numeric(jb["debut_season"], errors="coerce").to_numpy("float32")
    X["p_bowl_debut"] = pd.to_numeric(jw["debut_season"], errors="coerce").to_numpy("float32")
    for name, col, src in [("p_role", "role", jb), ("p_bat_hand", "bat_hand", jb),
                           ("p_bowl_style", "bowl_style", jw)]:
        vals = sorted(players[col].dropna().astype(str).unique().tolist())
        X[name] = pd.Categorical(pd.Series(src[col].astype(str).values, index=X.index),
                                 categories=vals + ["nan"])
        cats[name] = vals + ["nan"]

    # ---- venues.csv / teams.csv
    v = venues.set_index("venue_id")
    vj = v.reindex(df["venue_id"].astype(str).values)
    X["v_boundary_m"] = pd.to_numeric(vj["boundary_m"], errors="coerce").to_numpy("float32")
    X["v_altitude_m"] = pd.to_numeric(vj["altitude_m"], errors="coerce").to_numpy("float32")
    X["v_dew_prone"] = pd.to_numeric(vj["dew_prone"], errors="coerce").to_numpy("float32")
    t = teams.set_index("team_id")
    for side in ["batting_team", "bowling_team"]:
        vals = sorted(teams["league"].dropna().astype(str).unique().tolist())
        jt = t.reindex(df[side].astype(str).values)
        X[f"{side}_league"] = pd.Categorical(
            pd.Series(jt["league"].astype(str).values, index=X.index), categories=vals)
        cats[f"{side}_league"] = vals

    # ---- ids as categoricals only where they repeat enough to be learned
    for role in ["batter_id", "bowler_id", "venue_id"]:
        s = df[role].astype(str)
        if s.nunique() <= 1200:
            vals = sorted(s.dropna().unique().tolist())
            X[role] = pd.Categorical(s, categories=vals)
            cats[role] = vals

    # ---- interactions
    X["ix_over_x_wickets"] = (X["over_index"] * X["wickets"]).astype("float32")
    X["ix_over_x_rrr"] = (X["over_index"] * X["rrr"]).astype("float32")
    X["ix_pressure_x_wickets"] = (X["pressure_index"] * X["wickets"]).astype("float32")
    X["ix_bat_sr_x_balls_left"] = (X["batter_sr"] * X["balls_remaining"] / 100).astype("float32")
    X["ix_bowler_econ_x_over"] = (X["bowler_econ"] * X["over_index"]).astype("float32")
    X["ix_skill_vs_econ"] = (X["p_bat_sr"] - X["p_bowl_econ"]).astype("float32")
    if extra_ix:
        X["ix_boundary_x_doubles"] = (X["v_boundary_m"] * X["rec_doubles"]).astype("float32")
        X["ix_boundary_x_extra_run"] = (X["v_boundary_m"] * X["rec_extra_run"]).astype("float32")
        X["ix_econ_before_x_boundary"] = (X["bowler_econ_before_over"] * X["v_boundary_m"]).astype("float32")

    if extra_ix:
        # plan and field against skill, style against conditions, form against career
        fp = X.get("field_plan")
        if fp is not None:
            fp_code = pd.Categorical(fp).codes.astype("float32")
            X["ix_plan_x_fielders"] = (fp_code * X["fielders_out"]).astype("float32")
            X["ix_plan_x_bat_sr"] = (fp_code * X["batter_sr"]).astype("float32")
            X["ix_plan_x_pressure"] = (fp_code * X["pressure_index"]).astype("float32")
        if "p_bowl_style" in X:
            bs = pd.Categorical(X["p_bowl_style"]).codes.astype("float32")
            for c in ["pitch", "dew"]:
                if c in X:
                    X[f"ix_style_x_{c}"] = (bs * pd.Categorical(X[c]).codes.astype("float32")).astype("float32")
        if "p_bat_hand" in X and "pitch" in X:
            X["ix_hand_x_pitch"] = (pd.Categorical(X["p_bat_hand"]).codes.astype("float32")
                                    * pd.Categorical(X["pitch"]).codes.astype("float32")).astype("float32")
        X["ix_fielders_x_pressure"] = (X["fielders_out"] * X["pressure_index"]).astype("float32")
        X["ix_skill_x_boundary"] = (X["p_bat_sr"] * X["v_boundary_m"]).astype("float32")
        X["ix_econ_x_boundary"] = (X["p_bowl_econ"] * X["v_boundary_m"]).astype("float32")
        X["ix_form_vs_career_bat"] = (X["batter_sr"] - X["p_bat_sr"]).astype("float32")
        X["ix_form_vs_career_bowl"] = (X["bowler_econ"] - X["p_bowl_econ"]).astype("float32")

    X = X.replace([np.inf, -np.inf], np.nan)
    num = [c for c in X.columns if c not in cats]
    for c in num:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
    return X, num, list(cats)


def add_history_rates(tr: pd.DataFrame, y: np.ndarray, te: pd.DataFrame,
                      seasons_tr: pd.Series, season_te: int,
                      alpha: float = 25.0):
    """Season-safe player outcome profiles.

    For a row in season s the profile uses only seasons BEFORE s, so nothing in a
    row's own season (and certainly not its own match) can leak in. 2022 has no
    prior season, so it falls back to the static global prior. Test rows (2026)
    use all four training seasons. Rates are smoothed toward that season's prior
    with alpha=25, and a log1p(count) feature says how much history is behind them.
    """
    classes = LABELS
    out_tr = pd.DataFrame(index=tr.index)
    out_te = pd.DataFrame(index=te.index)
    seasons = seasons_tr.values
    prior_seasons = sorted(set(int(x) for x in np.unique(seasons)))

    def rates_for(target_frame, target_seasons, use_before):
        """use_before: season cutoff, or None for 'all training seasons'."""
        if use_before is None:
            base_mask = np.ones(len(tr), bool)
        else:
            base_mask = seasons < use_before
        base = tr[base_mask]
        ybase = y[base_mask]
        if len(base) == 0:
            # No earlier season exists (2022). Use a uniform prior: taking the
            # mean over every row would leak the labels of later seasons,
            # including whichever season is being held out.
            prior = {c: 1.0 / len(classes) for c in classes}
            base = tr.iloc[:0]
            ybase = y[:0]
        else:
            prior = {c: float((ybase == c).mean()) for c in classes}
        cols = {}
        for role in ["batter_id", "bowler_id", "non_striker_id"]:
            keys = base[role].astype(str).values
            f = pd.DataFrame({"k": keys, "y": ybase})
            tot = f.groupby("k", observed=True).size()
            by = f.groupby(["k", "y"], observed=True).size().unstack(fill_value=0)
            k = target_frame[role].astype(str).values
            n = tot.reindex(k).fillna(0.0).to_numpy()
            cols[f"{role}_h_n"] = np.log1p(n).astype("float32")
            for c in classes:
                nc = by[c].reindex(k).fillna(0.0).to_numpy() if c in by else np.zeros(len(k))
                cols[f"{role}_h_{c}"] = ((nc + alpha * prior[c]) / (n + alpha)).astype("float32")
        return pd.DataFrame(cols, index=target_frame.index)

    # training rows: for each season, only earlier seasons
    parts = []
    for s in prior_seasons:
        mask = seasons == s
        if not mask.any():
            continue
        parts.append(rates_for(tr[mask], None, use_before=s))
    if parts:
        out_tr = pd.concat(parts).reindex(tr.index)
    out_te = rates_for(te, None, use_before=None)
    return out_tr, out_te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["features", "train", "finalize", "predict", "all"])
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--chunk-rounds", type=int, default=80)
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--val-season", type=int, default=2025)
    ap.add_argument("--tune-season", type=int, default=None,
                    help="fit the decision rule on this season (trained without it) and report on --val-season")
    ap.add_argument("--config", default="B")
    ap.add_argument("--class-weight-power", type=float, default=1.0,
                    help="class weight = (1/freq)**power; >1 pushes the rare classes harder")
    ap.add_argument("--extra-weight", default="", help="e.g. double=2,extra=1.5 to bias two classes")
    ap.add_argument("--tag", default="mso")
    ap.add_argument("--work", default=None, help="working dir; use a separate one per feature variant")
    ap.add_argument("--extra-interactions", action="store_true")
    ap.add_argument("--history-rates", action="store_true")
    ap.add_argument("--full-train", action="store_true",
                    help="train on every season (no holdout); multipliers must be supplied")
    ap.add_argument("--multipliers-json", default=None)
    ap.add_argument("--data", default=None, help="folder with train.csv/test.csv/players.csv/...")
    ap.add_argument("--chunk-plan", default="",
                    help="explicit rounds per chunk, e.g. 80,80,80,60 - reproduces a run whose "
                         "chunk sizes were sized by the time budget")
    ap.add_argument("--exact-chunks", action="store_true",
                    help="train exactly --chunk-rounds per call, ignoring the time budget: "
                         "makes the chunk schedule deterministic and the run reproducible")
    ap.add_argument("--train-seasons", default="",
                    help="restrict training rows to these seasons, e.g. 2022,2023")
    ap.add_argument("--season-weights", default="",
                    help="per-season row weights, e.g. 2022=0.7,2023=0.85,2024=1.0")
    a = ap.parse_args()

    t0 = time.time()
    global WORK, DATA
    if a.data:
        DATA = a.data
    if a.work:
        WORK = a.work
    os.makedirs(WORK, exist_ok=True)
    st_path = f"{WORK}/state.json"
    st = chunked.read_state(st_path)
    st.setdefault("stages", {})

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    def remaining():
        return a.budget - (time.time() - t0)

    stages = ["features", "train", "finalize", "predict"] if a.stage == "all" else [a.stage]

    def K(name):
        # train/finalize/predict are per-tag; the feature cache is shared
        return name if name == "features" else f"{a.tag}:{name}"

    if "features" in stages and not st["stages"].get("features"):
        log("features")
        tr = pd.read_csv(f"{DATA}/train.csv", low_memory=False)
        te = pd.read_csv(f"{DATA}/test.csv", low_memory=False)
        players = pd.read_csv(f"{DATA}/players.csv")
        venues = pd.read_csv(f"{DATA}/venues.csv")
        teams = pd.read_csv(f"{DATA}/teams.csv")
        season_all = pd.Series([int(tr["season"].max())])
        Xtr, num, cats = add_features(tr, players, venues, teams, season_all,
                                      extra_ix=a.extra_interactions)
        season_te = pd.Series([int(te["season"].max())])
        Xte, _, _ = add_features(te, players, venues, teams, season_te,
                                 extra_ix=a.extra_interactions)
        # align test categoricals to train categories
        for c in cats:
            Xte[c] = pd.Categorical(Xte[c].astype(object), categories=Xtr[c].cat.categories)
        y = tr["label"].astype(str).values
        is_val = (tr["season"] == a.val_season).values
        if a.full_train:
            is_val = np.zeros(len(tr), bool)
        if a.history_rates:
            Htr, Hte = add_history_rates(tr, y, te, tr["season"], int(te["season"].max()))
            Xtr = pd.concat([Xtr.reset_index(drop=True), Htr.reset_index(drop=True)], axis=1)
            Xte = pd.concat([Xte.reset_index(drop=True), Hte.reset_index(drop=True)], axis=1)
            num = num + list(Htr.columns)
            log(f"history rate features: {len(Htr.columns)}")
        use_tr = ~is_val
        if a.train_seasons:
            keep = np.isin(tr["season"].astype(int).values,
                           [int(x) for x in a.train_seasons.split(",")])
            use_tr = use_tr & keep
            log(f"train seasons restricted to {a.train_seasons}: {int(use_tr.sum()):,} rows")
        Xtr[use_tr].to_parquet(f"{WORK}/Xtrain.parquet")
        Xtr[is_val].to_parquet(f"{WORK}/Xval.parquet")
        Xte.to_parquet(f"{WORK}/Xtest.parquet")
        np.save(f"{WORK}/ytrain.npy", y[use_tr])
        np.save(f"{WORK}/yval.npy", y[is_val])
        if a.season_weights:
            sw = {}
            for pair in [x for x in a.season_weights.split(",") if "=" in x]:
                k, v = pair.split("=")
                sw[int(k)] = float(v)
            wrow = tr["season"].astype(int).map(lambda s: sw.get(int(s), 1.0)).values[use_tr]
            np.save(f"{WORK}/wseason.npy", wrow.astype("float32"))
            log("season weights: " + ", ".join(f"{k}={v}" for k, v in sorted(sw.items())))
        json.dump({"features": num + cats, "cats": cats,
                   "rows": [int(use_tr.sum()), int(is_val.sum()), int(len(Xte))],
                   "val_season": a.val_season,
                   "label_share": pd.Series(y).value_counts(normalize=True).round(4).to_dict()},
                  open(f"{WORK}/feat_meta.json", "w"), indent=1, default=str)
        log(f"train {int(use_tr.sum()):,} val {int(is_val.sum()):,} test {len(Xte):,} "
            f"features {len(num)+len(cats)}")
        st["stages"]["features"] = True
        chunked.write_state(st_path, st)
        if remaining() < 30:
            return

    meta = json.load(open(f"{WORK}/feat_meta.json"))
    feats, cats = meta["features"], meta["cats"]

    if "train" in stages and not st["stages"].get(K("train")):
        log("train")
        import lightgbm as lgb
        from configs import CONFIGS
        Xtr = pd.read_parquet(f"{WORK}/Xtrain.parquet")
        Xva = pd.read_parquet(f"{WORK}/Xval.parquet")
        ytr = np.load(f"{WORK}/ytrain.npy", allow_pickle=True)
        yva = np.load(f"{WORK}/yval.npy", allow_pickle=True)
        ytr_c = pd.Categorical(ytr, categories=LABELS).codes
        yva_c = pd.Categorical(yva, categories=LABELS).codes if len(yva) else None
        if len(Xva) == 0:
            Xva, yva_c = None, None
        counts = pd.Series(ytr).value_counts()
        freq = counts / len(ytr)
        cw = {k: (1.0 / freq[k]) ** a.class_weight_power for k in counts.index}
        scale = float(np.mean([cw[k] for k in counts.index]))
        cw = {k: cw[k] / scale for k in cw}
        for pair in [x for x in a.extra_weight.split(",") if "=" in x]:
            k, v = pair.split("=")
            if k.strip() in cw:
                cw[k.strip()] *= float(v)
        w = pd.Series(ytr).map(cw).values
        log("class weights: " + ", ".join(f"{k}={cw[k]:.2f}" for k in cw))
        if os.path.exists(f"{WORK}/wseason.npy"):
            ws = np.load(f"{WORK}/wseason.npy")
            if len(ws) == len(w):
                w = w * ws
                log(f"season weights applied: mean {ws.mean():.3f}, "
                    f"min {ws.min():.3f}, max {ws.max():.3f}")
        params = dict(objective="multiclass", num_class=len(LABELS), num_threads=1,
                      verbose=-1, seed=7, metric="multi_logloss")
        drop_ids = bool(CONFIGS[a.config].get("drop_ids"))
        params.update({k: v for k, v in CONFIGS[a.config].items() if k != "drop_ids"})
        if drop_ids:
            id_cols = {"batter_id", "bowler_id", "venue_id"}
            feats = [f for f in feats if f not in id_cols]
            cats = [c for c in cats if c not in id_cols]
            log("drop_ids: training without " + ", ".join(sorted(id_cols)))
        cat_list = [c for c in cats if c in feats]
        plan = [int(x) for x in a.chunk_plan.split(",") if x.strip()] if a.chunk_plan else []
        while True:
            s = chunked.train_chunk(Xtr[feats], ytr_c, cat_list, params,
                                    f"{WORK}/train_state_{a.tag}.json", f"{WORK}/model_{a.tag}.txt",
                                    a.rounds, chunk_rounds=a.chunk_rounds, weight=w,
                                    exact_chunks=a.exact_chunks,
                                    chunk_plan=plan,
                                    Xva=(Xva[feats] if Xva is not None else None), yva=yva_c,
                                    budget_s=max(20.0, remaining() - 10))
            log(f"rounds {s.get('done_rounds')}/{a.rounds} best {s.get('best_rounds')} "
                f"val_logloss {s.get('best_val_logloss')} ({s.get('seconds_per_round')} s/round)")
            if s.get("done_rounds", 0) >= a.rounds or remaining() < 40:
                break
        if s.get("done_rounds", 0) < a.rounds:
            log("unfinished, call again")
            return
        st["stages"][K("train")] = True
        chunked.write_state(st_path, st)

    if "finalize" in stages and not st["stages"].get(K("finalize")):
        log("finalize")
        import lightgbm as lgb
        Xva = pd.read_parquet(f"{WORK}/Xval.parquet")[feats]
        yva = np.load(f"{WORK}/yval.npy", allow_pickle=True)
        ts = chunked.read_state(f"{WORK}/train_state_{a.tag}.json")
        it = int(ts.get("best_rounds") or ts.get("done_rounds"))
        best_path = f"{WORK}/model_{a.tag}_best.txt"
        b = lgb.Booster(model_file=best_path if os.path.exists(best_path)
                        else f"{WORK}/model_{a.tag}.txt")
        if Xva is None or len(Xva) == 0:
            src = json.load(open(a.multipliers_json)) if a.multipliers_json else {}
            src = src.get("multipliers", src)
            mult = np.array([float(src[l]) for l in LABELS])
            tuned = None
            rep_raw = {"macro_f1": None, "per_class": {}, "n": 0}
            rep_tuned = rep_raw
            log("no holdout: multipliers taken from " + str(a.multipliers_json))
        else:
            pva = b.predict(Xva, num_iteration=it)
            rep_raw = ev.report(yva, np.array(LABELS)[np.argmax(pva, 1)])
            if a.multipliers_json:
                # a rule fitted on an EARLIER season, supplied from outside:
                # never tune it on the holdout we are about to score.
                src = json.load(open(a.multipliers_json))
                src = src.get("multipliers", src)
                mult = np.array([float(src[l]) for l in LABELS])
                tuned = None
                log("multipliers taken from " + a.multipliers_json)
            else:
                mult, tuned = ev.tune_multipliers(pva, yva)
            rep_tuned = ev.report(yva, np.array(LABELS)[np.argmax(pva * mult, 1)])
        if rep_raw.get("macro_f1") is not None:
            print("\nvalidation argmax:\n" + ev.pretty(rep_raw))
            print("\nvalidation + multipliers:\n" + ev.pretty(rep_tuned))
        mdir = f"{WORK}/model_{a.tag}"
        os.makedirs(mdir, exist_ok=True)
        b.save_model(f"{mdir}/model.txt")
        json.dump({"config": a.config, "rounds": it, "features": feats, "cats": cats,
                   "multipliers": dict(zip(LABELS, mult.tolist())),
                   "val_macro_f1_argmax": rep_raw["macro_f1"],
                   "val_macro_f1_tuned": rep_tuned["macro_f1"],
                   "val_season": meta["val_season"]},
                  open(f"{mdir}/meta.json", "w"), indent=1)
        ev.log_run(f"{HERE}/out/leaderboard.csv", f"mso_{a.tag}", rep_tuned,
                   {"source": "mso.py", "val_macro_f1_argmax": rep_raw["macro_f1"]})
        st["stages"][K("finalize")] = True
        st["model_dir"] = mdir
        chunked.write_state(st_path, st)

    if "predict" in stages and not st["stages"].get(K("predict")):
        log("predict")
        import lightgbm as lgb
        mdir = st["model_dir"]
        m = json.load(open(f"{mdir}/meta.json"))
        b = lgb.Booster(model_file=f"{mdir}/model.txt")
        Xte = pd.read_parquet(f"{WORK}/Xtest.parquet")[m["features"]]
        proba = b.predict(Xte, num_iteration=m["rounds"])
        mult = np.array([m["multipliers"][l] for l in LABELS])
        pred = np.array(LABELS)[np.argmax(proba * mult, axis=1)]
        te = pd.read_csv(f"{DATA}/test.csv", usecols=["id"])
        smp = pd.read_csv(f"{DATA}/sample_submission.csv")
        out = pd.DataFrame({smp.columns[0]: smp[smp.columns[0]].astype(str)})
        pmap = pd.Series(pred, index=te["id"].astype(str).values)
        out[smp.columns[1]] = out[smp.columns[0]].map(pmap)
        miss = int(out[smp.columns[1]].isna().sum())
        if miss:
            log(f"WARNING {miss} sample ids not in test")
            out[smp.columns[1]] = out[smp.columns[1]].fillna(pd.Series(pred).mode()[0])
        path = f"{WORK}/submission_{a.tag}.csv"
        out.to_csv(path, index=False)
        checks = {"rows": int(len(out)), "rows_match_sample": int(len(out)) == int(len(smp)),
                  "nan": int(out[smp.columns[1]].isna().sum()),
                  "dup_ids": int(out[out.columns[0]].duplicated().sum()),
                  "labels_ok": set(out[smp.columns[1]].unique()) <= set(LABELS),
                  "counts": {k: int(v) for k, v in out[smp.columns[1]].value_counts().items()}}
        print(json.dumps(checks, indent=1))
        st["stages"][K("predict")] = True
        st["submission"] = path
        chunked.write_state(st_path, st)

    print("DONE", json.dumps({k: st["stages"].get(K(k), False) for k in
                              ["features", "train", "finalize", "predict"]}))
    if st.get("submission"):
        print("submission:", st["submission"])


if __name__ == "__main__":
    main()
