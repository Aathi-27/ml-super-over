"""
Feature engineering for death-over delivery outcomes.

Two layers:
  1. build_profiles(train) -> additive per-entity sums (career, venue, team),
     computed from training rows only.
  2. build_features(df, profiles) -> the row-level design matrix. Every feature
     is pre-delivery state.

Leakage control
  * Career/venue/team features are **leave-one-match-out**: for a row in match
    m we use (all sums) - (that entity's sums in match m). Without this, a train
    row is scored with a profile that already contains its own outcome, and the
    model memorises instead of generalising (valid loss blew up 1.77 -> 2.29
    before this was fixed).
  * Recent-form features are rolled with shift(1) over prior matches only.
  * Momentum features (last 6/12/18 balls, partnership, batter's balls faced)
    are cumulative sums lagged by one row, so they only see earlier deliveries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEATH_START = 16          # over 16 is the first death over
PAR_RATE = 8.5            # runs per over, par death-overs scoring rate
SHRINK_BALLS = 60.0       # empirical-Bayes prior weight, in balls
GLOBAL_SR = 1.30          # runs per ball
GLOBAL_ECON = 8.6         # runs per over
GLOBAL_WK_RATE = 0.055    # wickets per ball
FORM_N = 5                # matches in the "recent form" window

CAT_FEATURES = ["batter_id", "bowler_id", "venue", "batting_team"]
NUM_FEATURES = [
    # --- match state
    "over_no", "ball_in_over", "over_index", "innings_no", "is_chasing",
    "balls_remaining", "balls_bowled",
    "score_before", "wickets_before", "wickets_left",
    "crr", "rrr", "runs_needed", "run_rate_gap", "runs_above_par",
    # --- pressure
    "pressure_index", "wicket_pressure", "balls_per_required_boundary",
    "balls_per_wicket_left",
    # --- within-innings momentum
    "partnership_runs", "partnership_balls", "partnership_rr",
    "last6_runs", "last12_runs", "last18_runs", "last12_boundaries",
    "last12_dots", "over_runs_so_far", "over_balls_so_far",
    # --- batter / bowler state inside this innings
    "batter_balls_innings", "batter_runs_innings", "batter_sr_innings",
    "bowler_balls_innings", "bowler_over_number",
    # --- batter career (train-only, shrunk)
    "bat_sr", "bat_avg", "bat_dot_pct", "bat_boundary_pct", "bat_out_rate",
    "bat_balls_log", "bat_death_sr", "bat_death_boundary_pct",
    "bat_death_out_rate", "bat_death_balls_log",
    # --- bowler career
    "bowl_econ", "bowl_sr", "bowl_dot_pct", "bowl_wk_rate",
    "bowl_balls_log", "bowl_death_econ", "bowl_death_wk_rate",
    "bowl_death_dot_pct", "bowl_death_balls_log",
    # --- head to head
    "pair_balls", "pair_sr", "pair_out_rate",
    # --- form
    "bat_form_sr5", "bat_form_balls5", "bowl_form_econ5", "bowl_form_balls5",
    # --- venue / team
    "venue_avg_score", "venue_death_rr", "venue_n_log",
    "team_bat_death_rr", "opp_bowl_death_econ",
    # --- interactions
    "ix_over_x_wickets", "ix_over_x_rrr", "ix_bat_sr_x_balls_left",
    "ix_bowl_econ_x_over", "ix_pressure_x_wickets", "ix_death_sr_vs_econ",
    "ix_bat_sr_x_bowl_wk",
]

SUMS = ["balls", "runs", "outs", "dots", "bd", "d_balls", "d_runs", "d_outs",
        "d_bd", "d_dots"]


# --------------------------------------------------------------------- utils
def _safe_div(a, b):
    b = b if isinstance(b, pd.Series) else pd.Series(b, index=getattr(a, "index", None))
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _shrink(num, den, prior_rate, prior_n=SHRINK_BALLS):
    """Empirical-Bayes rate: (events + prior_n*prior) / (trials + prior_n)."""
    num = pd.Series(np.asarray(num, dtype="float64"))
    den = pd.Series(np.asarray(den, dtype="float64"))
    return (num + prior_n * prior_rate) / (den + prior_n)


# ------------------------------------------------------------------ profiles
def _prep(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    if "is_death" not in t:
        t["is_death"] = (t["over_no"] >= DEATH_START).astype(int)
    if "legal_ball" not in t:
        t["legal_ball"] = 1
    wkt = t["wicket"].fillna(0)
    t["_b"] = t["legal_ball"].fillna(1)
    t["_runs"] = t["runs_total"].fillna(0)
    t["_wkt"] = wkt
    t["_dot"] = ((t["_runs"] == 0) & (wkt == 0)).astype(float)
    t["_bd"] = (((t["runs_batter"] == 4) | (t["runs_batter"] >= 6)) & (wkt == 0)).astype(float)
    d = t["is_death"].astype(float)
    for src, dst in [("_b", "_d_b"), ("_runs", "_d_runs"), ("_wkt", "_d_outs"),
                     ("_dot", "_d_dot"), ("_bd", "_d_bd")]:
        t[dst] = t[src] * d
    return t


def _agg(t: pd.DataFrame, keys) -> pd.DataFrame:
    cols = ["_b", "_runs", "_wkt", "_dot", "_bd", "_d_b", "_d_runs", "_d_outs",
            "_d_bd", "_d_dot"]
    out = t.groupby(keys, observed=True)[cols].sum()
    out.columns = SUMS
    return out


def build_profiles(train: pd.DataFrame, order_col: str | None = "date") -> dict:
    """Additive sums per entity, plus the same sums split by match so the
    feature builder can subtract a row's own match (leave-one-match-out)."""
    t = _prep(train)
    prof: dict = {}
    has_match = "match_id" in t.columns

    for name, keys in [("batter", ["batter_id"]), ("bowler", ["bowler_id"]),
                       ("pair", ["batter_id", "bowler_id"])]:
        if all(k in t.columns for k in keys):
            prof[name] = _agg(t, keys)
            if has_match:
                prof[name + "_pm"] = _agg(t, keys + ["match_id"])

    # venue: first-innings totals + death rates
    if "venue" in t.columns:
        inn1 = t[t["innings_no"] == 1] if "innings_no" in t.columns else t
        prof["venue"] = _agg(t, ["venue"])
        prof["venue_score"] = inn1.groupby(["venue", "match_id"], observed=True)["_runs"] \
            .sum().groupby("venue", observed=True).agg(["sum", "count"])
        if has_match:
            prof["venue_pm"] = _agg(t, ["venue", "match_id"])
            prof["venue_score_pm"] = inn1.groupby(["venue", "match_id"], observed=True)["_runs"].sum()
        prof["venue_n"] = t.groupby("venue", observed=True)["match_id"].nunique() if has_match else None

    for name, key in [("team_bat", "batting_team"), ("team_bowl", "bowling_team")]:
        if key in t.columns:
            prof[name] = _agg(t, [key])
            if has_match:
                prof[name + "_pm"] = _agg(t, [key, "match_id"])

    # ---- recent form: per-match totals, rolled over the previous FORM_N matches
    if has_match:
        if order_col and order_col in t.columns:
            order = t.groupby("match_id", observed=True)[order_col].min().sort_values().index
        else:
            # no date column: trust the file's own order (organizer files are
            # usually chronological); alphabetical ids would be arbitrary noise
            order = pd.Index(pd.unique(t["match_id"].astype(str)))
        pos = pd.Series(np.arange(len(order)), index=order)

        bm = t.groupby(["batter_id", "match_id"], observed=True).agg(
            r=("_runs", "sum"), b=("_b", "sum")).reset_index()
        bm["_m"] = bm["match_id"].map(pos)
        bm = bm.sort_values(["batter_id", "_m"])
        gb = bm.groupby("batter_id", observed=True)
        bm["f_r"] = gb["r"].transform(lambda s: s.shift().rolling(FORM_N, min_periods=1).sum())
        bm["f_b"] = gb["b"].transform(lambda s: s.shift().rolling(FORM_N, min_periods=1).sum())
        prof["batter_form"] = bm.set_index(["batter_id", "match_id"])[["f_r", "f_b"]]

        wm = t.groupby(["bowler_id", "match_id"], observed=True).agg(
            r=("_runs", "sum"), b=("_b", "sum")).reset_index()
        wm["_m"] = wm["match_id"].map(pos)
        wm = wm.sort_values(["bowler_id", "_m"])
        gw = wm.groupby("bowler_id", observed=True)
        wm["f_r"] = gw["r"].transform(lambda s: s.shift().rolling(FORM_N, min_periods=1).sum())
        wm["f_b"] = gw["b"].transform(lambda s: s.shift().rolling(FORM_N, min_periods=1).sum())
        prof["bowler_form"] = wm.set_index(["bowler_id", "match_id"])[["f_r", "f_b"]]
    return prof


def _lomo(base: pd.DataFrame | None, pm: pd.DataFrame | None, idx, pm_idx) -> dict | None:
    """effective sums for these rows = all sums - the row's own match.
    Returned as a dict of numpy arrays: the row index has duplicates, so any
    pandas alignment here would silently mis-join."""
    if base is None:
        return None
    tot = base.reindex(idx)
    if pm is not None and pm_idx is not None:
        sub = pm.reindex(pm_idx)
        return {c: tot[c].to_numpy() - sub[c].fillna(0.0).to_numpy() for c in base.columns}
    return {c: tot[c].to_numpy() for c in base.columns}


def _rate(num, den, prior_rate, prior_n=SHRINK_BALLS, scale=1.0):
    return scale * _shrink(num, den, prior_rate, prior_n)


# ------------------------------------------------------------------ features
def _within_innings(df: pd.DataFrame) -> pd.DataFrame:
    keys = [c for c in ["match_id", "innings_no"] if c in df.columns]
    out = pd.DataFrame(index=df.index)
    if not keys:
        return out
    sort = keys + [c for c in ["over_no", "ball_in_over"] if c in df.columns]
    d = df.copy()
    d["_pos"] = range(len(d))
    d = d.sort_values(sort)
    grp = [d[k] for k in keys]

    runs = d["runs_total"].fillna(0)
    ball = d["legal_ball"].fillna(1) if "legal_ball" in d else pd.Series(1.0, index=d.index)
    wkt = d["wicket"].fillna(0)
    four = ((d["runs_batter"] == 4) & (wkt == 0)).astype(float)
    six = ((d["runs_batter"] >= 6) & (wkt == 0)).astype(float)
    dot = ((runs == 0) & (wkt == 0)).astype(float)

    def cum_before(v):
        return v.groupby(grp, observed=True).cumsum() - v

    cs_runs, cs_ball, cs_wkt = cum_before(runs), cum_before(ball), cum_before(wkt)
    cs_four, cs_six, cs_dot = cum_before(four), cum_before(six), cum_before(dot)

    for k in (6, 12, 18):
        lag = cs_runs.groupby(grp, observed=True).shift(k).fillna(0.0)
        out[f"last{k}_runs"] = cs_runs - lag
    for name, cs in [("last12_boundaries", cs_four + cs_six), ("last12_dots", cs_dot)]:
        out[name] = cs - cs.groupby(grp, observed=True).shift(12).fillna(0.0)

    gk = keys + ["over_no"]
    gko = [d[k] for k in gk]
    out["over_runs_so_far"] = runs.groupby(gko, observed=True).transform(
        lambda s: s.cumsum() - s)
    out["over_balls_so_far"] = ball.groupby(gko, observed=True).transform(
        lambda s: s.cumsum() - s)

    pid = (cs_wkt.fillna(0).astype(int).astype(str) + "|" + d["match_id"].astype(str)
           + "|" + d["innings_no"].astype(str))
    out["partnership_runs"] = runs.groupby(pid, observed=True).transform(lambda s: s.cumsum() - s)
    out["partnership_balls"] = ball.groupby(pid, observed=True).transform(lambda s: s.cumsum() - s)

    if "batter_id" in d.columns:
        bk = [d[k] for k in keys + ["batter_id"]]
        out["batter_balls_innings"] = ball.groupby(bk, observed=True).transform(lambda s: s.cumsum() - s)
        out["batter_runs_innings"] = runs.groupby(bk, observed=True).transform(lambda s: s.cumsum() - s)
    if "bowler_id" in d.columns:
        wk = [d[k] for k in keys + ["bowler_id"]]
        out["bowler_balls_innings"] = ball.groupby(wk, observed=True).transform(lambda s: s.cumsum() - s)
        out["bowler_over_number"] = out["bowler_balls_innings"] // 6 + 1
    return out.sort_index()


def build_features(df: pd.DataFrame, profiles: dict) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    bpo = df.get("balls_per_over", pd.Series(6.0, index=df.index)).fillna(6.0)
    iov = df.get("innings_overs", pd.Series(20.0, index=df.index)).fillna(20.0)

    X["over_no"] = df["over_no"].astype("float32")
    X["ball_in_over"] = df["ball_in_over"].astype("float32")
    X["over_index"] = (df["over_no"] - (DEATH_START - 1)).clip(lower=0).astype("float32")
    X["innings_no"] = df["innings_no"].astype("float32")
    X["is_chasing"] = (df["innings_no"] == 2).astype("float32")

    balls_bowled = df["legal_balls_before"].astype("float32")
    X["balls_bowled"] = balls_bowled
    X["balls_remaining"] = df["balls_remaining"].astype("float32")

    score = df["score_before"].astype("float32")
    wkts = df["wickets_before"].astype("float32")
    X["score_before"] = score
    X["wickets_before"] = wkts
    X["wickets_left"] = (10 - wkts).clip(lower=0).astype("float32")

    X["crr"] = (score * 6 / balls_bowled.replace(0, np.nan)).astype("float32")
    needed = (df["target"] - score).clip(lower=0)
    X["runs_needed"] = needed.astype("float32")
    X["rrr"] = (needed * 6 / X["balls_remaining"].replace(0, np.nan)).astype("float32")
    X["run_rate_gap"] = (X["rrr"] - X["crr"]).astype("float32")
    X["runs_above_par"] = (score - balls_bowled / 6 * PAR_RATE).astype("float32")

    rate = X["rrr"].where(X["is_chasing"] == 1, X["crr"])
    X["pressure_index"] = (((rate - PAR_RATE) / PAR_RATE) * (1 + wkts / 10)).astype("float32")
    X["wicket_pressure"] = (wkts / 10 * (X["balls_remaining"] / 120)).astype("float32")
    X["balls_per_required_boundary"] = (
        X["balls_remaining"] / (needed / 4).replace(0, np.nan)).clip(upper=99).astype("float32")
    X["balls_per_wicket_left"] = (
        X["balls_remaining"] / X["wickets_left"].replace(0, np.nan)).astype("float32")

    w = _within_innings(df)
    for c in ["last6_runs", "last12_runs", "last18_runs", "last12_boundaries",
              "last12_dots", "over_runs_so_far", "over_balls_so_far",
              "partnership_runs", "partnership_balls", "batter_balls_innings",
              "batter_runs_innings", "bowler_balls_innings", "bowler_over_number"]:
        X[c] = w[c].astype("float32") if c in w else np.nan
    X["partnership_rr"] = (X["partnership_runs"] * 6 /
                           X["partnership_balls"].replace(0, np.nan)).astype("float32")
    X["batter_sr_innings"] = (100 * X["batter_runs_innings"] /
                              X["batter_balls_innings"].replace(0, np.nan)).astype("float32")

    has_match = "match_id" in df.columns
    mid = df["match_id"].astype(object) if has_match else None

    def pm_index(key_vals, keys):
        if not has_match or not keys:
            return None
        return pd.MultiIndex.from_arrays(list(key_vals) + [mid])

    # ---- batter career
    if "batter" in profiles and "batter_id" in df.columns:
        b = _lomo(profiles["batter"], profiles.get("batter_pm"),
                  df["batter_id"].astype(object).values,
                  pm_index([df["batter_id"].astype(object).values], ["batter_id"]))
        X["bat_sr"] = _rate(b["runs"], b["balls"], GLOBAL_SR, scale=100)
        X["bat_avg"] = np.clip(b["runs"] / np.where(b["outs"] == 0, np.nan, b["outs"]), None, 100)
        X["bat_dot_pct"] = _rate(b["dots"], b["balls"], 0.35, scale=100)
        X["bat_boundary_pct"] = _rate(b["bd"], b["balls"], 0.15, scale=100)
        X["bat_out_rate"] = _shrink(b["outs"], b["balls"], GLOBAL_WK_RATE).to_numpy()
        X["bat_balls_log"] = np.log1p(b["balls"])
        X["bat_death_sr"] = _rate(b["d_runs"], b["d_balls"], GLOBAL_SR, scale=100)
        X["bat_death_boundary_pct"] = _rate(b["d_bd"], b["d_balls"], 0.18, scale=100)
        X["bat_death_out_rate"] = _shrink(b["d_outs"], b["d_balls"], GLOBAL_WK_RATE).to_numpy()
        X["bat_death_balls_log"] = np.log1p(b["d_balls"])

    # ---- bowler career
    if "bowler" in profiles and "bowler_id" in df.columns:
        bw = _lomo(profiles["bowler"], profiles.get("bowler_pm"),
                   df["bowler_id"].astype(object).values,
                   pm_index([df["bowler_id"].astype(object).values], ["bowler_id"]))
        X["bowl_econ"] = _rate(bw["runs"], bw["balls"], GLOBAL_ECON / 6, scale=6)
        X["bowl_sr"] = np.clip(bw["balls"] / np.where(bw["outs"] == 0, np.nan, bw["outs"]), None, 200)
        X["bowl_dot_pct"] = _rate(bw["dots"], bw["balls"], 0.35, scale=100)
        X["bowl_wk_rate"] = _shrink(bw["outs"], bw["balls"], GLOBAL_WK_RATE).to_numpy()
        X["bowl_balls_log"] = np.log1p(bw["balls"])
        X["bowl_death_econ"] = _rate(bw["d_runs"], bw["d_balls"], GLOBAL_ECON / 6, scale=6)
        X["bowl_death_wk_rate"] = _shrink(bw["d_outs"], bw["d_balls"], GLOBAL_WK_RATE).to_numpy()
        X["bowl_death_dot_pct"] = _rate(bw["d_dots"], bw["d_balls"], 0.30, scale=100)
        X["bowl_death_balls_log"] = np.log1p(bw["d_balls"])

    # ---- head to head
    if "pair" in profiles and "batter_id" in df.columns and "bowler_id" in df.columns:
        bi, wi = df["batter_id"].astype(object).values, df["bowler_id"].astype(object).values
        p = _lomo(profiles["pair"], profiles.get("pair_pm"),
                  pd.MultiIndex.from_arrays([bi, wi]),
                  pd.MultiIndex.from_arrays([bi, wi, mid]) if has_match else None)
        X["pair_balls"] = np.nan_to_num(p["balls"], nan=0.0)
        X["pair_sr"] = _rate(np.nan_to_num(p["runs"]), np.nan_to_num(p["balls"]), GLOBAL_SR, scale=100)
        X["pair_out_rate"] = _shrink(np.nan_to_num(p["outs"]), np.nan_to_num(p["balls"]),
                                     GLOBAL_WK_RATE).to_numpy()

    # ---- form (already lagged per match; nothing to subtract)
    bf = profiles.get("batter_form")
    if bf is not None and "batter_id" in df.columns and has_match:
        idx = pd.MultiIndex.from_arrays([df["batter_id"].astype(object), mid])
        v = bf.reindex(idx)
        X["bat_form_sr5"] = (100 * _safe_div(v["f_r"], v["f_b"])).values
        X["bat_form_balls5"] = v["f_b"].values
    wf = profiles.get("bowler_form")
    if wf is not None and "bowler_id" in df.columns and has_match:
        idx = pd.MultiIndex.from_arrays([df["bowler_id"].astype(object), mid])
        v = wf.reindex(idx)
        X["bowl_form_econ5"] = (6 * _safe_div(v["f_r"], v["f_b"])).values
        X["bowl_form_balls5"] = v["f_b"].values

    # ---- venue
    if "venue" in profiles and "venue" in df.columns:
        vi = df["venue"].astype(object).values
        v = _lomo(profiles["venue"], profiles.get("venue_pm"), vi,
                  pm_index([vi], ["venue"]))
        vsc = profiles["venue_score"]
        sc = vsc["sum"].reindex(vi).to_numpy()
        cnt = vsc["count"].reindex(vi).to_numpy()
        if "venue_score_pm" in profiles and has_match:
            sub = np.nan_to_num(profiles["venue_score_pm"].reindex(
                pd.MultiIndex.from_arrays([vi, mid])).to_numpy())
            sc, cnt = sc - sub, cnt - (sub > 0)
        X["venue_avg_score"] = sc / np.where(cnt == 0, np.nan, cnt)
        X["venue_death_rr"] = _rate(v["d_runs"], v["d_balls"], GLOBAL_ECON / 6, scale=6)
        X["venue_n_log"] = np.log1p(np.nan_to_num(cnt))

    for name, key, col in [("team_bat", "batting_team", "team_bat_death_rr"),
                           ("team_bowl", "bowling_team", "opp_bowl_death_econ")]:
        if name in profiles and key in df.columns:
            ki = df[key].astype(object).values
            tb = _lomo(profiles[name], profiles.get(name + "_pm"), ki, pm_index([ki], [key]))
            X[col] = _rate(tb["d_runs"], tb["d_balls"], GLOBAL_ECON / 6, scale=6)

    # ---- interactions
    X["ix_over_x_wickets"] = (X["over_index"] * X["wickets_before"]).astype("float32")
    X["ix_over_x_rrr"] = (X["over_index"] * X["rrr"]).astype("float32")
    X["ix_bat_sr_x_balls_left"] = (X["bat_sr"] * X["balls_remaining"] / 100).astype("float32")
    X["ix_bowl_econ_x_over"] = (X["bowl_econ"] * X["over_index"]).astype("float32")
    X["ix_pressure_x_wickets"] = (X["pressure_index"] * X["wickets_before"]).astype("float32")
    X["ix_death_sr_vs_econ"] = (X["bat_death_sr"] / 100 - X["bowl_death_econ"] / 6).astype("float32")
    X["ix_bat_sr_x_bowl_wk"] = (X["bat_sr"] * X["bowl_wk_rate"]).astype("float32")

    for c in CAT_FEATURES:
        X[c] = df[c].astype("category") if c in df.columns else pd.Categorical(["?"] * len(df))
    for c in NUM_FEATURES:
        if c not in X:
            X[c] = np.nan
        X[c] = pd.to_numeric(X[c], errors="coerce").astype("float32")
    return X[NUM_FEATURES + CAT_FEATURES].replace([np.inf, -np.inf], np.nan)
