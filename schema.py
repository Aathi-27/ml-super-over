"""
Canonical schema + column discovery for an unknown hackathon dataset.

Nothing here hardcodes the organizers' column names. At runtime we read the
files, normalise every header, and map it onto the canonical fields below via
an alias table plus a fuzzy fallback. Whatever cannot be mapped is reported;
whatever can be derived from what *is* mapped is derived.

Canonical fields
  id                row identifier (echoed back in the submission)
  match_id          match / game identifier
  innings_no        1 or 2
  over_no           1-based over number
  ball_in_over      1-based legal ball within the over
  batter_id         striker identity
  bowler_id         bowler identity
  non_striker_id    non-striker identity
  batting_team, bowling_team, venue
  score_before      runs scored in the innings before this delivery
  wickets_before    wickets lost before this delivery
  legal_balls_before  legal balls bowled in the innings before this delivery
  target            runs needed to win (innings 2 only)
  innings_overs     scheduled overs per innings (default 20)
  balls_per_over    default 6
  runs_batter, runs_extras, runs_total   runs on this delivery
  wicket            1 if a wicket fell on this delivery
  wide, noball, bye, legbye   extra-type flags
  label             target class (train only)
"""
from __future__ import annotations

import difflib
import re

import pandas as pd

# ------------------------------------------------------------------ aliases
# Every alias is stored already normalised (lowercase, alnum only).
ALIASES = {
    "id": ["id", "rowid", "ballid", "deliveryid", "uid", "index", "idx",
           "sampleid", "recordid", "deliveryref", "ballref", "rowref"],
    "match_id": ["matchid", "match", "gameid", "game", "matchkey", "matchcode",
                 "matchno", "matchuid", "fixtureid"],
    "innings_no": ["innings", "inning", "inningsno", "inningsnumber", "inn",
                   "inningno", "inningsid", "half"],
    "over_no": ["over", "overno", "overnumber", "overid", "ov", "overnum",
                "overindex"],
    "ball_in_over": ["ball", "ballno", "ballinover", "ballnumber", "ballnum",
                     "deliveryno", "deliveryinover", "ballofover", "ballindex"],
    "batter_id": ["batter", "batsman", "striker", "batterid", "batsmanid",
                  "strikerid", "battername", "batsmanname", "strikername",
                  "playeroffbat", "battingplayer", "facingbatter", "bat"],
    "bowler_id": ["bowler", "bowlerid", "bowlername", "bowlingplayer",
                  "playertobowl", "bowl", "bowling"],
    "non_striker_id": ["nonstriker", "nonstrikerid", "nonstrikername",
                       "otherbatter", "partner"],
    "batting_team": ["battingteam", "team", "teamid", "teamname", "batteam",
                     "batting", "battingteamid"],
    "bowling_team": ["bowlingteam", "opposition", "opponent", "bowlingteamid",
                     "fieldingteam", "bowlteam", "teambowling", "fielding", "bowlingteamname"],
    "venue": ["venue", "ground", "stadium", "city", "location", "venueid",
              "venuename"],
    "score_before": ["scorebefore", "runsscored", "runssofar", "score",
                     "cumulativeruns", "totalscore", "runsscoredbefore",
                     "scoreatstart", "currentscore", "runsatstartofball",
                     "runbefore", "scorebeforedelivery"],
    "wickets_before": ["wicketsbefore", "wickets", "wicketsdown", "wicketslost",
                       "wkts", "wicketsfallensofar", "outssomuch",
                       "wicketsatstart", "wicketsbeforedelivery", "wicketbefore"],
    "legal_balls_before": ["ballsbowled", "legalballs", "ballscompleted",
                           "ballscount", "ballssofar", "ballselapsed"],
    "balls_remaining": ["ballsremaining", "ballsleft", "ballsremainingininnings",
                        "ballsleftininnings"],
    "target": ["target", "runstarget", "targetruns", "runsneeded", "runsrequired",
               "runsneededwin", "targetscore", "runsleft", "torequire"],
    "innings_overs": ["inningsovers", "oversperinnings", "totalovers",
                      "oversperteam", "maxovers", "overs"],
    "balls_per_over": ["ballsperover", "bpo"],
    "runs_batter": ["runsbatter", "batterruns", "runsoffbat", "batruns",
                    "runsbybatter", "batsmanruns", "battingruns", "batterscore",
                    "batsmanscore", "scoreoffbat", "runsbybatsman"],
    "runs_extras": ["runsextras", "extras", "extraruns", "extrasruns",
                    "runsfromextras"],
    "runs_total": ["runstotal", "totalruns", "runs", "runsconceded",
                   "runsondelivery", "deliveryruns", "totalonball", "runsonball",
                   "runsthisball", "totalonthisball"],
    "wicket": ["wicket", "iswicket", "wicketflag", "out", "isout", "outflag",
               "wicketfallen", "wicketthisball", "dismissal", "isfallofwicket"],
    "wide": ["wide", "iswide", "wides", "wideflag"],
    "noball": ["noball", "noballs", "isnoball", "noballflag"],
    "bye": ["bye", "byes", "isbye", "byeflag"],
    "legbye": ["legbye", "legbyes", "islegbye", "legbyeflag"],
    "label": ["label", "targetclass", "outcome", "result", "class",
              "targetlabel", "deliveryoutcome", "classlabel", "labelname",
              "prediction", "outcomelabel"],
}
_NORM = {k: {re.sub(r"[^a-z0-9]", "", a) for a in v} for k, v in ALIASES.items()}
_REV = {alias: field for field, al in _NORM.items() for alias in al}

REQUIRED = ["over_no"]
DERIVABLE = ["balls_remaining", "score_before", "wickets_before",
             "legal_balls_before", "target", "innings_no"]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).lower())


def discover(columns, label_col_name=None):
    """Map raw headers -> canonical fields. Returns (mapping, report)."""
    mapping, used, report = {}, set(), []
    normed = {c: norm(c) for c in columns}
    # pass 1: exact alias match
    for c, n in normed.items():
        if n in _REV:
            f = _REV[n]
            if f not in mapping:
                mapping[f] = c
                used.add(c)
    # pass 2: containment / fuzzy for the still-missing important fields
    priority = ["id", "match_id", "innings_no", "over_no", "ball_in_over",
                "batter_id", "bowler_id", "score_before", "wickets_before",
                "runs_batter", "runs_extras", "runs_total", "wicket", "wide",
                "noball", "bye", "legbye", "target", "label", "balls_remaining",
                "legal_balls_before", "venue", "batting_team", "bowling_team"]
    for f in priority:
        if f in mapping:
            continue
        cands = [c for c in columns if c not in used]
        best, score = None, 0.0
        for c in cands:
            n = normed[c]
            for a in _NORM[f]:
                if len(a) >= 5 and (a in n or n in a):
                    s = 0.9 + 0.01 * len(a)   # prefer the longer, more specific alias
                else:
                    s = difflib.SequenceMatcher(None, n, a).ratio()
                if s > score:
                    best, score = c, s
        if best is not None and score >= 0.82:
            mapping[f] = best
            used.add(best)
    # leftover columns, for the report
    leftover = [c for c in columns if c not in used]
    for f in sorted(mapping):
        report.append(f"  {mapping[f]!r:32s} -> {f}")
    missing = [f for f in priority if f not in mapping]
    return mapping, {"mapped": report, "unmapped_columns": leftover,
                     "missing_fields": missing}


def to_canonical(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Rename + derive. Never drops rows; adds what it can."""
    out = pd.DataFrame(index=df.index)
    for field, col in mapping.items():
        out[field] = df[col]
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return complete_canonical(out)


def complete_canonical(out: pd.DataFrame) -> pd.DataFrame:
    """Fill in every canonical field that can be derived. Idempotent, so an
    already-canonical frame (the Cricsheet baseline) goes through the same code
    path as an unknown hackathon file."""
    n = len(out)

    # numeric coercion for anything that should be numeric
    for f in ["over_no", "ball_in_over", "innings_no", "score_before",
              "wickets_before", "legal_balls_before", "balls_remaining",
              "target", "innings_overs", "balls_per_over", "runs_batter",
              "runs_extras", "runs_total", "wicket", "wide", "noball", "bye",
              "legbye"]:
        if f in out:
            out[f] = pd.to_numeric(out[f], errors="coerce")

    if "innings_overs" not in out:
        out["innings_overs"] = 20.0
    if "balls_per_over" not in out:
        out["balls_per_over"] = 6.0
    if "innings_no" not in out:
        out["innings_no"] = 1.0
    if "over_no" not in out:
        raise KeyError("cannot find an over column; give me the test header and I will add an alias")

    # over numbering: normalise 0-based -> 1-based when the file clearly is 0-based
    if out["over_no"].min() == 0 and out["over_no"].max() <= out["innings_overs"].max() - 1:
        out["over_no"] = out["over_no"] + 1

    bpo = out["balls_per_over"].fillna(6)
    if "ball_in_over" not in out:
        out["ball_in_over"] = ((out.index % 6) + 1).astype(float)
    # legal balls before: derive when absent. (over-1)*bpo gets us to the start
    # of the over; inside the over count only legal deliveries seen so far, so a
    # ball column that numbers every delivery (wides included) still gives the
    # right legal-ball count.
    if "legal_balls_before" not in out:
        base = (out["over_no"] - 1) * bpo
        if "legal_ball" in out.columns or True:
            keys = [c for c in ["match_id", "innings_no", "over_no"] if c in out.columns]
            legal = out["legal_ball"] if "legal_ball" in out.columns else 1
            if keys:
                tmp = out[keys].copy()
                tmp["_l"] = pd.Series(legal, index=out.index).fillna(1)
                tmp["_pos"] = range(len(tmp))
                tmp = tmp.sort_values(keys)
                within = tmp.groupby(keys, observed=True)["_l"].transform(
                    lambda s: s.cumsum() - s)
                within = within.reindex(tmp.sort_values("_pos").index)
                out["legal_balls_before"] = (base + within).astype(float)
            else:
                out["legal_balls_before"] = base.astype(float)
    # balls remaining: prefer an explicit column, else derive
    derived_brm = (out["innings_overs"] * bpo - out["legal_balls_before"] - 1).clip(lower=0)
    if "balls_remaining" in out:
        out["balls_remaining"] = out["balls_remaining"].fillna(derived_brm)
    else:
        out["balls_remaining"] = derived_brm

    # score / wickets before: derive from the delivery rows when the file gives
    # per-ball runs and is in match order (group by match+innings, cumsum, lag)
    if ("score_before" not in out or out["score_before"].isna().all()) and "runs_total" in out:
        out["score_before"] = _cum_before(out, "runs_total")
    if ("wickets_before" not in out or out["wickets_before"].isna().all()) and "wicket" in out:
        out["wickets_before"] = _cum_before(out, "wicket")
    if "score_before" not in out:
        out["score_before"] = float("nan")
    if "wickets_before" not in out:
        out["wickets_before"] = float("nan")

    if "target" not in out:
        out["target"] = float("nan")
    if "id" not in out:
        out["id"] = out.index.astype(str)
    if "match_id" not in out:
        out["match_id"] = "m0"
    for c in ["batter_id", "bowler_id", "non_striker_id", "batting_team",
              "bowling_team", "venue"]:
        if c not in out:
            out[c] = pd.NA
    for c in ["runs_batter", "runs_extras", "runs_total", "wicket", "wide",
              "noball", "bye", "legbye"]:
        if c not in out:
            out[c] = float("nan")
    # a legal delivery is one that is neither a wide nor a no-ball
    illegal = out["wide"].fillna(0).astype(bool) | out["noball"].fillna(0).astype(bool)
    out["legal_ball"] = (~illegal).astype(int)
    if "date" in out.columns:
        out["date"] = pd.to_datetime(out["date"], errors="coerce")
    assert len(out) == n
    return out


def _cum_before(df: pd.DataFrame, col: str) -> pd.Series:
    """Cumulative sum of `col` strictly before each row, within match+innings."""
    keys = [c for c in ["match_id", "innings_no"] if c in df.columns]
    if not keys:
        return df[col].shift(1).fillna(0).cumsum()
    order = keys + [c for c in ["over_no", "ball_in_over"] if c in df.columns]
    tmp = df[order + [col]].copy()
    tmp["_pos"] = range(len(tmp))
    tmp = tmp.sort_values(order)
    g = tmp.groupby(keys, observed=True)[col]
    tmp["_c"] = g.cumsum() - tmp[col].fillna(0)
    return tmp.sort_values("_pos")["_c"]
