"""Resumable, time-budgeted training.

A single training run here does not fit in one short command window (one CPU,
~0.4-1.0 s per boosting round at 150-190k rows x 76 features). Every long job is
therefore split into chunks: each call trains a fixed number of rounds, saves the
booster and the state file, and the next call continues from that booster.

The dataset is rebuilt from the pandas frame in each call (about 5 s) instead of
being loaded from a LightGBM binary: continued training needs the raw frame so
LightGBM can seed the init score, and a binary dataset only stores a file path.

State file (JSON): done_rounds, best_rounds, best_val_logloss, seconds_per_round.
Models: <work>/model.txt (latest), <work>/model_best.txt (best validation logloss).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np


def read_state(path: str) -> dict:
    if os.path.exists(path):
        return json.load(open(path))
    return {}


def write_state(path: str, state: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    json.dump(state, open(tmp, "w"), indent=1, default=str)
    os.replace(tmp, path)


def _logloss(booster, Xva, yva) -> float:
    p = booster.predict(Xva)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(yva)), yva], 1e-9, 1.0))))


def train_chunk(X, y, cats, params, state_path: str, model_path: str,
                total_rounds: int, chunk_rounds: int = 60, weight=None,
                Xva=None, yva=None, budget_s: float = 95.0,
                exact_chunks: bool = False, chunk_plan=None) -> dict:
    """Train up to chunk_rounds more rounds, sized to fit the remaining budget."""
    import lightgbm as lgb
    state = read_state(state_path)
    done = int(state.get("done_rounds", 0))
    if done >= total_rounds:
        return state
    t0 = time.time()
    init = lgb.Booster(model_file=model_path) if (done and os.path.exists(model_path)) else None
    d = lgb.Dataset(X, label=y, weight=weight, categorical_feature=cats,
                    free_raw_data=False)
    n = min(chunk_rounds, total_rounds - done)
    if chunk_plan:
        idx = int(state.get("chunks_done", 0))
        n = min(chunk_plan[idx] if idx < len(chunk_plan) else chunk_plan[-1],
                total_rounds - done)
    per_round = state.get("seconds_per_round")
    if per_round and not exact_chunks and not chunk_plan:
        # With an explicit --chunk-plan the schedule must win: clipping the chunk
        # to the time budget would silently change the rounds per chunk (and with
        # it the tree), so a planned chunk always runs to its full size.
        fit = int(max(5, (budget_s - 12) / per_round))   # 12 s for dataset + predict
        n = max(5, min(n, fit))
    b = lgb.train(params, d, n, init_model=init)
    took = time.time() - t0
    state["seconds_per_round"] = round(took / n, 3)
    state["done_rounds"] = done + n
    if chunk_plan:
        state["chunks_done"] = int(state.get("chunks_done", 0)) + 1
    b.save_model(model_path)
    if Xva is not None and yva is not None:
        ll = _logloss(b, Xva, yva)
        state["val_logloss"] = round(ll, 6)
        if ll < state.get("best_val_logloss", 9e9) - 1e-6:
            state["best_val_logloss"] = round(ll, 6)
            state["best_rounds"] = state["done_rounds"]
            b.save_model(model_path.replace(".txt", "_best.txt"))
    state["chunk_seconds"] = round(took, 1)
    state["last_chunk_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_state(state_path, state)
    return state
