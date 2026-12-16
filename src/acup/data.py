"""Loaders for the SkillCorner open data (A-League 2024/25; any match in the same format works).

The data folder is read from the ``SKILLCORNER_DATA_DIR`` environment variable (the ``data/`` folder of a clone of
https://github.com/SkillCorner/opendata). Tracking is cached as long-format parquet on first read
(``ACUP_CACHE_DIR``; default: ``../../cache`` next to the data folder).

Coordinate conventions
----------------------
* Tracking: metres, origin at the centre spot, raw direction (teams switch sides at half time).
  ``home_team_side[period-1]`` gives the home team's attacking direction.
* Dynamic events / phases: normalised so that the event's team (``team_id``) always attacks left to right.
  To map to tracking use ``x_tracking = sign * x_event`` (sign = +1 left_to_right, -1 right_to_left).
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

FPS = 10


# ----------------------------------------------------------------- paths
def data_dir() -> Path:
    env = os.environ.get("SKILLCORNER_DATA_DIR")
    if not env:
        raise RuntimeError(
            "SKILLCORNER_DATA_DIR is not set. Clone https://github.com/SkillCorner/opendata (with git lfs) "
            "and point this variable to the clone's data/ folder."
        )
    p = Path(env)
    if not (p / "matches.json").exists():
        raise FileNotFoundError(f"no matches.json in {p}; SKILLCORNER_DATA_DIR must point to the data/ folder of the opendata clone")
    return p


def cache_dir() -> Path:
    p = Path(os.environ.get("ACUP_CACHE_DIR", data_dir().parent.parent / "cache"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def _mfile(match_id: int, suffix: str) -> Path:
    return data_dir() / "matches" / str(match_id) / f"{match_id}_{suffix}"


# ----------------------------------------------------------------- match info
def list_matches() -> pd.DataFrame:
    raw = json.loads((data_dir() / "matches.json").read_text(encoding="utf-8"))
    df = pd.json_normalize(raw)
    df = df.rename(columns={"home_team.short_name": "home", "away_team.short_name": "away",
                            "home_team.id": "home_id", "away_team.id": "away_id"})
    df["date"] = pd.to_datetime(df["date_time"]).dt.date
    return df[["id", "date", "home", "away", "home_id", "away_id"]].sort_values("date").reset_index(drop=True)


@lru_cache(maxsize=32)
def match_meta(match_id: int) -> dict:
    return json.loads(_mfile(match_id, "match.json").read_text(encoding="utf-8"))


def players(match_id: int) -> pd.DataFrame:
    m = match_meta(match_id)
    rows = []
    for p in m["players"]:
        role = p.get("player_role") or {}
        rows.append({
            "player_id": p["id"], "team_id": p["team_id"], "name": p["short_name"],
            "number": p["number"], "role": role.get("acronym"), "position_group": role.get("position_group"),
            "start_time": p["start_time"], "end_time": p["end_time"],
        })
    df = pd.DataFrame(rows)
    df["side"] = np.where(df.team_id == m["home_team"]["id"], "home", "away")
    return df


def attack_sign(match_id: int, team_id: int, period: int | np.ndarray) -> np.ndarray:
    """Attacking direction of a team in a period in tracking coordinates: +1 left to right, -1 right to left."""
    m = match_meta(match_id)
    home_sides = np.array([1 if s == "left_to_right" else -1 for s in m["home_team_side"]])
    sign_home = home_sides[np.asarray(period) - 1]
    return sign_home if team_id == m["home_team"]["id"] else -sign_home


# ----------------------------------------------------------------- events
def dynamic_events(match_id: int) -> pd.DataFrame:
    return pd.read_csv(_mfile(match_id, "dynamic_events.csv"), low_memory=False)


def phases(match_id: int) -> pd.DataFrame:
    return pd.read_csv(_mfile(match_id, "phases_of_play.csv"))


def all_events() -> pd.DataFrame:
    return pd.concat([dynamic_events(i) for i in list_matches().id], ignore_index=True)


def all_phases() -> pd.DataFrame:
    return pd.concat([phases(i) for i in list_matches().id], ignore_index=True)


# ----------------------------------------------------------------- tracking
def _parse_tracking(match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    f_rows, p_frame, p_pid, p_x, p_y, p_det = [], [], [], [], [], []
    with open(_mfile(match_id, "tracking_extrapolated.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            fr = json.loads(line)
            if fr.get("period") is None:
                continue
            b = fr.get("ball_data") or {}
            pos = fr.get("possession") or {}
            f_rows.append((fr["frame"], fr["period"], fr["timestamp"], b.get("x"), b.get("y"), b.get("z"),
                           b.get("is_detected"), pos.get("player_id"), pos.get("group"),
                           len(fr.get("player_data") or [])))
            for d in fr.get("player_data") or []:
                p_frame.append(fr["frame"]); p_pid.append(d["player_id"])
                p_x.append(d["x"]); p_y.append(d["y"]); p_det.append(bool(d["is_detected"]))
    frames = pd.DataFrame(f_rows, columns=["frame", "period", "timestamp", "ball_x", "ball_y", "ball_z",
                                           "ball_detected", "poss_player_id", "poss_group", "n_players"])
    frames["ball_detected"] = frames["ball_detected"].astype("boolean")
    frames["poss_player_id"] = frames["poss_player_id"].astype("Int64")
    pl = pd.DataFrame({"frame": np.array(p_frame, dtype=np.int32), "player_id": np.array(p_pid, dtype=np.int64),
                       "x": np.array(p_x, dtype=np.float32), "y": np.array(p_y, dtype=np.float32),
                       "is_detected": np.array(p_det, dtype=bool)})
    meta = players(match_id)[["player_id", "team_id", "side", "role"]]
    pl = pl.merge(frames[["frame", "period"]], on="frame", how="left").merge(meta, on="player_id", how="left")
    return frames, pl


def tracking(match_id: int, refresh: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (frames, player_positions); builds the parquet cache on the first call."""
    c = cache_dir()
    ff, fp = c / f"{match_id}_frames.parquet", c / f"{match_id}_players.parquet"
    if refresh or not (ff.exists() and fp.exists()):
        frames, pl = _parse_tracking(match_id)
        frames.to_parquet(ff, index=False)
        pl.to_parquet(fp, index=False)
    return pd.read_parquet(ff), pd.read_parquet(fp)


def to_attacking_frame(df: pd.DataFrame, match_id: int, team_id: int, x="x", y="y") -> pd.DataFrame:
    """Flip tracking coordinates so that ``team_id`` attacks left to right (returns a copy)."""
    out = df.copy()
    s = attack_sign(match_id, team_id, out["period"].to_numpy())
    out[x] = out[x] * s
    out[y] = out[y] * s
    return out
