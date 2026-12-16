"""Data for the video graphics: the held-out predictions of the main model (M5) and the two example possessions.

Everything comes from the project code in ``src/acup`` and the SkillCorner open data. Nothing here changes the method:
the model is fitted on the 15 development matches and scores the 5 held-out matches, exactly as in submission.ipynb.

Display frame
-------------
Every graphic uses the event frame of the ATTACKING team: the attack goes left to right, the defending team protects
the goal on the right (x = +L/2). This is the project's defending frame rotated by 180 degrees, so distances and
left/right relations between players are unchanged.

Derived data are cached in ``outputs/video_cache`` (git-ignored; never commit it).
"""
from __future__ import annotations

import os
import pickle
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from acup import data as D  # noqa: E402
from acup import evaluate as V  # noqa: E402
from acup import extended as E  # noqa: E402
from acup import pitch as P  # noqa: E402
from acup.linebreak import assign_lines  # noqa: E402

CACHE = ROOT / "outputs" / "video_cache"
PRE_FRAMES = 30          # 3 s of tracking before the reception (10 Hz)
POST_FRAMES = 15         # 1.5 s after the possession ends


@dataclass
class Scene:
    name: str
    match_id: int
    event_id: str
    t0: int
    frame_end: int
    period: int
    clock: str
    score: float
    attempt: int
    broken_line: str | None
    pass_outcome: str
    pass_distance: float
    duration: float
    L: float
    W: float
    attack_team: str
    defend_team: str
    carrier_id: int
    target_id: int | None
    ball_event: tuple[float, float]           # display frame, at t0 (the ball location the model uses)
    features: dict
    players: pd.DataFrame                     # frame, player_id, team ('def'|'att'), is_gk, X, Y, detected
    ball: pd.DataFrame                        # frame, X, Y (tracking ball)
    geometry: dict = field(default_factory=dict)


def _display(match_id: int, def_team: int, period: np.ndarray, x, y):
    """Raw tracking -> display frame (attacking team attacks left to right)."""
    meta = D.match_meta(match_id)
    home_sides = np.array([1 if v == "left_to_right" else -1 for v in meta["home_team_side"]])
    s_def = home_sides[np.asarray(period) - 1] * (1 if def_team == meta["home_team"]["id"] else -1)
    return -s_def * np.asarray(x, float), -s_def * np.asarray(y, float)


def geometry_at_t0(sc: Scene) -> dict:
    """Recompute the model inputs shown on screen from the t0 frame, and check them against the model table."""
    f = sc.players[sc.players.frame == sc.t0]
    d = f[(f.team == "def") & ~f.is_gk].sort_values("player_id")
    gk = f[(f.team == "def") & f.is_gk]
    a = f[(f.team == "att") & ~f.is_gk]
    goal_x = sc.L / 2                                       # defended goal line in the display frame
    h = goal_x - d.X.to_numpy()                             # distance from own goal line
    lines = assign_lines(h[None, :])[0]
    m0, m1 = lines == 0, lines == 1
    h0, h1 = h[m0].mean(), h[m1].mean()
    bx, by = sc.ball_event
    # open lanes: model rule (extended.py) - attackers without the ball deeper than the second line,
    # no defender (goalkeeper included) within LANE_R of the straight ball-player segment
    px = np.r_[d.X.to_numpy(), gk.X.to_numpy()]
    py = np.r_[d.Y.to_numpy(), gk.Y.to_numpy()]
    lanes = []
    for _, r in a.iterrows():
        if r.player_id == sc.carrier_id or goal_x - r.X >= h1:
            continue
        v = np.array([r.X - bx, r.Y - by])
        rel = np.c_[px - bx, py - by]
        t = np.clip(rel @ v / (v @ v), 0, 1)
        if np.hypot(*(rel - t[:, None] * v).T).min() > E.LANE_R:
            lanes.append((r.X, r.Y, int(r.player_id)))
    before = sc.players[(sc.players.frame == sc.t0 - 10) & (sc.players.team == "def") & ~sc.players.is_gk]
    g = {
        "lines": dict(zip(d.player_id.astype(int), lines)),
        "line_height": float(h.min()), "line_x": float(goal_x - h.min()),
        "line0_x": float(goal_x - h0), "line1_x": float(goal_x - h1), "line_gap": float(h1 - h0),
        "open_lanes": lanes,
        "centroid_now": (float(d.X.mean()), float(d.Y.mean())),
        "centroid_before": (float(before.X.mean()), float(before.Y.mean())),
    }
    g["shift"] = float(np.hypot(g["centroid_now"][0] - g["centroid_before"][0],
                                g["centroid_now"][1] - g["centroid_before"][1]))
    ft = sc.features
    assert abs(g["line_height"] - ft["line_height"]) < 0.05, (g["line_height"], ft["line_height"])
    assert abs(g["line_gap"] - ft["line_gap"]) < 0.05, (g["line_gap"], ft["line_gap"])
    assert len(lanes) == int(ft["n_open_lanes_beyond_l1"]), (len(lanes), ft["n_open_lanes_beyond_l1"])
    assert abs(g["shift"] - ft["def_centroid_shift_1s"]) < 0.05, (g["shift"], ft["def_centroid_shift_1s"])
    return g


def _scene(name, row, score, events) -> Scene:
    mid = int(row.match_id)
    ev = events[mid].set_index("event_id").loc[row.event_id]
    meta = D.match_meta(mid)
    names = {meta["home_team"]["id"]: meta["home_team"]["short_name"], meta["away_team"]["id"]: meta["away_team"]["short_name"]}
    frames, pl = D.tracking(mid)
    lo, hi = int(row.t0) - PRE_FRAMES, int(ev.frame_end) + POST_FRAMES
    w = pl[(pl.frame >= lo) & (pl.frame <= hi) & (pl.period == row.period)].copy()
    w["X"], w["Y"] = _display(mid, int(row.def_team_id), w.period, w.x, w.y)
    w["team"] = np.where(w.team_id == row.def_team_id, "def", "att")
    w["is_gk"] = w.role == "GK"
    fb = frames[(frames.frame >= lo) & (frames.frame <= hi) & (frames.period == row.period)].copy()
    fb["X"], fb["Y"] = _display(mid, int(row.def_team_id), fb.period, fb.ball_x, fb.ball_y)
    sc = Scene(
        name=name, match_id=mid, event_id=row.event_id, t0=int(row.t0), frame_end=int(ev.frame_end),
        period=int(row.period), clock=str(row.time_start), score=float(score), attempt=int(row.y_main),
        broken_line=None if pd.isna(row.furthest_line_break) else str(row.furthest_line_break),
        pass_outcome=str(row.pass_outcome), pass_distance=float(ev.pass_distance), duration=float(ev.duration),
        L=float(row.pitch_length), W=float(row.pitch_width),
        attack_team=names[int(row.team_id)], defend_team=names[int(row.def_team_id)],
        carrier_id=int(row.player_id),
        target_id=None if pd.isna(ev.player_targeted_id) else int(ev.player_targeted_id),
        ball_event=(float(row.ball_x), float(row.ball_y)),
        features={k: float(row[k]) for k in V.M5F if k != "phase_type"},
        players=w[["frame", "player_id", "team", "is_gk", "X", "Y", "is_detected"]].rename(columns={"is_detected": "detected"}),
        ball=fb[["frame", "X", "Y"]].dropna(),
    )
    sc.geometry = geometry_at_t0(sc)
    return sc


def load(refresh: bool = False) -> dict:
    """Return {"df", "test", "p", "scenes", "durations", "review"} (cached)."""
    cache = CACHE / "video_data.pkl"
    if cache.exists() and not refresh:
        return pickle.loads(cache.read_bytes())
    from acup.download import ensure_data
    from acup.pipeline import build_dataset

    ensure_data(ROOT / "data" / "opendata" / "data")
    df, _, _ = build_dataset()
    held = df.match_id.isin(V.HELD_OUT)
    train, test = df[~held], df[held]
    p, _ = V.evaluate_split(train, test, "M5")
    events = {int(m): D.dynamic_events(int(m)) for m in df.match_id.unique()}
    dur = pd.concat([events[m][["event_id", "duration"]].assign(match_id=m) for m in events])
    durations = df[["match_id", "event_id"]].merge(dur, on=["match_id", "event_id"], how="left").duration.to_numpy()
    prob = pd.Series(p, index=test.index)
    scenes = {}
    for key, (title, idx) in zip(("high", "low"), P.pick_examples(test, p)):
        scenes[key] = _scene(title, df.loc[idx], prob[idx], events)
    # real ranked review list: the defending team of the high-score example, in that match
    m, team = scenes["high"].match_id, int(df.loc[df.event_id.eq(scenes["high"].event_id) & df.match_id.eq(scenes["high"].match_id), "def_team_id"].iloc[0])
    sel = (test.match_id == m) & (test.def_team_id == team)
    review = test[sel].assign(score=prob[sel]).sort_values("score", ascending=False)[
        ["time_start", "period", "score", "y_main", "furthest_line_break", "pass_outcome", "event_id"]]
    out = {"df": df, "test": test, "p": p, "scenes": scenes, "durations": durations, "review": review}
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(out))
    return out


def headline_numbers(data: dict) -> dict:
    """Every number the deck shows, computed from the held-out predictions."""
    df, test, p = data["df"], data["test"], data["p"]
    key = (test.match_id.astype(str) + "_" + test.def_team_id.astype(str)).to_numpy()
    top = V.queue_summary(test.y_main, p, key, 0.10, test.match_id)
    ci = V.queue_bootstrap(top)
    held = df.match_id.isin(V.HELD_OUT)
    ca, cag = (V.evaluate_split(df[~held], test, n)[0] for n in ("CA", "CAG"))
    gain = V.bootstrap_difference(test.y_main, cag, ca, test.match_id).loc["ROC-AUC"]
    review = data["review"]
    k = max(1, int(np.round(0.10 * len(review))))
    pm = top["per_match"]
    return {
        "n_matches": int(df.match_id.nunique()), "n_possessions": int(len(df)), "n_attempts": int(df.y_main.sum()),
        "n_held_matches": int(test.match_id.nunique()), "n_held": int(len(test)), "n_held_attempts": int(test.y_main.sum()),
        "base_rate": float(top["random_precision"]), "top10_precision": float(top["precision"]),
        "top10_reviewed": top["reviewed"], "top10_hits": top["hits"], "random_hits": top["random_hits"],
        "lift": float(top["lift"]), "lift_ci": [float(v) for v in ci["lift_ci"]],
        "matches_above_random": int((pm.hits > pm.random_hits).sum()),
        "shape_auc_gain": [float(gain["difference"]), float(gain["ci_low"]), float(gain["ci_high"])],
        "team_list_size": k, "team_list_hits": int(review.y_main.head(k).sum()), "team_rate": float(review.y_main.mean()),
        "median_duration": float(np.nanmedian(data["durations"])),
        "possessions_per_match": float(len(df) / df.match_id.nunique()),
    }


if __name__ == "__main__":
    os.environ.setdefault("SKILLCORNER_DATA_DIR", str(ROOT / "data" / "opendata" / "data"))
    import scenes as M  # pickle the classes under the module name, not __main__
    d = M.load(refresh="--refresh" in sys.argv)
    for k, v in M.headline_numbers(d).items():
        print(f"{k:24s} {v}")
    for s in d["scenes"].values():
        print(s.name, s.match_id, s.event_id, s.clock, round(s.score, 4), s.broken_line, s.attack_team, "vs", s.defend_team,
              {k: round(v, 2) if isinstance(v, float) else v for k, v in s.geometry.items() if k not in ("lines", "open_lanes")})
