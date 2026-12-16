"""Line-break analysis against an organised block: sample, geometry at reception (t0) and single-defender shifts.

Question: does the defending team's shape at the moment the ball carrier receives (t0 = the possession's
``frame_start``) tell us more about whether the possession's pass attempts to break one of the last two defensive
lines, after match context is controlled for?

Coordinate systems
------------------
* ``event`` coordinates (x_start, y_start): normalised so that the team in possession attacks left to right;
  the attacked goal is at x = +L/2.
* ``defending`` coordinates (xn, yn, ball_xn, ball_yn): normalised so that the defending team attacks left to
  right; its own goal is at x = -L/2. They are the event coordinates with both signs flipped:
  (x, y)_defending = (-x, -y)_event. ``h = xn + L/2`` is a player's distance to his own goal line (m).
* All geometry features use defending coordinates; the context features (ball_x, ball_abs_y) use event
  coordinates (ball x in the attacking direction, |y|).

Label scope (see ``label_scope_report``): SkillCorner fills the line-break columns only when it classifies the
defence as "organised_defense"; the sample is therefore possessions ending in a pass (``end_type == "pass"``)
with ``last_line_break`` defined.

Deliberately excluded column: ``n_passing_options_at_start`` equals the number of passing_option events that
start up to 5 frames (0.5 s) after the possession starts (verified), so it is not known at t0 (leakage).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import data as D
from . import features as F

SEED = 42
BLOCK_PHASES = ("high_block", "medium_block", "low_block")
KEY = ["match_id", "event_id"]  # event_id alone is NOT unique (repeats across matches)
N_FIELD = 10                    # defending outfield players (goalkeeper excluded)
SHIFT_M = 3.0
PRESSURE_ORD = {"no_pressure": 0, "low_pressure": 1, "medium_pressure": 2,
                "high_pressure": 3, "very_high_pressure": 4}

# ------------------------------------------------------------------ feature definitions
CONTEXT_SPLINE = ["ball_x", "ball_abs_y"]   # ball location at t0 (event coordinates), continuous
CONTEXT_ORDINAL = ["pressure_ord"]          # overall_pressure_start (0-4; missing -> imputed + indicator)
CONTEXT_CATEGORICAL = ["phase_type"]        # high/medium/low block
GEOMETRY_FEATURES = ["line_height", "line_gap", "last_line_max_gap_y",
                     "nearest_def_dist", "n_behind_ball", "block_width"]
CONTEXT_FEATURES = CONTEXT_SPLINE + CONTEXT_ORDINAL + CONTEXT_CATEGORICAL
ALL_FEATURES = CONTEXT_FEATURES + GEOMETRY_FEATURES

# Leakage guard: a feature whose name matches one of these patterns raises an AssertionError.
FORBIDDEN_PATTERNS = [
    r"^lead_to_", r"targeted", r"received", r"pass_outcome", r"_end($|_)", r"epv_delta",
    r"_reception", r"_pass$", r"end_type", r"next_phase", r"n_passing_options",
    r"line_break", r"^affected_",
]


def assert_no_leakage(columns) -> None:
    """Check feature names against the leakage patterns (AssertionError on a match)."""
    bad = [c for c in columns for p in FORBIDDEN_PATTERNS if re.search(p, c)]
    assert not bad, f"feature names that may leak outcome information: {sorted(set(bad))}"


assert_no_leakage(ALL_FEATURES)


# ------------------------------------------------------------------ events and labels
def load_events(match_ids=None) -> pd.DataFrame:
    """Dynamic events (all event types) for the given matches (default: all); coordinates normalised to the team in possession."""
    ids = list(D.list_matches().id) if match_ids is None else list(match_ids)
    return pd.concat([D.dynamic_events(int(i)) for i in ids], ignore_index=True)


def block_passes(events: pd.DataFrame) -> pd.DataFrame:
    """Player possessions against a high/medium/low block that end in a pass (``end_type == 'pass'``).

    Rows whose label is undefined are kept here; ``select_labeled`` filters them.
    """
    p = events[(events.event_type == "player_possession")
               & events.team_out_of_possession_phase_type.isin(BLOCK_PHASES)]
    return p[p.end_type == "pass"].copy()


def label_scope_report(events: pd.DataFrame) -> dict:
    """Why is ``last_line_break`` missing? Counts by organised defence, phase, pass outcome (JSON-serialisable dict)."""
    blk = events[(events.event_type == "player_possession")
                 & events.team_out_of_possession_phase_type.isin(BLOCK_PHASES)]
    p = blk[blk.end_type == "pass"].copy()
    p["lnan"] = p.last_line_break.isna()
    org = p.organised_defense.map({True: "True", False: "False"}).fillna("NA")
    d = p[~p.lnan].copy()
    d["y"] = d.furthest_line_break.isin(["second_last", "last"])
    rep = {
        "n_block_possessions": int(len(blk)), "n_pass": int(len(p)),
        "n_last_line_break_nan": int(p.lnan.sum()), "n_label_defined": int((~p.lnan).sum()),
        "nan_by_organised_defense": {k: int(v) for k, v in p[p.lnan].groupby(org[p.lnan]).size().items()},
        "defined_by_organised_defense": {k: int(v) for k, v in p[~p.lnan].groupby(org[~p.lnan]).size().items()},
        "nan_share_by_phase": p.groupby("team_out_of_possession_phase_type").lnan.mean().round(3).to_dict(),
        "nan_share_by_pass_outcome": p.groupby("pass_outcome").lnan.mean().round(3).to_dict(),
        "nan_share_by_pass_direction": p.groupby(p.pass_direction.fillna("NA")).lnan.mean().round(3).to_dict(),
        "defensive_structure_nan_among_nan": int(p[p.lnan].defensive_structure.isna().sum()),
        "pos_rate_by_pass_outcome": d.groupby("pass_outcome").y.agg(["mean", "sum", "size"]).round(4)
                                      .rename(columns={"mean": "rate", "sum": "n_pos", "size": "n"}).to_dict("index"),
        "n_pos_main": int(d.y.sum()), "n_pos_secondary": int((d.last_line_break == True).sum()),  # noqa: E712
    }
    return rep


def select_labeled(events: pd.DataFrame) -> pd.DataFrame:
    """Passes with a defined label (``last_line_break`` not missing) plus label and context columns.

    y_main      : furthest_line_break in {second_last, last}   (main label: an ATTEMPT, successful or not)
    y_secondary : last_line_break == True                       (secondary label)
    Context: ball_x / ball_abs_y (event coordinates, t0), pressure_ord, phase_type.
    ``furthest_line_break`` and ``pass_outcome`` are kept for labels and diagnostics only; they are never features.
    """
    p = block_passes(events)
    p = p[p.last_line_break.notna()].copy()
    out = pd.DataFrame({
        "match_id": p.match_id.astype(int), "event_id": p.event_id,
        "team_id": p.team_id.astype(int), "period": p.period.astype(int),
        "player_id": p.player_id.astype(int), "t0": p.frame_start.astype(int), "time_start": p.time_start,
        "y_main": p.furthest_line_break.isin(["second_last", "last"]).astype(int),
        "y_secondary": (p.last_line_break == True).astype(int),  # noqa: E712
        "furthest_line_break": p.furthest_line_break, "pass_outcome": p.pass_outcome,
        "ball_x": p.x_start.astype(float), "ball_y": p.y_start.astype(float),
        "ball_abs_y": p.y_start.abs().astype(float),
        "pressure_ord": p.overall_pressure_start.map(PRESSURE_ORD).astype(float),
        "phase_type": p.team_out_of_possession_phase_type,
        "third_start": p.third_start, "channel_start": p.channel_start,
        "sc_last_line_height": p.last_defensive_line_height_start,  # consistency check only
    })
    meta = {int(i): D.match_meta(int(i)) for i in out.match_id.unique()}
    home = out.match_id.map(lambda i: meta[i]["home_team"]["id"])
    away = out.match_id.map(lambda i: meta[i]["away_team"]["id"])
    out["def_team_id"] = np.where(out.team_id == home, away, home).astype(int)  # from the event's team_id
    out["pitch_length"] = out.match_id.map(lambda i: float(meta[i]["pitch_length"]))
    out["pitch_width"] = out.match_id.map(lambda i: float(meta[i]["pitch_width"]))
    assert (out.def_team_id != out.team_id).all()
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ lines + geometry
def assign_lines(h: np.ndarray, min_size: int = 2) -> np.ndarray:
    """Split players into 3 lines by distance to their own goal ``h`` (1-D, data driven, vectorised).

    Input: ``h`` (N, n), h = xn + L/2 in defending coordinates (m). Every split of the sorted h into 3 consecutive
    groups (each with >= ``min_size`` players) is tried and the one with the smallest within-group sum of squares
    (1-D k-means / Jenks natural breaks) is kept. No fixed 4-4-2 is assumed. k = 3 is fixed (SkillCorner also finds
    3 lines in ~78% of the sample); min_size = 2 avoids one-player "lines" (e.g. a single deep defender).
    Output: (N, n) integers; 0 = last (deepest) line, 1 = the line in front of it, 2 = the most advanced line.
    """
    h = np.asarray(h, dtype=float)
    assert h.ndim == 2 and h.shape[1] >= 3 * min_size, "h must have shape (N, n >= 3 * min_size)"
    n = h.shape[1]
    order = np.argsort(h, axis=1)
    hs = np.take_along_axis(h, order, axis=1)
    c1 = np.concatenate([np.zeros((len(h), 1)), np.cumsum(hs, axis=1)], axis=1)
    c2 = np.concatenate([np.zeros((len(h), 1)), np.cumsum(hs ** 2, axis=1)], axis=1)

    def sse(i, j):  # sum of squares of group hs[:, i:j]
        s1, s2, m = c1[:, j] - c1[:, i], c2[:, j] - c2[:, i], j - i
        return s2 - s1 ** 2 / m

    best, cuts = np.full(len(h), np.inf), np.zeros((len(h), 2), dtype=int)
    for a in range(min_size, n - 2 * min_size + 1):
        for b in range(a + min_size, n - min_size + 1):
            cost = sse(0, a) + sse(a, b) + sse(b, n)
            better = cost < best
            best = np.where(better, cost, best)
            cuts[better] = (a, b)
    rank_line = (np.arange(n)[None, :] >= cuts[:, [0]]).astype(int) + (np.arange(n)[None, :] >= cuts[:, [1]])
    lab = np.empty_like(rank_line)
    np.put_along_axis(lab, order, rank_line, axis=1)
    return lab


def geometry_features(xn, yn, ball_xn, ball_yn, half_length, lines=None) -> pd.DataFrame:
    """Defensive geometry at t0 (defending coordinates: own goal at x = -L/2; metres).

    If ``lines`` (N, 10) is given, line membership is taken from it instead of re-clustering (used for shifts).

    Input: ``xn``, ``yn`` (N, 10) defending outfield players (goalkeeper excluded); ``ball_xn``, ``ball_yn`` (N,);
    ``half_length`` (N,) = L/2. Output: DataFrame with N rows:
      line_height          distance of the deepest outfield player to his own goal line (m)
      line_gap             mean h of line 1 minus mean h of line 0 (m; last line to the line in front)
      last_line_max_gap_y  largest y gap between neighbouring players of the last line (m)
      nearest_def_dist     distance from the ball to the nearest defender (m)
      n_behind_ball        number of defenders goal-side of the ball
      block_width          y range (m);  block_length: h range (m, not used in the model)
    """
    xn, yn = np.asarray(xn, float), np.asarray(yn, float)
    ball_xn, ball_yn = np.asarray(ball_xn, float), np.asarray(ball_yn, float)
    hl = np.asarray(half_length, float)
    assert xn.shape == yn.shape and xn.ndim == 2 and xn.shape[1] == N_FIELD, "xn and yn must have shape (N, 10)"
    assert ball_xn.shape == ball_yn.shape == hl.shape == (len(xn),), "ball and half_length must have shape (N,)"
    h = xn + hl[:, None]
    lab = assign_lines(h) if lines is None else np.asarray(lines)
    assert lab.shape == h.shape
    m0, m1 = lab == 0, lab == 1
    mean0 = np.where(m0, h, 0).sum(1) / m0.sum(1)
    mean1 = np.where(m1, h, 0).sum(1) / m1.sum(1)
    ys = np.sort(np.where(m0, yn, np.nan), axis=1)      # NaNs sort last
    max_gap = np.nanmax(np.diff(ys, axis=1), axis=1)    # the last line has >= 2 players
    dist = np.hypot(xn - ball_xn[:, None], yn - ball_yn[:, None])
    return pd.DataFrame({
        "line_height": h.min(1), "line_gap": mean1 - mean0, "last_line_max_gap_y": max_gap,
        "nearest_def_dist": dist.min(1), "n_behind_ball": (h < (ball_xn + hl)[:, None]).sum(1).astype(float),
        "block_width": yn.max(1) - yn.min(1), "block_length": h.max(1) - h.min(1),
    })


# ------------------------------------------------------------------ tracking -> players at t0
def match_defenders_t0(match_id: int, ev: pd.DataFrame) -> dict:
    """Defending players at t0 for the selected events of one match (defending coordinates).

    ``ev``: rows of ``select_labeled`` for one match. The defending team comes from the event's ``def_team_id``
    (not from the tracking possession field). Goalkeepers excluded; only frames with exactly 10 outfield players.
    Returns {"row_idx": positional rows of ev kept, "xn","yn","pid","det","role": (n, 10) arrays,
             "gk_xn": (n,) goalkeeper x, "n_missing": events missing from tracking or without 10 outfield players}.
    """
    d_team = dict(zip(ev.t0, ev.def_team_id))
    pl = F.defending_players(match_id, frames=ev.t0.unique().tolist(), def_team=d_team, include_gk=True)
    gk = pl[pl.role == "GK"].groupby("frame").xn.mean()
    fld = pl[pl.role != "GK"].sort_values(["frame", "player_id"])
    cnt = fld.groupby("frame").size()
    ok_frames = cnt.index[cnt == N_FIELD]
    fld = fld[fld.frame.isin(ok_frames)]
    frames = fld.frame.to_numpy().reshape(-1, N_FIELD)[:, 0]
    assert (fld.frame.to_numpy().reshape(-1, N_FIELD) == frames[:, None]).all()
    pos = {f: i for i, f in enumerate(frames)}
    keep = ev.t0.isin(pos).to_numpy()
    idx = np.array([pos[f] for f in ev.t0[keep]], dtype=int)
    res = {"row_idx": np.flatnonzero(keep)}
    for k, col, dt in [("xn", "xn", float), ("yn", "yn", float), ("pid", "player_id", np.int64), ("det", "is_detected", bool),
                       ("role", "role", object)]:
        res[k] = fld[col].to_numpy().reshape(-1, N_FIELD).astype(dt)[idx]
    res["gk_xn"] = ev.t0[keep].map(gk).to_numpy(dtype=float)
    res["n_missing"] = int((~keep).sum())
    return res


def build_samples(events: pd.DataFrame | None = None, verbose: bool = False) -> tuple[pd.DataFrame, dict, dict]:
    """Sample table + player arrays at t0 + tracking coverage report.

    Returns (samples, tracks, coverage). ``samples``: ``select_labeled`` columns + geometry features +
    detected_share (share of defending outfield players with is_detected at t0) + gk_xn. ``tracks``: arrays aligned
    with the sample rows {"xn","yn","pid","det","role"} (N, 10; defending coordinates).
    ``coverage``: counts of events missing from tracking or without 10 outfield players.
    """
    ev_all = load_events() if events is None else events
    sel0 = select_labeled(ev_all)
    sel = sel0.dropna(subset=["ball_x", "ball_y"]).reset_index(drop=True)  # no ball location at t0 -> unusable
    parts, tr = [], {"xn": [], "yn": [], "pid": [], "det": [], "role": []}
    missing = 0
    for mid, g in sel.groupby("match_id", sort=True):
        g = g.reset_index(drop=True)
        r = match_defenders_t0(int(mid), g)
        missing += r["n_missing"]
        g = g.iloc[r["row_idx"]].reset_index(drop=True)
        hl = (g.pitch_length / 2).to_numpy()
        geo = geometry_features(r["xn"], r["yn"], -g.ball_x.to_numpy(), -g.ball_y.to_numpy(), hl)  # ball: event -> defending sign
        geo["detected_share"] = r["det"].mean(1)
        geo["gk_xn"] = r["gk_xn"]
        parts.append(pd.concat([g, geo], axis=1))
        for k in tr:
            tr[k].append(r[k])
        if verbose:
            print(f"  match {mid}: {len(g)} samples ({r['n_missing']} missing)")
    samples = pd.concat(parts, ignore_index=True)
    tracks = {k: np.concatenate(v) for k, v in tr.items()}
    coverage = {"n_labeled": int(len(sel0)), "n_dropped_nan_ball_xy": int(len(sel0) - len(sel)), "n_selected": int(len(sel)), "n_missing_or_not_10_field_players": int(missing), "n_final": int(len(samples))}
    return samples, tracks, coverage


# ------------------------------------------------------------------ validation
def validate_coordinates(samples: pd.DataFrame, tol: float = 1.0) -> dict:
    """Compare event x_start/y_start with the ball carrier's tracking position.

    Event coordinates (attacking team left to right) map to raw tracking by ``sign * x_tracking``; in defending
    coordinates (-x, -y)_event must equal tracking flipped by the defending team's sign. Returned rates are the
    share of events with |difference| < ``tol`` m. ``gk_*``: is the defending goalkeeper near his own goal?
    """
    ok_att, ok_def = [], []
    for mid, g in samples.groupby("match_id"):
        _, pl = D.tracking(int(mid))
        pl = pl[pl.frame.isin(set(g.t0))][["frame", "player_id", "x", "y"]]
        e = g.merge(pl, left_on=["t0", "player_id"], right_on=["frame", "player_id"], how="left")
        s_att = np.array([D.attack_sign(int(mid), t, p) for t, p in zip(e.team_id, e.period)], dtype=float)
        s_def = np.array([D.attack_sign(int(mid), t, p) for t, p in zip(e.def_team_id, e.period)], dtype=float)
        ok_att.append((np.hypot(e.ball_x - s_att * e.x, e.ball_y - s_att * e.y) < tol).to_numpy())
        ok_def.append((np.hypot(-e.ball_x - s_def * e.x, -e.ball_y - s_def * e.y) < tol).to_numpy())
    ok_att, ok_def = np.concatenate(ok_att), np.concatenate(ok_def)
    gk_rel = samples.gk_xn + samples.pitch_length / 2
    return {"n": int(len(samples)), "carrier_match_rate_attacker_frame": float(ok_att.mean()),
            "carrier_match_rate_defender_frame": float(ok_def.mean()), "tol_m": tol,
            "gk_distance_to_own_goal_median_m": float(gk_rel.median()),
            "gk_share_within_25m_of_own_goal": float((gk_rel < 25).mean())}


def check_line_height_consistency(samples: pd.DataFrame) -> dict:
    """Agreement of our ``line_height`` with SkillCorner's ``last_defensive_line_height_start``."""
    s = samples.dropna(subset=["sc_last_line_height"])
    diff = s.line_height - s.sc_last_line_height
    return {"n": int(len(s)), "corr": float(s.line_height.corr(s.sc_last_line_height)),
            "median_diff_m": float(diff.median()), "share_abs_diff_lt_2m": float((diff.abs() < 2).mean()),
            "share_abs_diff_lt_5m": float((diff.abs() < 5).mean())}


# ------------------------------------------------------------------ single-defender shifts
DIRECTIONS = ["ileri_x", "geri_x", "topa_dogru_y", "topdan_uzak_y"]
X_DIRECTIONS = ("ileri_x", "geri_x")
ROLE_GROUP = {"CB": "stoper", "LCB": "stoper", "RCB": "stoper",
              "LB": "bek", "RB": "bek", "LWB": "bek", "RWB": "bek",
              "DM": "orta_saha", "LDM": "orta_saha", "RDM": "orta_saha", "AM": "orta_saha",
              "LM": "kanat", "RM": "kanat", "LW": "kanat", "RW": "kanat",
              "CF": "forvet", "LF": "forvet", "RF": "forvet"}


def shift_players(xn, yn, ball_xn, ball_yn, player: int, direction: str, half_length, half_width,
                  shift: float = SHIFT_M, clip: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Move one defender (column ``player``) by ``shift`` m; returns copies (defending coordinates).

    Directions (internal names): ileri_x = step up (+x), geri_x = drop towards own goal (-x),
    topa_dogru_y = sideways towards the ball's y, topdan_uzak_y = sideways away from the ball's y.
    ``clip=True`` (unconstrained mode) clips to the pitch; ``clip=False`` does not (constrained mode, validity is
    checked by ``candidate_valid``). The ball and all other players stay where they are.
    """
    assert direction in DIRECTIONS
    xs, ys = np.array(xn, float), np.array(yn, float)
    toward = np.where(np.asarray(ball_yn) >= ys[:, player], 1.0, -1.0)
    dx = {"ileri_x": shift, "geri_x": -shift}.get(direction, 0.0)
    dy = {"topa_dogru_y": 1.0, "topdan_uzak_y": -1.0}.get(direction, 0.0) * toward * shift
    xs[:, player] = xs[:, player] + dx
    ys[:, player] = ys[:, player] + dy
    if clip:
        xs[:, player] = np.clip(xs[:, player], -half_length, half_length)
        ys[:, player] = np.clip(ys[:, player], -half_width, half_width)
    return xs, ys


def candidate_valid(xn, yn, ball_yn, player: int, direction: str, half_length, half_width,
                    shift: float = SHIFT_M, constrained: bool = True) -> np.ndarray:
    """Is a shift candidate valid? (N,) bool, defending coordinates.

    Constrained mode: sideways moves are free; x moves only if ``line_height`` (h of the deepest outfield player)
    does NOT change: the moved player cannot be the deepest one and, when dropping, must stay at or in front of
    the current last line. The new position must be on the pitch; invalid candidates are dropped (no clipping).
    Unconstrained mode: everything is valid (with clipping).
    """
    xn = np.asarray(xn, float)
    if not constrained:
        return np.ones(len(xn), dtype=bool)
    hl = np.broadcast_to(np.asarray(half_length, float), (len(xn),))
    hw = np.broadcast_to(np.asarray(half_width, float), (len(xn),))
    ball_yn = np.asarray(ball_yn, float)
    xs, ys = shift_players(xn, yn, None, ball_yn, player, direction, hl, hw, shift, clip=False)
    ok = (np.abs(xs[:, player]) <= hl) & (np.abs(ys[:, player]) <= hw)
    if direction in X_DIRECTIONS:
        h = xn + hl[:, None]
        hmin = h.min(axis=1)
        ok &= (h[:, player] > hmin + 1e-9) & (xs[:, player] + hl >= hmin - 1e-9)
    return ok


def _risk(model, ctx: pd.DataFrame, geo: pd.DataFrame) -> np.ndarray:
    X = pd.concat([ctx[CONTEXT_FEATURES].reset_index(drop=True), geo[GEOMETRY_FEATURES].reset_index(drop=True)], axis=1)
    return model.predict_proba(X[ALL_FEATURES])[:, 1]


def counterfactual_batch(model, ctx: pd.DataFrame, xn, yn, pitch_length, pitch_width, shift: float = SHIFT_M,
                         constrained: bool = True) -> dict:
    """Change in predicted risk for every sample x defender x 4 directions (model sensitivity, NOT causal).

    ``ctx``: context columns (ball_x, ball_y [event coordinates], ball_abs_y, pressure_ord, phase_type; N rows).
    ``xn``, ``yn``: (N, 10) defending coordinates. The ball is fixed; geometry is recomputed but line membership is
    KEPT as at t0 (re-clustering made line_gap jump artificially).
    ``constrained=True`` (default): candidates violating ``candidate_valid`` are dropped (delta = NaN).
    Returns {"base": (N,), "delta": (N,10,4) risk after - risk before (NaN = dropped), "valid": (N,10,4) bool,
             "dgeo": (N,10,4,6) change in GEOMETRY_FEATURES, "base_line": (N,10), "reassigned": (N,10,4)}.
    """
    assert len(ctx) == len(xn) == len(yn) and xn.shape[1] == N_FIELD
    hl, hw = np.asarray(pitch_length, float) / 2, np.asarray(pitch_width, float) / 2
    bx, by = -ctx.ball_x.to_numpy(float), -ctx.ball_y.to_numpy(float)
    geo0 = geometry_features(xn, yn, bx, by, hl)
    base = _risk(model, ctx, geo0)
    lines0 = assign_lines(xn + hl[:, None])
    reassigned = np.zeros((len(xn), N_FIELD, len(DIRECTIONS)), dtype=bool)  # would re-clustering change membership?
    g0 = geo0[GEOMETRY_FEATURES].to_numpy()
    n = len(xn)
    delta = np.full((n, N_FIELD, len(DIRECTIONS)), np.nan)
    dgeo = np.full((n, N_FIELD, len(DIRECTIONS), len(GEOMETRY_FEATURES)), np.nan)
    for j in range(N_FIELD):
        for k, d in enumerate(DIRECTIONS):
            ok = candidate_valid(xn, yn, by, j, d, hl, hw, shift, constrained)
            if not ok.any():
                continue
            xs, ys = shift_players(xn[ok], yn[ok], None, by[ok], j, d, hl[ok], hw[ok], shift, clip=not constrained)
            geo = geometry_features(xs, ys, bx[ok], by[ok], hl[ok], lines=lines0[ok])
            reassigned[ok, j, k] = (assign_lines(xs + hl[ok][:, None]) != lines0[ok]).any(1)
            delta[ok, j, k] = _risk(model, ctx.iloc[np.flatnonzero(ok)], geo) - base[ok]
            dgeo[ok, j, k] = geo[GEOMETRY_FEATURES].to_numpy() - g0[ok]
    return {"base": base, "delta": delta, "valid": ~np.isnan(delta), "dgeo": dgeo,
            "base_line": lines0, "reassigned": reassigned}


def counterfactual_scene(model, samples: pd.DataFrame, match_id: int, event_id: str, shift: float = SHIFT_M,
                         constrained: bool = True) -> dict:
    """Shift analysis for one scene (input for figures); constrained mode by default.

    ``samples``: output of ``build_samples``; the row is selected by (match_id, event_id). Players at t0 are read
    from tracking. Returns (defending coordinates, own goal at x = -L/2):
      "players": DataFrame(player_id, role, xn, yn, h, line, is_detected)   -- BEFORE the shift
      "ball": (xn, yn);  "pitch": (L, W);  "base_risk": float
      "shifts": DataFrame(player_id, direction, valid, dx, dy, x_new, y_new, risk_before, risk_after, delta)
      "best": best valid shift {player_id, direction, x_before, y_before, x_after, y_after,
              risk_before, risk_after, delta, players_after} or None
    """
    ctx = samples[(samples.match_id == match_id) & (samples.event_id == event_id)]
    assert len(ctx) == 1, "(match_id, event_id) must identify exactly one sample"
    row = ctx.iloc[0]
    pl = F.defending_players(int(match_id), frames=[int(row.t0)], def_team={int(row.t0): int(row.def_team_id)})
    pl = pl.sort_values("player_id")
    assert len(pl) == N_FIELD, "10 defending outfield players not found at t0"
    xn, yn = pl.xn.to_numpy(float)[None, :], pl.yn.to_numpy(float)[None, :]
    L, W = float(row.pitch_length), float(row.pitch_width)
    out = counterfactual_batch(model, ctx, xn, yn, [L], [W], shift, constrained)
    by = -row.ball_y
    players = pd.DataFrame({"player_id": pl.player_id.to_numpy(), "role": pl.role.to_numpy(), "xn": xn[0], "yn": yn[0],
                            "h": xn[0] + L / 2, "line": out["base_line"][0], "is_detected": pl.is_detected.to_numpy()})
    rows = []
    for j in range(N_FIELD):
        for k, d in enumerate(DIRECTIONS):
            xs, ys = shift_players(xn, yn, None, np.array([by]), j, d, L / 2, W / 2, shift, clip=not constrained)
            dl = out["delta"][0, j, k]
            rows.append({"player_id": int(pl.player_id.iat[j]), "direction": d, "valid": bool(out["valid"][0, j, k]),
                         "dx": xs[0, j] - xn[0, j], "dy": ys[0, j] - yn[0, j], "x_new": xs[0, j], "y_new": ys[0, j],
                         "risk_before": out["base"][0], "risk_after": out["base"][0] + dl, "delta": dl})
    shifts = pd.DataFrame(rows)
    best = None
    if shifts.valid.any():
        b = shifts.loc[shifts.delta.idxmin()]
        after = players[["player_id", "xn", "yn"]].copy()
        after.loc[after.player_id == b.player_id, ["xn", "yn"]] = [b.x_new, b.y_new]
        pr = players[players.player_id == b.player_id].iloc[0]
        best = {"player_id": int(b.player_id), "direction": b.direction, "x_before": pr.xn, "y_before": pr.yn,
                "x_after": b.x_new, "y_after": b.y_new, "risk_before": out["base"][0], "risk_after": b.risk_after,
                "delta": b.delta, "players_after": after}
    return {"players": players, "ball": (-row.ball_x, by), "pitch": (L, W), "base_risk": float(out["base"][0]),
            "shifts": shifts, "best": best}


def best_shifts(cf: dict, tracks: dict, ctx: pd.DataFrame) -> pd.DataFrame:
    """Per sample: the valid single shift with the largest predicted drop, plus player and feature profile.

    ``cf``: output of ``counterfactual_batch``; ``tracks``: build_samples arrays; ``ctx``: samples. Columns:
    best_slot, best_player_id, best_role, best_role_group, best_line (0 last / 1 middle / 2 front), best_side
    (ball side or far side), best_direction, best_delta, moved_detected, base_risk, n_valid, mean_delta_valid and
    d_<feature> (change of each geometry feature under the best shift).
    """
    delta = cf["delta"]
    n = len(delta)
    flat = delta.reshape(n, -1)
    arg = np.where(np.isnan(flat), np.inf, flat).argmin(1)
    ar = np.arange(n)
    j, k = arg // len(DIRECTIONS), arg % len(DIRECTIONS)
    by = -ctx.ball_y.to_numpy(float)
    role = tracks["role"][ar, j]
    out = pd.DataFrame({
        "best_slot": j, "best_player_id": tracks["pid"][ar, j], "best_role": role,
        "best_role_group": [ROLE_GROUP.get(r, "diger") for r in role],
        "best_line": cf["base_line"][ar, j],
        "best_side": np.where(tracks["yn"][ar, j] * by >= 0, "top_tarafi", "karsi_taraf"),
        "best_direction": np.array(DIRECTIONS)[k], "best_delta": flat[ar, arg],
        "moved_detected": tracks["det"][ar, j], "base_risk": cf["base"],
        "best_would_reassign": cf["reassigned"].reshape(n, -1)[ar, arg],
        "n_valid": cf["valid"].reshape(n, -1).sum(1), "mean_delta_valid": np.nanmean(flat, axis=1),
    })
    dg = cf["dgeo"].reshape(n, -1, len(GEOMETRY_FEATURES))[ar, arg]
    for i, f in enumerate(GEOMETRY_FEATURES):
        out[f"d_{f}"] = dg[:, i]
    return out


def selection_corrected_effect(d_sel: np.ndarray, d_eval: np.ndarray) -> np.ndarray:
    """Selection-bias correction: pick the best candidate with ``d_sel``, measure it with the independent ``d_eval``.

    Both are (N, 10, 4) delta arrays (NaN = dropped candidate; same validity mask). Returns d_eval at the argmin of
    d_sel for every sample (N,).
    """
    n = len(d_sel)
    arg = np.where(np.isnan(d_sel), np.inf, d_sel).reshape(n, -1).argmin(1)
    return d_eval.reshape(n, -1)[np.arange(n), arg]


def match_bootstrap_mean(values: np.ndarray, groups: np.ndarray, B: int = 2000, seed: int = SEED) -> dict:
    """Mean of per-sample values with a 95% match-level cluster bootstrap interval (NaNs ignored)."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    ug = np.unique(groups)
    s = np.array([np.nansum(values[groups == g]) for g in ug])
    c = np.array([np.sum(~np.isnan(values[groups == g])) for g in ug])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(ug), (B, len(ug)))
    bm = s[draw].sum(1) / c[draw].sum(1)
    return {"mean": float(s.sum() / c.sum()), "lo": float(np.percentile(bm, 2.5)), "hi": float(np.percentile(bm, 97.5))}


def summarize_counterfactual(delta: np.ndarray, best: pd.DataFrame, base_line: np.ndarray) -> pd.DataFrame:
    """Summary table of shift results (NaN = dropped candidate, ignored).

    Columns: scope, group, direction, n, mean, median, p05, p95, share_neg, mean_abs, share_le_m02, share_le_m05
    (share with delta <= -0.02 / -0.05), share_of_samples (for the best_by_* scopes).
    """
    N = len(delta)
    rows = []

    def add(scope, group, direction, v, share=np.nan):
        v = np.asarray(v, float).ravel()
        v = v[~np.isnan(v)]
        if not len(v):
            return
        rows.append({"scope": scope, "group": group, "direction": direction, "n": len(v), "mean": v.mean(),
                     "median": np.median(v), "p05": np.percentile(v, 5), "p95": np.percentile(v, 95),
                     "share_neg": (v < 0).mean(), "mean_abs": np.abs(v).mean(),
                     "share_le_m02": (v <= -0.02).mean(), "share_le_m05": (v <= -0.05).mean(), "share_of_samples": share})

    add("all_valid_shifts", "all", "all", delta)
    for k, d in enumerate(DIRECTIONS):
        add("by_direction", "all", d, delta[:, :, k])
    names = {0: "son_hat", 1: "ortadaki_hat", 2: "ondeki_hat"}
    for ln, nm in names.items():
        for k, d in enumerate(DIRECTIONS):
            add("by_line_direction", nm, d, np.where(base_line == ln, delta[:, :, k], np.nan))
    add("best_per_sample", "all", "all", best.best_delta)
    for col, scope in [("best_direction", "best_by_direction"), ("best_line", "best_by_line"), ("best_side", "best_by_side"),
                       ("best_role_group", "best_by_role_group"), ("best_role", "best_by_role")]:
        for g, sub in best.groupby(col):
            gname = names.get(g, g) if col == "best_line" else g
            add(scope, gname, "all", sub.best_delta, len(sub) / N)
    for (ln, d), sub in best.groupby(["best_line", "best_direction"]):
        add("best_by_line_direction", names[ln], d, sub.best_delta, len(sub) / N)
    for f in GEOMETRY_FEATURES:
        add("best_feature_change", f, "all", best[f"d_{f}"])
    add("mean_delta_per_sample", "all", "all", best.mean_delta_valid)
    return pd.DataFrame(rows)
