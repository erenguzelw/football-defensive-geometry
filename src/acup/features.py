"""Defensive shape features from tracking data."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, QhullError

from . import data as D


def _hull_area(xy: np.ndarray) -> float:
    if len(xy) < 3:
        return np.nan
    try:
        return float(ConvexHull(xy).volume)  # in 2-D, volume = area
    except QhullError:
        return np.nan


def defending_players(match_id: int, frames=None, step: int = 5, include_gk: bool = False,
                      def_team: dict | None = None) -> pd.DataFrame:
    """Players of the defending team (goalkeeper excluded by default).

    The defending team is taken from the tracking ``possession`` field unless ``def_team`` ({frame: team_id}) is
    given. Coordinates are flipped so that the defending team attacks left to right (own goal at x = -L/2).
    """
    fr, pl = D.tracking(match_id)
    m = D.match_meta(match_id)
    home_id, away_id = m["home_team"]["id"], m["away_team"]["id"]
    L = m["pitch_length"]

    fr = fr[fr.n_players > 0]
    if frames is not None:
        fr = fr[fr.frame.isin(set(frames))]
    else:
        fr = fr[fr.frame % step == 0]
    if def_team is not None:
        fr = fr.assign(def_team_id=fr.frame.map(def_team)).dropna(subset=["def_team_id"])
    else:
        fr = fr[fr.poss_group.notna()]
        fr = fr.assign(def_team_id=np.where(fr.poss_group == "home team", away_id, home_id))

    p = pl.merge(fr[["frame", "def_team_id", "ball_x", "ball_y"]], on="frame")
    p = p[p.team_id == p.def_team_id]
    if not include_gk:
        p = p[p.role != "GK"]
    p = p.copy()

    home_sign = np.array([1 if s == "left_to_right" else -1 for s in m["home_team_side"]])
    s = home_sign[p.period.to_numpy() - 1] * np.where(p.team_id == home_id, 1, -1)
    p["xn"], p["yn"] = p.x * s, p.y * s
    p["ball_xn"], p["ball_yn"] = p.ball_x * s, p.ball_y * s
    p["match_id"], p["half_length"] = match_id, L / 2
    return p


def team_shape(match_id: int, frames=None, step: int = 5, include_gk: bool = False,
               def_team: dict | None = None) -> pd.DataFrame:
    """Defensive block metrics per frame (metres).

    width/length: y/x range of the players; area: convex hull area; line_height: distance of the deepest player to
    his own goal; top_height: distance of the most advanced player. Note: SkillCorner's phases ``length`` includes
    the goalkeeper (matches exactly with include_gk=True).
    """
    p = defending_players(match_id, frames=frames, step=step, include_gk=include_gk,
                          def_team=def_team).sort_values("frame")
    out = []
    for frame, g in p.groupby("frame", sort=False):
        xy = g[["xn", "yn"]].to_numpy()
        hl = g.half_length.iat[0]
        out.append((frame, g.period.iat[0], g.def_team_id.iat[0], len(g),
                    xy[:, 1].max() - xy[:, 1].min(), xy[:, 0].max() - xy[:, 0].min(), _hull_area(xy),
                    xy[:, 0].min() + hl, xy[:, 0].max() + hl, xy[:, 0].mean() + hl,
                    g.ball_xn.iat[0] + hl, g.is_detected.mean()))
    df = pd.DataFrame(out, columns=["frame", "period", "def_team_id", "n", "width", "length", "area",
                                    "line_height", "top_height", "centroid_height", "ball_height",
                                    "detected_share"])
    df["match_id"] = match_id
    return df


def attach_phase(shape: pd.DataFrame, phases: pd.DataFrame) -> pd.DataFrame:
    """Attach the phase-of-play row to every frame (frames outside a phase are dropped)."""
    ph = phases.sort_values("frame_start")[["frame_start", "frame_end", "team_in_possession_id",
                                            "team_out_of_possession_phase_type", "team_possession_lead_to_shot"]]
    s = pd.merge_asof(shape.sort_values("frame"), ph, left_on="frame", right_on="frame_start")
    s = s[(s.frame <= s.frame_end) & (s.team_in_possession_id != s.def_team_id)]
    return s
