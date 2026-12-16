"""Extended features for model M5: defensive shape, passing lanes and attacking context at reception.

Only tracking frames at or before the reception (t0) are read, so nothing that happens after the player receives the
ball can enter a feature.

Coordinates are DEFENDING coordinates (own goal at x = -L/2, the attack moves towards -x); h = x + L/2 is a player's
distance from his own goal line. The ball is the event ball location at t0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from .linebreak import assign_lines

DT = 0.5                       # s between frame 0 and frame -5 (10 Hz)
VCAP = 12.0                    # m/s, physical cap on speeds
R0, K = 1.0, 1.0 / 3.0         # interception reach = R0 + K * distance along the pass (assumed speed ratio)
LANE_R = 2.0                   # m, a lane is blocked if a defender is closer than this to the segment
REACTION, VMAX, SIGMA = 0.7, 5.0, 0.45   # simplified time-to-intercept model (Spearman 2018)
RUN_ZONE = 15.0                # m in front of the deepest defender
OFFSETS = (0, -5, -10)         # frames: t0, t0 - 0.5 s, t0 - 1 s

SHAPE = ["def_centroid_shift_1s", "centroid_signed_dy", "l0_gap_at_ball"]
LANES = ["att_best_margin_beyond_l1", "n_open_lanes_beyond_l1", "pc_att_share_between_lines"]
ATTACK = ["carrier_vel_goal_05", "att_def_centroid_dx", "n_att_between_lines", "n_runner_zone"]
# attack-only description used to test whether defensive shape adds information beyond the attack
PURE_ATTACK = ["carrier_vel_goal_05", "att_mean_vel_goal", "att_n_ahead_ball", "att_width", "att_centroid_ball_dx"]


def build_snapshots(samples: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """All players at t0, t0-0.5 s and t0-1 s for every sample (long format, defending coordinates)."""
    s = samples.assign(sample_idx=np.arange(len(samples)))
    parts = []
    for match_id, g in s.groupby("match_id", sort=True):
        frames, players = D.tracking(int(match_id))
        meta = D.match_meta(int(match_id))
        home = meta["home_team"]["id"]
        home_sides = np.array([1 if v == "left_to_right" else -1 for v in meta["home_team_side"]])
        req = pd.DataFrame([(i, t + o, o, d, per) for i, t, d, per in zip(g.sample_idx, g.t0, g.def_team_id, g.period)
                            for o in OFFSETS], columns=["sample_idx", "frame", "offset", "def_team_id", "period"])
        p = players[players.frame.isin(set(req.frame))][["frame", "player_id", "x", "y", "team_id", "role"]]
        p = req.merge(p, on="frame", how="inner")
        p = p.merge(frames[["frame", "period"]].rename(columns={"period": "frame_period"}), on="frame", how="left")
        p = p[p.frame_period == p.period].copy()        # never cross a period boundary
        sign = home_sides[p.period.to_numpy() - 1] * np.where(p.def_team_id.to_numpy() == home, 1, -1)
        p["xn"], p["yn"] = (p.x * sign).astype("float32"), (p.y * sign).astype("float32")
        p["team"] = np.where(p.team_id == p.def_team_id, "def", "att")
        p["is_gk"] = p.role == "GK"
        parts.append(p[["sample_idx", "offset", "player_id", "team", "is_gk", "xn", "yn"]])
        if verbose:
            print(f"  snapshots: match {match_id} ({len(g)} samples)", flush=True)
    return pd.concat(parts, ignore_index=True)


def _arrays(snap: pd.DataFrame, samples: pd.DataFrame, offset: int) -> dict:
    """Aligned (N, n) arrays for one frame offset; samples with an incomplete frame stay NaN."""
    n = len(samples)
    s = snap[snap.offset == offset].sort_values(["sample_idx", "team", "is_gk", "player_id"])
    out = {}
    for key, mask, size in (("d", (s.team == "def") & ~s.is_gk, 10), ("g", (s.team == "def") & s.is_gk, 1),
                            ("a", (s.team == "att") & ~s.is_gk, 10)):
        g = s[mask]
        count = g.groupby("sample_idx").size()
        ok = count.index[count == size].to_numpy()
        g = g[g.sample_idx.isin(ok)]
        for col, name in (("xn", "x"), ("yn", "y"), ("player_id", "id")):
            a = np.full((n, size), np.nan)
            a[ok] = g[col].to_numpy(float).reshape(-1, size)
            out[key + name] = a
    carrier = samples[["player_id"]].assign(sample_idx=np.arange(n)).merge(
        s[s.team == "att"][["sample_idx", "player_id", "xn"]], on=["sample_idx", "player_id"], how="left")
    out["carrier_x"] = carrier.xn.to_numpy(float)
    return out


def _speed(now, prev):
    return np.clip((now - prev) / DT, -VCAP, VCAP)


def extended_features(samples: pd.DataFrame, snap: pd.DataFrame, chunk: int = 500) -> pd.DataFrame:
    """One row per sample (same order as ``samples``) with the SHAPE, LANES, ATTACK and PURE_ATTACK columns."""
    A = {o: _arrays(snap, samples, o) for o in OFFSETS}
    a0, a5, a10 = A[0], A[-5], A[-10]
    n = len(samples)
    hl = samples.pitch_length.to_numpy(float) / 2
    hw = samples.pitch_width.to_numpy(float) / 2
    bx, by = -samples.ball_x.to_numpy(float), -samples.ball_y.to_numpy(float)
    bh = bx + hl
    dx, dy, ax, ay = a0["dx"], a0["dy"], a0["ax"], a0["ay"]
    assert not np.isnan(dx).any() and not np.isnan(ax).any(), "the t0 frame must be complete"
    h, ah = dx + hl[:, None], ax + hl[:, None]
    lab = assign_lines(h)
    m0, m1 = lab == 0, lab == 1
    h0 = np.where(m0, h, 0).sum(1) / m0.sum(1)
    h1 = np.where(m1, h, 0).sum(1) / m1.sum(1)
    hlast = h.min(1)
    carrier = a0["aid"] == samples.player_id.to_numpy()[:, None]
    off = ~carrier                                             # attackers without the ball
    F = {}

    # ---- defensive shape
    cx, cy = dx.mean(1), dy.mean(1)
    F["def_centroid_shift_1s"] = np.hypot(cx - a10["dx"].mean(1), cy - a10["dy"].mean(1))
    F["centroid_signed_dy"] = (cy - by) * np.where(by >= 0, 1.0, -1.0)
    ys = np.sort(np.where(m0, dy, np.nan), axis=1)
    ext = np.concatenate([-hw[:, None], np.where(np.isnan(ys), np.inf, ys), np.full((n, 1), np.inf)], 1)
    k = np.clip((ext <= by[:, None]).sum(1), 1, ext.shape[1] - 1)
    right = np.take_along_axis(ext, k[:, None], 1)[:, 0]
    right = np.where(np.isinf(right), hw, right)
    F["l0_gap_at_ball"] = right - np.take_along_axis(ext, (k - 1)[:, None], 1)[:, 0]

    # ---- passing lanes (defenders including the goalkeeper)
    px = np.concatenate([dx, a0["gx"]], 1)
    py = np.concatenate([dy, a0["gy"]], 1)
    margin = np.full((n, 10), np.nan)
    is_open = np.zeros((n, 10), bool)
    for j in range(10):
        vx, vy = ax[:, j] - bx, ay[:, j] - by
        L = np.hypot(vx, vy) + 1e-9
        ux, uy = vx / L, vy / L
        rx, ry = px - bx[:, None], py - by[:, None]
        s = rx * ux[:, None] + ry * uy[:, None]
        perp = np.abs(rx * uy[:, None] - ry * ux[:, None])
        dend = np.hypot(px - ax[:, [j]], py - ay[:, [j]])
        mm = np.where(s <= 0, np.inf, np.where(s <= L[:, None], perp - R0 - K * s, dend - R0 - K * L[:, None]))
        margin[:, j] = np.nanmin(mm, axis=1)
        t = np.clip(s / L[:, None], 0, 1)
        dseg = np.hypot(rx - t * vx[:, None], ry - t * vy[:, None])
        is_open[:, j] = np.nanmin(dseg, axis=1) > LANE_R
    beyond1 = (ah < h1[:, None]) & off
    mb = np.where(beyond1, np.where(np.isinf(margin), 30.0, margin), -np.inf).max(1)
    F["att_best_margin_beyond_l1"] = np.clip(np.where(np.isneginf(mb), -10.0, mb), -10.0, 30.0)
    F["n_open_lanes_beyond_l1"] = (beyond1 & is_open).sum(1).astype(float)

    # ---- simplified pitch control share between the two deepest lines
    avx, avy = np.nan_to_num(_speed(ax, a5["ax"])), np.nan_to_num(_speed(ay, a5["ay"]))
    dvx, dvy = np.nan_to_num(_speed(dx, a5["dx"])), np.nan_to_num(_speed(dy, a5["dy"]))
    gk_vx = np.nan_to_num(_speed(a0["gx"], a5["gx"]))
    gk_vy = np.nan_to_num(_speed(a0["gy"], a5["gy"]))
    Dvx, Dvy = np.concatenate([dvx, gk_vx], 1), np.concatenate([dvy, gk_vy], 1)
    gx, gy = np.meshgrid(np.arange(-51.5, 52.0, 2.0), np.arange(-33.0, 34.0, 2.0))
    gx, gy = gx.ravel(), gy.ravel()
    share = np.full(n, np.nan)
    kk = np.pi / (np.sqrt(3) * SIGMA)
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)

        def tmin(x, y, vx_, vy_):
            d = np.hypot(gx[None, None, :] - (x[sl] + vx_[sl] * REACTION)[:, :, None],
                         gy[None, None, :] - (y[sl] + vy_[sl] * REACTION)[:, :, None])
            return REACTION + d.min(axis=1) / VMAX

        P = 1 / (1 + np.exp(-np.clip(kk * (tmin(px, py, Dvx, Dvy) - tmin(ax, ay, avx, avy)), -50, 50)))
        gh = gx[None, :] + hl[sl][:, None]
        region = ((gh > h0[sl][:, None]) & (gh < h1[sl][:, None]) & (gy[None, :] > dy[sl].min(1)[:, None] - 5)
                  & (gy[None, :] < dy[sl].max(1)[:, None] + 5))
        share[sl] = (P * region).sum(1) / np.maximum(region.sum(1), 1)
    F["pc_att_share_between_lines"] = share

    # ---- attack
    F["carrier_vel_goal_05"] = -_speed(a0["carrier_x"], a5["carrier_x"])
    F["att_def_centroid_dx"] = ax.mean(1) - cx
    inside = (ay >= dy.min(1)[:, None] - 2) & (ay <= dy.max(1)[:, None] + 2)
    F["n_att_between_lines"] = (off & (ah > hlast[:, None]) & (ah < h1[:, None]) & inside).sum(1).astype(float)
    F["n_runner_zone"] = (off & (ah < hlast[:, None] + RUN_ZONE) & ~np.isnan(a5["ax"])).sum(1).astype(float)
    vgoal = -_speed(ax, a5["ax"])
    valid = off & ~np.isnan(vgoal)
    F["att_mean_vel_goal"] = np.where(valid.any(1), np.where(valid, vgoal, 0).sum(1) / np.maximum(valid.sum(1), 1), np.nan)
    F["att_n_ahead_ball"] = (off & (ah < bh[:, None])).sum(1).astype(float)
    F["att_width"] = ay.max(1) - ay.min(1)
    F["att_centroid_ball_dx"] = ah.mean(1) - bh

    return pd.DataFrame(F)
