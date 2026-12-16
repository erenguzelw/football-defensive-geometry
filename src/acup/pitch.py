"""Pitch figure: what the defensive-shape variables look like in two real possessions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import data as D
from matplotlib.lines import Line2D
from mplsoccer import Pitch

from . import extended as E
from . import linebreak as LB

DEF, ATT, SHIFT, OPEN = "#0072B2", "#D55E00", "#7B3294", "#009E73"


MIN_DETECTED = 0.5  # share of defending outfield players actually seen by the camera in an example frame
MAX_BALL_GAP = 3.0  # metres between the tracked ball and the event's ball location at reception


def ball_gap(row: pd.Series) -> float:
    """Distance between the tracked ball and the event ball location in the reception frame (inf if untracked)."""
    frames, _ = D.tracking(int(row.match_id))
    f = frames[frames.frame == row.t0]
    if f.empty or f.ball_x.isna().all():
        return np.inf
    s = int(np.asarray(D.attack_sign(int(row.match_id), int(row.team_id), int(row.period))))
    return float(np.hypot(s * f.ball_x.iloc[0] - row.ball_x, s * f.ball_y.iloc[0] - row.ball_y))


def _first_clean(d: pd.DataFrame, ascending: bool):
    for idx, _ in d.p.sort_values(ascending=ascending, kind="stable").items():
        if ball_gap(d.loc[idx]) <= MAX_BALL_GAP:
            return idx
    raise ValueError("no possession passes the data-quality checks")


def pick_examples(test: pd.DataFrame, p: np.ndarray) -> list[tuple[str, int]]:
    """Fixed rule, held-out matches only, frames with at least half of the block on camera and a consistent ball track: the highest-scored possession that did lead to an attempt, and the
    lowest-scored possession without one among receptions in the same part of the pitch (ball x within 10 m)."""
    d = test.assign(p=p).dropna(subset=["def_centroid_shift_1s"])
    d = d[d.detected_share >= MIN_DETECTED]  # do not illustrate a block that was mostly extrapolated
    high = _first_clean(d[d.y_main == 1], ascending=False)
    near = d[(d.y_main == 0) & ((d.ball_x - d.ball_x[high]).abs() <= 10)]
    return [("High score, line-break attempted", high), ("Low score, not attempted", _first_clean(near, ascending=True))]


def _scene(ax, snap: pd.DataFrame, row: pd.Series, sample_idx: int, title: str, p: float) -> None:
    pitch = Pitch(pitch_type="skillcorner", pitch_length=row.pitch_length, pitch_width=row.pitch_width,
                  line_color="#999999", linewidth=1)
    pitch.draw(ax=ax)
    s = snap[snap.sample_idx == sample_idx]
    now, before = s[s.offset == 0], s[s.offset == -10]
    d, a = now[(now.team == "def") & ~now.is_gk], now[now.team == "att"]
    bx, by = -row.ball_x, -row.ball_y

    lines = LB.assign_lines((d.xn.to_numpy() + row.pitch_length / 2)[None, :])[0]
    for k, style in ((0, "-"), (1, "--")):
        line = d[lines == k].sort_values("yn")
        ax.plot(line.xn, line.yn, style, color=DEF, lw=1.8, zorder=2)

    # open passing lanes to attackers beyond the second line
    h1 = (d.xn.to_numpy()[lines == 1] + row.pitch_length / 2).mean()
    everyone = now[now.team == "def"][["xn", "yn"]].to_numpy() - [bx, by]
    for _, r in a[(~a.is_gk) & (a.player_id != row.player_id)].iterrows():
        if r.xn + row.pitch_length / 2 >= h1:
            continue
        v = np.array([r.xn - bx, r.yn - by], float)
        t = np.clip(everyone @ v / (v @ v), 0, 1)
        if np.hypot(*(everyone - t[:, None] * v).T).min() > E.LANE_R:
            ax.plot([bx, r.xn], [by, r.yn], color=OPEN, lw=2, zorder=2)

    # movement of the block centre over the last second
    p10 = before[(before.team == "def") & ~before.is_gk]
    ax.annotate("", xy=(d.xn.mean(), d.yn.mean()), xytext=(p10.xn.mean(), p10.yn.mean()),
                arrowprops=dict(arrowstyle="-|>", lw=2.4, color=SHIFT, shrinkA=0, shrinkB=0), zorder=5)

    pitch.scatter(d.xn, d.yn, ax=ax, c=DEF, s=75, zorder=3)
    pitch.scatter(a.xn, a.yn, ax=ax, c=ATT, marker="s", s=60, zorder=3)
    pitch.scatter([bx], [by], ax=ax, c="black", marker="*", s=130, zorder=4)
    ax.set_title(f"{title}: score {100 * p:.0f}\nline height {row.line_height:.0f} m · gap between lines {row.line_gap:.0f} m · "
                 f"gap at ball {row.l0_gap_at_ball:.0f} m", fontsize=10)


def example_figure(plt, snap: pd.DataFrame, test: pd.DataFrame, p: np.ndarray):
    """Two scenes side by side. ``test`` keeps the row index of the full table (= ``snap.sample_idx``)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    prob = pd.Series(p, index=test.index)
    for ax, (title, idx) in zip(axes, pick_examples(test, p)):
        _scene(ax, snap, test.loc[idx], idx, title, prob[idx])
    handles = [Line2D([], [], marker="o", ls="", color=DEF, label="defenders (solid: last line, dashed: next)"),
               Line2D([], [], marker="s", ls="", color=ATT, label="attackers"),
               Line2D([], [], marker="*", ls="", color="black", ms=11, label="ball"),
               Line2D([], [], color=OPEN, lw=2, label="open lane behind the second line"),
               Line2D([], [], color=SHIFT, lw=2.4, label="block centre, last 1 s")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle("Defending team protects the left goal · moment of reception · score out of 100 ranks moments (not a probability)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    return fig
