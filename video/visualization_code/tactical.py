"""Tactical drawing system shared by the slide graphics and the video animations.

Canvas = one 16:9 slide (13.333 x 7.5 in). At 144 dpi this is exactly 1920 x 1080, and one matplotlib point equals one
PowerPoint point, so a pitch exported for a slide and a video frame of the same scene line up.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

# ------------------------------------------------------------------ design system
BG, BG2 = "#07111F", "#101E30"
TEXT, TEXT2, MUTED = "#F4F7FA", "#A4B4C8", "#5D6F86"
DEF, ATT = "#45C6FF", "#FF755E"
LANE, GEOM, MOVE = "#4ADE80", "#FBBF24", "#B69CFF"
PITCH_LINE, PITCH_FILL = "#26384F", "#0B1829"
HEAD, BODY, MONO = "Bahnschrift", "Segoe UI", "Consolas"

SLIDE_W, SLIDE_H, DPI = 40 / 3, 7.5, 144   # 13.333 x 7.5 in = 1920 x 1080 px at 144 dpi
# pitch panel position on the slide (inches, from top-left) - identical on slides and video frames
PANEL = dict(x=4.35, y=0.95, w=8.55)
PAD = 2.0   # metres left/right of the pitch inside the panel
PADY = 5.0  # metres above/below (room for the direction arrow and the lane caption)

plt.rcParams.update({"font.family": BODY, "text.color": TEXT, "savefig.facecolor": BG})


def panel_height(L: float, W: float) -> float:
    return PANEL["w"] * (W + 2 * PADY) / (L + 2 * PAD)


def new_slide_canvas():
    fig = plt.figure(figsize=(SLIDE_W, SLIDE_H), dpi=DPI, facecolor=BG)
    return fig


def pitch_axes(fig, L: float, W: float, x=None, y=None, w=None):
    x, y, w = x if x is not None else PANEL["x"], y if y is not None else PANEL["y"], w or PANEL["w"]
    h = w * (W + 2 * PADY) / (L + 2 * PAD)
    ax = fig.add_axes([x / SLIDE_W, 1 - (y + h) / SLIDE_H, w / SLIDE_W, h / SLIDE_H])
    draw_pitch(ax, L, W)
    return ax


def draw_pitch(ax, L: float, W: float):
    pitch = Pitch(pitch_type="skillcorner", pitch_length=L, pitch_width=W, pitch_color=PITCH_FILL,
                  line_color=PITCH_LINE, linewidth=1.4, goal_type="box", goal_alpha=1, pad_left=PAD,
                  pad_right=PAD, pad_top=PADY, pad_bottom=PADY, line_zorder=1)
    pitch.draw(ax=ax)
    ax.set_facecolor(BG)
    ax.set_xlim(-L / 2 - PAD, L / 2 + PAD)
    ax.set_ylim(-W / 2 - PADY, W / 2 + PADY)
    return pitch


def _halo(lw=3, color=BG):
    return [pe.withStroke(linewidth=lw, foreground=color)]


# ------------------------------------------------------------------ layers (each returns nothing; alpha in [0, 1])
def players(ax, sc, frame: int, alpha=1.0, trail_frames=0, highlight=None):
    """All players at ``frame``. Hollow = position estimated by SkillCorner (player outside the camera view)."""
    f = sc.players[sc.players.frame == frame]
    if trail_frames:
        for pid, g in sc.players[(sc.players.frame <= frame) & (sc.players.frame >= frame - trail_frames)].groupby("player_id"):
            g = g.sort_values("frame")
            col = DEF if g.team.iloc[0] == "def" else ATT
            ax.plot(g.X, g.Y, color=col, lw=1.6, alpha=0.28 * alpha, solid_capstyle="round", zorder=3)
    for team, col in (("def", DEF), ("att", ATT)):
        t = f[f.team == team]
        for det in (True, False):
            u = t[t.detected == det]
            if len(u):
                ax.scatter(u.X, u.Y, s=150, marker="o", zorder=5, alpha=alpha,
                           facecolor=col if det else BG, edgecolor=col if not det else BG, linewidth=2.2 if not det else 1.2)
    c = f[f.player_id == sc.carrier_id]
    if highlight is not None and len(c):
        ax.scatter(c.X, c.Y, s=520, facecolor="none", edgecolor=TEXT, linewidth=2.2, zorder=6, alpha=highlight)


def ball(ax, sc, frame=None, at_event=False, alpha=1.0, path_from=None):
    if at_event:
        bx, by = sc.ball_event
    else:
        b = sc.ball[sc.ball.frame == frame]
        if not len(b):
            return
        bx, by = float(b.X.iloc[0]), float(b.Y.iloc[0])
    if path_from is not None:
        path = sc.ball[(sc.ball.frame >= path_from) & (sc.ball.frame <= frame)]
        ax.plot(path.X, path.Y, color=TEXT, lw=2, alpha=0.7 * alpha, ls=(0, (2, 2)), zorder=6)
    ax.scatter([bx], [by], s=70, color=TEXT, edgecolor=BG, linewidth=1.5, zorder=7, alpha=alpha)


def defensive_lines(ax, sc, alpha=1.0):
    f = sc.players[(sc.players.frame == sc.t0) & (sc.players.team == "def") & ~sc.players.is_gk]
    lab = f.player_id.astype(int).map(sc.geometry["lines"])
    for k, style in ((0, "-"), (1, (0, (5, 3)))):
        ln = f[lab == k].sort_values("Y")
        ax.plot(ln.X, ln.Y, ls=style, color=DEF, lw=2.4, alpha=0.9 * alpha, zorder=4)


def label(ax, x, y, text, color=TEXT, size=13, ha="left", va="center", alpha=1.0, weight="normal", font=HEAD):
    ax.text(x, y, text, color=color, fontsize=size, ha=ha, va=va, alpha=alpha, fontweight=weight, fontfamily=font,
            zorder=9, path_effects=_halo(4))


def bracket(ax, x0, x1, y, text, color=GEOM, alpha=1.0, size=14, text_side=1):
    ax.annotate("", xy=(x0, y), xytext=(x1, y), zorder=8,
                arrowprops=dict(arrowstyle="<|-|>", color=color, lw=2.2, alpha=alpha, shrinkA=0, shrinkB=0,
                                mutation_scale=14))
    for xx in (x0, x1):
        ax.plot([xx, xx], [y - 1.2, y + 1.2], color=color, lw=2.2, alpha=alpha, zorder=8)
    label(ax, (x0 + x1) / 2, y + 2.4 * text_side, text, color=color, size=size, ha="center", alpha=alpha)


def line_height(ax, sc, alpha=1.0):
    g = sc.geometry
    goal = sc.L / 2
    ax.plot([g["line_x"]] * 2, [-sc.W / 2, sc.W / 2], color=GEOM, lw=1.4, ls=(0, (2, 3)), alpha=0.8 * alpha, zorder=2)
    bracket(ax, g["line_x"], goal, -sc.W / 2 + 3.0, f"{g['line_height']:.0f} m to goal", alpha=alpha, text_side=1)


def line_gap(ax, sc, alpha=1.0):
    g = sc.geometry
    bracket(ax, g["line1_x"], g["line0_x"], sc.W / 2 - 3.0, f"{g['line_gap']:.0f} m between lines", alpha=alpha,
            text_side=-1)


def open_lanes(ax, sc, alpha=1.0, with_label=True):
    bx, by = sc.ball_event
    for x, y, _ in sc.geometry["open_lanes"]:
        ax.plot([bx, x], [by, y], color=LANE, lw=2.6, alpha=0.9 * alpha, zorder=4, solid_capstyle="round")
    if with_label:
        n = len(sc.geometry["open_lanes"])
        txt = f"{n} open passing lane{'s' if n != 1 else ''} behind the second line" if n else "No open lane behind the second line"
        label(ax, -sc.L / 2 + 1.5, -sc.W / 2 - 2.6, txt, color=LANE, size=14, alpha=alpha)


def block_shift(ax, sc, alpha=1.0):
    g = sc.geometry
    (x0, y0), (x1, y1) = g["centroid_before"], g["centroid_now"]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=8,
                arrowprops=dict(arrowstyle="-|>", color=MOVE, lw=3, alpha=alpha, mutation_scale=22, shrinkA=0, shrinkB=0))
    ax.scatter([x1], [y1], s=60, marker="P", color=MOVE, alpha=alpha, zorder=8)


def attack_direction(ax, sc, alpha=1.0):
    y = sc.W / 2 + 2.6
    ax.annotate("", xy=(-sc.L / 2 + 16, y), xytext=(-sc.L / 2 + 1, y),
                arrowprops=dict(arrowstyle="-|>", color=ATT, lw=2, mutation_scale=14, alpha=alpha), zorder=9)
    label(ax, -sc.L / 2 + 17.5, y, "attack", color=ATT, size=12, alpha=alpha, weight="regular", font=BODY)


def receiver_and_pass(ax, sc, frame, alpha=1.0):
    """Outcome layer: what happened after the reception. Never available to the model.
    Ball path from the moment of the pass (event frame_end) to ``frame``; the targeted player ringed."""
    ball(ax, sc, frame=frame, path_from=sc.frame_end, alpha=alpha)
    if sc.target_id is not None:
        r = sc.players[(sc.players.frame == frame) & (sc.players.player_id == sc.target_id)]
        if len(r):
            ax.scatter(r.X, r.Y, s=520, facecolor="none", edgecolor=ATT, linewidth=2.2, ls="--", zorder=6, alpha=alpha)


# ------------------------------------------------------------------ composition helpers
LAYER_ORDER = ["carrier", "lines", "height", "gap", "lanes", "shift"]


def scene_axes(ax, sc, layers: dict, frame=None, trail=0, outcome_frame=None):
    """Draw one state of a scene. ``layers`` maps layer name -> alpha (0..1)."""
    frame = sc.t0 if frame is None else frame
    attack_direction(ax, sc)
    if layers.get("lanes"):
        open_lanes(ax, sc, layers["lanes"])
    if layers.get("lines"):
        defensive_lines(ax, sc, layers["lines"])
    players(ax, sc, frame if outcome_frame is None else outcome_frame, trail_frames=trail,
            highlight=layers.get("carrier") if outcome_frame is None else None)
    if outcome_frame is not None:
        receiver_and_pass(ax, sc, outcome_frame)
    else:
        ball(ax, sc, at_event=frame == sc.t0, frame=frame)
    if layers.get("height"):
        line_height(ax, sc, layers["height"])
    if layers.get("gap"):
        line_gap(ax, sc, layers["gap"])
    if layers.get("shift"):
        block_shift(ax, sc, layers["shift"])
    if layers.get("carrier") and frame == sc.t0:
        c = sc.players[(sc.players.frame == frame) & (sc.players.player_id == sc.carrier_id)]
        if len(c):
            label(ax, float(c.X.iloc[0]), float(c.Y.iloc[0]) - 3.4, "ball received", size=13,
                  alpha=layers["carrier"], ha="center")


def pitch_png(sc, path, layers: dict, frame=None, outcome_frame=None, scale=2):
    """Pitch panel only (transparent background) for placing on a slide at PANEL."""
    h = panel_height(sc.L, sc.W)
    fig = plt.figure(figsize=(PANEL["w"], h), dpi=DPI * scale)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_pitch(ax, sc.L, sc.W)
    ax.set_facecolor("none")
    scene_axes(ax, sc, layers, frame=frame, outcome_frame=outcome_frame)
    fig.savefig(path, transparent=True)
    plt.close(fig)
    return h
