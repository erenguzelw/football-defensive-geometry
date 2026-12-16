"""README / video figures for the line-break analysis (reads only ``outputs/`` + raw tracking).

Coordinate conventions used here (all verified against match.json / data.py, see ``build_scene``):
* Plot frame = *event frame*: the team in possession attacks left -> right (+x), y up, metres, origin = pitch
  centre. In this frame the defending team's own goal is at x = +L/2.
* Defending-frame coordinates used by ``linebreak`` (defender attacks +x, own goal at -L/2) are converted with
  ``(x, y)_event = (-xn, -yn)``.  Pitch size (L, W) always comes from match.json via ``samples.pitch_*``.
* All numbers drawn are read from ``outputs/`` or recomputed with ``acup.linebreak`` / ``acup.model``; nothing is
  typed in by hand.  Effects are model-implied sensitivities (not causal).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from mplsoccer import Pitch

from . import data as D
from . import linebreak as LB
from . import model as M
from . import viz

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
FIG = ROOT / "figures"

BLUE, ORANGE = viz.CAT[0], viz.CAT[1]
ATT_FILL, ATT_EDGE = viz.NEUTRAL, "#6f6e69"
DIR_TEXT = {"ileri_x": "steps up {m:.0f} m", "geri_x": "drops {m:.0f} m deeper",
            "topa_dogru_y": "slides {m:.0f} m toward ball side", "topdan_uzak_y": "slides {m:.0f} m away from ball side"}
ROLE_NAME = {0: "Last line", 1: "Middle line", 2: "Front line"}


# ----------------------------------------------------------------------------- io / saving
def load_outputs() -> dict:
    best = pd.read_parquet(OUT / "counterfactual_best.parquet")
    samples = pd.read_parquet(OUT / "samples.parquet")
    oof = pd.read_parquet(OUT / "oof_predictions.parquet")
    return {
        "samples": samples, "best": best, "oof": oof,
        "metrics": json.loads((OUT / "metrics.json").read_text(encoding="utf-8")),
        "cal": pd.read_csv(OUT / "calibration.csv"), "coef": pd.read_csv(OUT / "coefficients.csv"),
        "scenes": pd.read_csv(OUT / "scene_candidates.csv"),
        "refit_raw": json.loads((OUT / "robustness.json").read_text(encoding="utf-8"))["best_shift_refit_bootstrap"],
        "refit_corrected": json.loads((OUT / "robustness_corrected.json").read_text(encoding="utf-8")),
    }


def save(fig, stem: Path, dpi: int = 200) -> list[Path]:
    """PNG (200 dpi) + SVG next to each other."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        p = stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
        paths.append(p)
    plt.close(fig)
    return paths


def setup() -> None:
    viz.setup()
    mpl.rcParams.update({"font.size": 10, "axes.titlesize": 11, "legend.fontsize": 9, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "axes.labelsize": 10, "svg.fonttype": "none", "axes.grid": False})


# ----------------------------------------------------------------------------- scene construction
_MODEL_CACHE: dict = {}


def fold_model(o: dict, fold: int):
    """Re-creates the out-of-fold M1 model of ``fold`` (same C as in metrics.json, same training rows).

    The fold models are not saved; refitting with the stored C on the training folds is
    deterministic (lbfgs) and verified in ``build_scene`` by matching the stored OOF risk to < 1e-6.
    """
    if fold not in _MODEL_CACHE:
        s, oof = o["samples"], o["oof"]
        C = o["metrics"]["cv"]["group_kfold"]["C_M1"][fold]
        tr = (oof.fold_groupkfold != fold).to_numpy()
        m = M.build_pipeline("M1", C)
        m.fit(s.loc[tr, LB.ALL_FEATURES], s.loc[tr, "y_main"].to_numpy())
        _MODEL_CACHE[fold] = m
    return _MODEL_CACHE[fold]


def build_scene(o: dict, match_id: int, event_id: str) -> dict:
    """Everything needed to draw one scene, in the event frame (attacker left -> right)."""
    s = o["samples"]
    key = (s.match_id == match_id) & (s.event_id == event_id)
    assert key.sum() == 1
    i = int(np.flatnonzero(key)[0])
    row = s.iloc[i]
    assert (o["oof"].match_id.iat[i], o["oof"].event_id.iat[i]) == (match_id, event_id)  # row-aligned files
    fold = int(o["oof"].fold_groupkfold.iat[i])
    sc = LB.counterfactual_scene(fold_model(o, fold), s, match_id, event_id)
    assert abs(sc["base_risk"] - o["oof"].p_M1_groupkfold.iat[i]) < 1e-6, "refit fold model != stored OOF risk"
    b = sc["best"]
    L, W = sc["pitch"]
    meta = D.match_meta(match_id)
    assert (L, W) == (float(meta["pitch_length"]), float(meta["pitch_width"]))

    pl = sc["players"].copy()
    after = b["players_after"].set_index("player_id").loc[pl.player_id]
    bx, by = sc["ball"]
    geo = lambda xn, yn: LB.geometry_features(xn[None, :], yn[None, :], np.array([bx]), np.array([by]), np.array([L / 2]),
                                                   lines=pl.line.to_numpy()[None, :])
    g0, g1 = geo(pl.xn.to_numpy(), pl.yn.to_numpy()), geo(after.xn.to_numpy(), after.yn.to_numpy())
    lines_after = pl.line.to_numpy()  # line membership is held fixed at t0
    # consistency with the batch result stored in outputs/
    bb = o["best"][(o["best"].match_id == match_id) & (o["best"].event_id == event_id)].iloc[0]
    assert abs(g1.line_gap.iat[0] - g0.line_gap.iat[0] - bb.d_line_gap) < 1e-6
    assert abs(b["delta"] - bb.best_delta) < 1e-9 and abs(g1.line_height.iat[0] - g0.line_height.iat[0]) < 1e-9

    # raw tracking: attackers, defending GK, ball (tracking frame -> event frame via attack_sign)
    frames, trk = D.tracking(match_id)
    t0 = int(row.t0)
    f = trk[trk.frame == t0]
    s_att = float(D.attack_sign(match_id, int(row.team_id), int(row.period)))
    s_def = float(D.attack_sign(match_id, int(row.def_team_id), int(row.period)))
    assert s_att == -s_def
    att = f[f.team_id == row.team_id].copy()
    att["x"], att["y"] = att.x * s_att, att.y * s_att
    gk = f[(f.team_id == row.def_team_id) & (f.role == "GK")].copy()
    gk["x"], gk["y"] = gk.x * s_att, gk.y * s_att
    fr = frames[frames.frame == t0].iloc[0]
    # ---- cross-check: event x_start/y_start vs raw tracking (ball + carrier), defenders vs tracking
    carrier = att[att.player_id == row.player_id].iloc[0]
    d_raw = f[f.team_id == row.def_team_id].set_index("player_id").loc[pl.player_id]
    check = {
        "match_id": match_id, "event_id": event_id, "pitch_L_W": [L, W],
        "attack_sign_tracking": s_att, "event_xy_start": [float(row.ball_x), float(row.ball_y)],
        "tracking_ball_xy_in_event_frame": [float(fr.ball_x * s_att), float(fr.ball_y * s_att)],
        "tracking_carrier_xy_in_event_frame": [float(carrier.x), float(carrier.y)],
        "carrier_minus_event_m": float(np.hypot(carrier.x - row.ball_x, carrier.y - row.ball_y)),
        "ball_minus_event_m": float(np.hypot(fr.ball_x * s_att - row.ball_x, fr.ball_y * s_att - row.ball_y)),
        "defenders_max_abs_diff_m": float(np.abs(np.c_[-pl.xn.to_numpy() - d_raw.x.to_numpy() * s_att,
                                                       -pl.yn.to_numpy() - d_raw.y.to_numpy() * s_att]).max()),
        "wrong_sign_ball_diff_m": float(np.hypot(-fr.ball_x * s_att - row.ball_x, -fr.ball_y * s_att - row.ball_y)),
    }
    assert check["carrier_minus_event_m"] < 1.0 and check["defenders_max_abs_diff_m"] < 1e-3, check

    d = pd.DataFrame({"player_id": pl.player_id, "role": pl.role, "x": -pl.xn, "y": -pl.yn, "line": pl.line,
                      "det": pl.is_detected.to_numpy(), "x_after": -after.xn.to_numpy(), "y_after": -after.yn.to_numpy(),
                      "line_after": lines_after})
    return {"row": row, "L": L, "W": W, "def": d, "att": att, "gk": gk, "ball": (float(row.ball_x), float(row.ball_y)),
            "moved_id": b["player_id"], "moved_role": d.loc[d.player_id == b["player_id"], "role"].iat[0], "direction": b["direction"], "risk_before": sc["base_risk"],
            "risk_after": b["risk_after"], "gap_before": float(g0.line_gap.iat[0]), "gap_after": float(g1.line_gap.iat[0]),
            "check": check}


# ----------------------------------------------------------------------------- scene drawing
def _line_mean_x(d: pd.DataFrame, L: float, col_x: str, col_line: str, ln: int) -> float:
    return float(d.loc[d[col_line] == ln, col_x].mean())


def draw_scene(ax, sc: dict, compact: bool = False, xlim: tuple | None = None) -> None:
    L, W = sc["L"], sc["W"]
    pitch = Pitch(pitch_type="skillcorner", pitch_length=L, pitch_width=W, pitch_color=viz.SURFACE,
                  line_color="#a9a8a2", linewidth=1.0, goal_type="box", line_zorder=1)
    pitch.draw(ax=ax)
    ax.set_xlim(*(xlim or (-L / 2 - 1.5, L / 2 + 1.5)))
    ax.set_ylim(-W / 2 - 1.5, W / 2 + 1.5)
    d, att, gk = sc["def"], sc["att"], sc["gk"]
    mv = d.player_id == sc["moved_id"]
    ms = 34 if compact else 78           # marker area
    lw = 1.0 if compact else 1.6

    # thin line polylines (after state; solid) + before state of the moved line (dashed grey)
    for ln in (0, 1, 2):
        g = d[d.line_after == ln].sort_values("y_after")
        ax.plot(g.x_after, g.y_after, color=BLUE, lw=0.9 if not compact else 0.6, alpha=0.55, zorder=2)
        g0 = d[d.line == ln].sort_values("y")
        if mv[d.line == ln].any():     # the line the moved player belonged to before the shift
            ax.plot(g0.x, g0.y, color="#7c7b76", lw=0.9 if not compact else 0.6, ls=(0, (3, 2)), alpha=0.8, zorder=2)

    # attackers (neutral) and defending GK (faded)
    for _, r in att.iterrows():
        ax.scatter(r.x, r.y, s=ms, facecolor=ATT_FILL if r.is_detected else "none", edgecolor=ATT_EDGE, lw=lw, zorder=3)
    for _, r in gk.iterrows():
        ax.scatter(r.x, r.y, s=ms, facecolor=BLUE if r.is_detected else "none", edgecolor=BLUE, lw=lw, alpha=0.3, zorder=3)
    # defenders: unmoved
    for _, r in d[~mv].iterrows():
        ax.scatter(r.x, r.y, s=ms, facecolor=BLUE if r.det else "none", edgecolor=BLUE, lw=lw, zorder=4)
    # moved defender: before (dashed ghost) -> after (orange)
    m = d[mv].iloc[0]
    ax.scatter(m.x, m.y, s=ms, facecolor="none", edgecolor=ORANGE, lw=lw, ls="--", zorder=4)
    ax.scatter(m.x_after, m.y_after, s=ms, facecolor=ORANGE if m.det else "none", edgecolor=ORANGE, lw=lw + 0.4, zorder=6)
    ax.annotate("", xy=(m.x_after, m.y_after), xytext=(m.x, m.y), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2 if not compact else 1.4, shrinkA=4.5 if not compact else 2,
                                shrinkB=4.5 if not compact else 2, mutation_scale=11 if not compact else 9))
    # ball
    bx, by = sc["ball"]
    ax.scatter(bx, by, s=ms * 0.35, color="black", edgecolor="white", lw=0.8, zorder=7)

    # line gap measure (mean x of last vs middle line), before = grey dashed, after = dark solid
    xl0b, xl1b = _line_mean_x(d, L, "x", "line", 0), _line_mean_x(d, L, "x", "line", 1)
    xl0a, xl1a = _line_mean_x(d, L, "x_after", "line_after", 0), _line_mean_x(d, L, "x_after", "line_after", 1)
    if not compact:
        ytop = W / 2 - 2.0                      # measure sits in the empty top strip of the pitch
        y_b, y_a = ytop, ytop - 2.6
        for xx, c in ((xl0b, "#7c7b76"), (xl1b, "#7c7b76"), (xl0a, viz.TEXT), (xl1a, viz.TEXT)):
            ax.plot([xx, xx], [y_a - 1.0, y_b + 1.0], color=c, lw=0.7, ls=":", zorder=1)
        ax.annotate("", xy=(xl1b, y_b), xytext=(xl0b, y_b), arrowprops=dict(arrowstyle="<->", color="#7c7b76", lw=1.3), zorder=5)
        ax.annotate("", xy=(xl1a, y_a), xytext=(xl0a, y_a), arrowprops=dict(arrowstyle="<->", color=viz.TEXT, lw=1.7), zorder=5)
        ax.text(max(xl0a, xl0b) + 1.8, (y_a + y_b) / 2, f"line gap {sc['gap_before']:.1f} → {sc['gap_after']:.1f} m",
                ha="left", va="center", fontsize=10, color=viz.TEXT, fontweight="bold", zorder=8)
        for ln, nm in ROLE_NAME.items():
            g = d[d.line_after == ln]
            ax.text(g.x_after.mean(), W / 2 + 0.5, nm.replace(" ", "\n"), ha="center", va="bottom", fontsize=9, color="#3d3c39",
                    zorder=8, linespacing=0.95)
        txt = DIR_TEXT[sc["direction"]].format(m=3.0)
        lc = f"\n(re-assigned: {ROLE_NAME[int(m.line)].lower()} → {ROLE_NAME[int(m.line_after)].lower()})" if m.line != m.line_after else ""
        off = 4.2 if m.y_after >= 0 else -4.2
        ax.text(m.x_after, m.y_after + off, f"{m.role} {txt}{lc}", ha="center", va="center", fontsize=9.5, color="#a8420f",
                fontweight="bold", zorder=8, linespacing=1.05)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def scene_title(sc: dict) -> str:
    rb, ra = sc["risk_before"] * 100, sc["risk_after"] * 100
    return f"Model-estimated chance of a last-two-line break attempt: {rb:.1f}% → {ra:.1f}% ({ra - rb:+.1f} pp)"


def legend_handles() -> list:
    k = dict(marker="o", ls="", markersize=8)
    return [Line2D([], [], color=BLUE, mfc=BLUE, label="Defender (tracked)", **k),
            Line2D([], [], color=BLUE, mfc="none", label="Defender / attacker, extrapolated (hollow)", **k),
            Line2D([], [], color=ORANGE, mfc=ORANGE, label="Defender moved (dashed ring = before)", **k),
            Line2D([], [], color=ATT_EDGE, mfc=ATT_FILL, label="Attacker", **k),
            Line2D([], [], color=BLUE, mfc=BLUE, alpha=0.3, label="Defending GK", **k),
            Line2D([], [], color="black", mfc="black", markersize=5, marker="o", ls="", label="Ball"),
            Line2D([], [], color=BLUE, lw=0.9, alpha=0.55, label="Defensive line (after)"),
            Line2D([], [], color="#7c7b76", lw=0.9, ls=(0, (3, 2)), label="Moved line (before)")]


def figure_scene(sc: dict, xlim: tuple | None = None):
    """Figure 1: single panel, before and after overlaid (see make_figures.py for the rationale)."""
    L, W = sc["L"], sc["W"]
    fig = plt.figure(figsize=(9, 6.9))
    ax = fig.add_axes([0.01, 0.17, 0.98, 0.72])
    draw_scene(ax, sc, xlim=xlim)
    fig.text(0.012, 0.965, scene_title(sc), fontsize=12.5, fontweight="bold", color=viz.TEXT, va="center")
    r = sc["row"]
    fig.text(0.012, 0.925, f"A-League 2024/25, match {int(r.match_id)}, {r.time_start} (period {int(r.period)}), "
             f"{r.phase_type.replace('_', ' ')}; frame of ball receipt (t0). Best single ±3 m shift (last line and line membership fixed).",
             fontsize=9, color=viz.TEXT_2, va="center")
    # attack direction arrow (below the pitch)
    fig.add_artist(mpl.patches.FancyArrowPatch((0.30, 0.150), (0.70, 0.150), transform=fig.transFigure, arrowstyle="-|>",
                                               mutation_scale=16, color=viz.TEXT, lw=1.6))
    fig.text(0.50, 0.128, "Attacking team plays left → right (defending team's goal on the right)", ha="center", va="top",
             fontsize=9.5, color=viz.TEXT)
    fig.legend(handles=legend_handles(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005), fontsize=9,
               columnspacing=1.2, handletextpad=0.3)
    return fig


def figure_contact_sheet(scenes: list[dict], labels: list[str]):
    fig, axes = plt.subplots(3, 2, figsize=(14, 14.5))
    for ax, sc, lb in zip(axes.ravel(), scenes, labels):
        draw_scene(ax, sc, compact=True)
        ax.set_title(f"{lb}  |  {scene_title(sc).split(': ')[1]}\n{sc['moved_role']} {DIR_TEXT[sc['direction']].format(m=3.0)}; "
                     f"gap {sc['gap_before']:.1f}→{sc['gap_after']:.1f} m; extrapolated: "
                     f"{int((~sc['def'].det).sum())} def / {int((~sc['att'].is_detected).sum())} att", fontsize=9.5, loc="left")
    for ax in axes.ravel()[len(scenes):]:
        ax.axis("off")
    axes.ravel()[-1].legend(handles=legend_handles(), loc="center", fontsize=10, frameon=False)
    fig.suptitle("Scene candidates (contact sheet, not for README): attacking team plays left → right", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- figure 2 (evidence composite)
THIRDS = ["defensive_third", "middle_third", "attacking_third"]
CHANNELS = ["wide_left", "half_space_left", "center", "half_space_right", "wide_right"]   # +y (top) -> -y (bottom)
CH_LABEL = {"wide_left": "Wide left", "half_space_left": "Half-space L", "center": "Centre",
            "half_space_right": "Half-space R", "wide_right": "Wide right"}
TH_LABEL = {"defensive_third": "Own third", "middle_third": "Middle third", "attacking_third": "Final third"}
N_FADE = 150


def zone_table(o: dict) -> pd.DataFrame:
    d = o["samples"][LB.KEY + ["third_start", "channel_start"]].merge(o["best"][LB.KEY + ["best_delta", "base_risk"]], on=LB.KEY)
    g = d.groupby(["third_start", "channel_start"]).agg(n=("best_delta", "size"), effect=("best_delta", "mean"),
                                                         base=("base_risk", "mean")).reset_index()
    return g


def _mn(v: float, nd: int = 1) -> str:
    """Signed number with a true minus sign."""
    return f"{v:+.{nd}f}".replace("-", "\u2212")


def decile_table(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """Ten equal-count deciles of the prediction: n, observed rate, mean prediction, binomial SE."""
    d = pd.DataFrame({"y": y, "p": p})
    d["dec"] = pd.qcut(d.p.rank(method="first"), 10, labels=False) + 1
    g = d.groupby("dec").agg(n=("y", "size"), obs=("y", "mean"), pred=("p", "mean"))
    g["se"] = np.sqrt(g.obs * (1 - g.obs) / g.n)
    return g


def lift_ratio_ci(y, p1, p0, groups, B: int = 2000, seed: int = 42) -> dict:
    """Top / bottom decile observed-rate ratio; match-level cluster bootstrap (deciles recomputed in every draw)."""
    ratio = lambda yy, pp: (lambda g: g.obs.iloc[-1] / g.obs.iloc[0])(decile_table(yy, pp))  # noqa: E731
    ug = np.unique(groups)
    idx = [np.flatnonzero(groups == m) for m in ug]
    rng = np.random.default_rng(seed)
    out = {}
    draws = {"M1": [], "M0": []}
    for _ in range(B):
        t = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
        draws["M1"].append(ratio(y[t], p1[t])); draws["M0"].append(ratio(y[t], p0[t]))
    for k, p in (("M1", p1), ("M0", p0)):
        out[k] = {"point": float(ratio(y, p)), "lo": float(np.percentile(draws[k], 2.5)), "hi": float(np.percentile(draws[k], 97.5))}
    return out


def figure_evidence(o: dict):
    m = o["metrics"]
    fig = plt.figure(figsize=(9.4, 6.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1.0], height_ratios=[1, 1], left=0.035, right=0.985, top=0.775,
                          bottom=0.085, wspace=0.62, hspace=0.75)
    # ---- (a) lift: observed attempt rate by predicted-risk decile (out-of-fold)
    ax = fig.add_subplot(gs[:, 0])
    oof = o["oof"]
    y = oof.y_main.to_numpy()
    g1, g0 = decile_table(y, oof.p_M1_groupkfold.to_numpy()), decile_table(y, oof.p_M0_groupkfold.to_numpy())
    lift = lift_ratio_ci(y, oof.p_M1_groupkfold.to_numpy(), oof.p_M0_groupkfold.to_numpy(), oof.match_id.to_numpy())
    x = np.arange(1, 11)
    ax.bar(x, g1.obs * 100, width=0.64, color=BLUE, zorder=2, label="Context + geometry")
    ax.errorbar(x, g1.obs * 100, yerr=196 * g1.se, fmt="none", ecolor=viz.TEXT, elinewidth=0.8, capsize=2, zorder=3)
    ax.plot(x, g0.obs * 100, color="#7c7b76", marker="o", mfc=viz.NEUTRAL, ms=6, lw=1.3, zorder=4, label="Context only")
    base = y.mean() * 100
    ax.axhline(base, color="#7c7b76", ls=(0, (4, 3)), lw=0.9, zorder=1)
    ax.text(0.45, base + 0.5, f"All possessions {base:.1f}%", color=viz.TEXT_2, fontsize=8.5, va="bottom")
    for d in (1, 10):
        v = g1.obs.loc[d] * 100
        ax.text(d, v + 196 * g1.se.loc[d] + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    r1, r0 = lift["M1"], lift["M0"]
    ax.annotate(f"Top vs bottom decile\n{r1['point']:.1f}\u00d7 [{r1['lo']:.1f}, {r1['hi']:.1f}]\ncontext only {r0['point']:.1f}\u00d7",
                xy=(9.62, g1.obs.loc[10] * 100 - 1.0), xytext=(4.6, 23.0), fontsize=10, fontweight="bold", color=BLUE,
                ha="center", va="center", linespacing=1.25,
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.3, connectionstyle="arc3,rad=-0.25"))
    ax.set_xticks(x); ax.set_xlim(0.4, 10.6); ax.set_ylim(0, 33)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Predicted-risk decile, out-of-fold (1 = lowest, 10 = highest)")
    ax.set_ylabel("Observed line-break attempt rate")
    ax.grid(axis="y", color=viz.GRID, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_title("(a) Riskiest-ranked possessions see\nfar more line-break attempts", fontsize=10.5, loc="left", pad=10)
    ax.text(0.0, -0.13, "Bars: 95% binomial interval. Ratio: 95% match-cluster bootstrap.",
            transform=ax.transAxes, fontsize=9, color=viz.TEXT_2, va="top")

    # ---- (b) AUC M0 vs M1
    axb = fig.add_subplot(gs[0, 1])
    rows = [("Match-grouped\n5-fold CV", m["cv"]["group_kfold"]["bootstrap"]["auc"]),
            ("Leave-one-\nteam-out", m["cv"]["leave_team_out"]["bootstrap"]["auc"])]
    for i, (lab, a) in enumerate(rows):
        y0 = 1 - i
        for off, key, c, nm in ((0.17, "M0", viz.NEUTRAL, "Context only"), (-0.17, "M1", BLUE, "Context + geometry")):
            p = a[key]
            axb.errorbar(p["point"], y0 + off, xerr=[[p["point"] - p["lo"]], [p["hi"] - p["point"]]], fmt="o",
                         color=c if key == "M1" else "#7c7b76", mfc=c, ms=7, capsize=3, lw=1.6, label=nm if i == 0 else None)
        dlt = a["delta_M1_minus_M0"]
        axb.text(0.7, y0, f"\u0394AUC {_mn(dlt['point'], 3)}\n[{_mn(dlt['lo'], 3)}, {_mn(dlt['hi'], 3)}]", fontsize=9, va="center", ha="left")
    axb.set_yticks([1, 0], [r[0] for r in rows]); axb.set_ylim(-0.6, 1.6)
    axb.set_xlim(0.56, 0.80); axb.set_xticks([0.58, 0.62, 0.66])
    axb.set_xlabel("Out-of-fold ROC-AUC\n(95% match-cluster CI)")
    axb.grid(axis="x", color=viz.GRID, lw=0.6); axb.spines["left"].set_visible(False); axb.tick_params(axis="y", length=0, labelsize=9.5)
    axb.legend(loc="lower left", bbox_to_anchor=(-0.62, 1.0), ncol=2, fontsize=9, handletextpad=0.2, columnspacing=1.0, borderaxespad=0.1)
    axb.set_title("(b) Geometry adds signal beyond context", fontsize=10.5, loc="left", x=-0.62, pad=24)

    # ---- (c) effect vs random null
    axc = fig.add_subplot(gs[1, 1])
    cf = m["counterfactual"]
    # raw and corrected effects: bootstrap intervals that refit the model in every draw (coefficient uncertainty included)
    items = [("Random valid\nshift (descriptive)", cf["null_random_valid_shift"]["expected_per_sample_mean"], viz.NEUTRAL),
             ("Best shift,\nraw", o["refit_raw"], viz.SEQ[1]),
             ("Best shift,\nselection-corrected", o["refit_corrected"], BLUE)]
    for i, (lab, v, c) in enumerate(items):
        y0 = 2 - i
        axc.barh(y0, v["mean"] * 100, height=0.55, color=c, zorder=2)
        axc.errorbar(v["mean"] * 100, y0, xerr=[[(v["mean"] - v["lo"]) * 100], [(v["hi"] - v["mean"]) * 100]], fmt="none",
                     ecolor=viz.TEXT, capsize=3, lw=1.3, zorder=3)
        axc.text(0.15, y0, _mn(v["mean"] * 100, 2), va="center", ha="left", fontsize=9.5, fontweight="bold")
    axc.axvline(0, color=viz.TEXT_2, lw=0.8)
    axc.set_yticks([2, 1, 0], [i[0] for i in items]); axc.set_ylim(-0.6, 2.6)
    axc.set_xlim(-3.2, 1.2); axc.set_xticks([-3, -2, -1, 0])
    axc.set_xlabel("\u0394 model risk, percentage points\n(95% match-cluster CI; best-shift rows\nrefit the model in every resample)")
    axc.grid(axis="x", color=viz.GRID, lw=0.6, zorder=0); axc.spines["left"].set_visible(False)
    axc.tick_params(axis="y", length=0, labelsize=9.5)
    axc.set_title("(c) Model-implied effect of one \u00b13 m shift", fontsize=10.5, loc="left", x=-0.62, pad=10)

    sm = m["sample"]
    fig.text(0.035, 0.965, "Defensive geometry at ball receipt adds information on line-break attempts", fontsize=12.5,
             fontweight="bold", va="center")
    fig.text(0.035, 0.928, f"A-League 2024/25, {sm['n_matches']} matches, {sm['n']:,} possessions against organised blocks. "
             "Model-implied sensitivities, not causal effects.", fontsize=9, color=viz.TEXT_2, va="center")
    return fig


# ----------------------------------------------------------------------------- video-only extras
def figure_calibration(o: dict):
    cal = o["cal"][o["cal"].cv == "group_kfold"]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 0.45], [0, 0.45], color=viz.TEXT_2, lw=1, ls="--", label="Perfect calibration")
    for mname, c, off in (("M0", "#7c7b76", -0.003), ("M1", BLUE, 0.003)):
        g = cal[cal.model == mname]
        ax.errorbar(g.mean_pred + off, g.obs_rate, yerr=1.96 * g.se_obs, fmt="o-", color=c, ms=5, lw=1.2, capsize=2,
                    label="Context only (M0)" if mname == "M0" else "Context + geometry (M1)")
    ax.set_xlabel("Mean predicted risk (out-of-fold decile)"); ax.set_ylabel("Observed line-break attempt rate")
    ax.set_xlim(0, 0.45); ax.set_ylim(0, 0.45); ax.set_aspect("equal")
    ax.grid(color=viz.GRID, lw=0.6); ax.legend(loc="upper left")
    ax.set_title("Calibration of out-of-fold risk (deciles, 95% CI)")
    return fig


def figure_coefficients(o: dict):
    c = o["coef"]
    c = c[(c.model == "M1") & c.feature.str.startswith("geo__")].copy()
    c["name"] = c.feature.str.replace("geo__", "", regex=False)
    c = c.sort_values("coef")
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(c))
    ax.errorbar(c.coef, y, xerr=[c.coef - c.ci_lo, c.ci_hi - c.coef], fmt="o", color=BLUE, capsize=3, lw=1.5)
    ax.axvline(0, color=viz.TEXT_2, lw=0.8)
    ax.set_yticks(y, c.name); ax.grid(axis="x", color=viz.GRID, lw=0.6)
    ax.set_xlabel("Log-odds per SD (95% match-cluster bootstrap CI), context controlled")
    ax.set_title("Which defensive geometry features carry the signal (M1)")
    return fig
