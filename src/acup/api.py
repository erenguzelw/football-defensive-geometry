"""Small public API for analysts: one function per step of the workflow.

Every function is a thin wrapper around the library modules in this package.

Typical use (SkillCorner open data, ``SKILLCORNER_DATA_DIR`` set)::

    from acup import api
    samples, tracks = api.extract_defensive_geometry()                 # all matches in the data folder
    train = samples[samples.match_id != 2006229]
    model = api.fit_line_break_model(train)                             # context + defensive geometry (M1)
    test = samples[samples.match_id == 2006229]
    queue = api.generate_analyst_queue(test, api.predict_line_break_attempt(model, test), budget=0.2)
    shifts = api.simulate_defender_shift(model, samples, tracks, rows=test.index[:5])

Coordinates follow ``acup.linebreak``: defending team attacks left to right, its own goal at x = -L/2 (metres).
"""
from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from . import linebreak as LB
from . import model as M

__all__ = ["extract_defensive_geometry", "fit_line_break_model", "predict_line_break_attempt", "capture_at_budget",
           "generate_analyst_queue", "simulate_defender_shift", "evaluate_model_agreement", "plot_defensive_scenario"]


def extract_defensive_geometry(match_ids: Iterable[int] | None = None) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build the analysis table for possessions against an organised block that end in a pass.

    Returns ``(samples, tracks)``. ``samples`` has one row per possession: context at reception (ball x, |y|,
    pressure, block type), the six geometry features, the label ``y_main`` (pass attempts to break the
    second-last or last line, successful or not) and identifiers. ``tracks`` holds the ten defending outfield
    players at reception, arrays of shape (n, 10), aligned with ``samples`` rows.
    """
    samples, tracks, _ = LB.build_samples(LB.load_events(match_ids))
    return samples.drop(columns=["sc_last_line_height"], errors="ignore"), tracks


def fit_line_break_model(samples: pd.DataFrame, feature_set: str = "M1", label: str = "y_main") -> Pipeline:
    """Fit the spline logistic regression (M0 = context only, M1 = context + geometry).

    The regularisation strength is chosen by match-grouped inner cross-validation on ``samples`` only.
    """
    if feature_set not in M.FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {sorted(M.FEATURE_SETS)}, got {feature_set!r}")
    if samples.match_id.nunique() < 4:
        raise ValueError("need at least 4 matches to choose the regularisation strength by grouped cross-validation")
    model, _ = M.fit_select_C(samples, samples[label].to_numpy(), samples.match_id.to_numpy(), feature_set)
    return model


def predict_line_break_attempt(model: Pipeline, samples: pd.DataFrame) -> np.ndarray:
    """Predicted probability that the possession's pass attempts to break the last or second-last line."""
    cols = list(model.named_steps["prep"].feature_names_in_)
    missing = sorted(set(cols) - set(samples.columns))
    if missing:
        raise KeyError(f"samples is missing model columns: {missing}")
    return model.predict_proba(samples[cols])[:, 1]


def capture_at_budget(y: Sequence[int], prob: Sequence[float], budget: float, groups: Sequence | None = None) -> dict:
    """Share of positives found when reviewing the top ``budget`` share of possessions.

    With ``groups`` the ranking is done inside each group (e.g. one defending team in one match) and each group
    gets the same share of its own possessions. Returns recall (capture rate), precision, lift and k.
    """
    if not 0 < budget <= 1:
        raise ValueError("budget must be in (0, 1]")
    y, prob = np.asarray(y), np.asarray(prob, float)
    groups = np.zeros(len(y)) if groups is None else np.asarray(groups)
    hits = k = 0
    for gval in pd.unique(groups):
        idx = np.flatnonzero(groups == gval)
        kk = max(1, int(round(budget * len(idx))))
        top = idx[np.argsort(-prob[idx], kind="stable")[:kk]]
        hits, k = hits + int(y[top].sum()), k + kk
    base = y.mean()
    return {"recall": hits / y.sum(), "precision": hits / k, "lift": (hits / k) / base, "k": k, "hits": hits}


def generate_analyst_queue(samples: pd.DataFrame, prob: Sequence[float], budget: float = 0.2,
                           by: Sequence[str] = ("match_id", "def_team_id")) -> pd.DataFrame:
    """Rank possessions inside each group (default: defending team in a match) and flag the top ``budget``.

    Returns the input identifiers with ``risk``, ``rank_in_group`` (1 = review first) and ``in_queue``.
    """
    q = samples[[c for c in ["match_id", "event_id", "def_team_id", "team_id", "period", "time_start", "phase_type"]
                 if c in samples.columns]].copy()
    q["risk"] = np.asarray(prob, float)
    q["rank_in_group"] = q.groupby(list(by)).risk.rank(ascending=False, method="first").astype(int)
    size = q.groupby(list(by)).risk.transform("size")
    q["in_queue"] = q.rank_in_group <= np.maximum(1, np.round(budget * size))
    return q.sort_values(list(by) + ["rank_in_group"]).reset_index(drop=True)


def simulate_defender_shift(model: Pipeline, samples: pd.DataFrame, tracks: dict[str, np.ndarray],
                            rows: Sequence[int] | None = None, shift: float = LB.SHIFT_M) -> pd.DataFrame:
    """Move one defender at a time by ``shift`` metres (4 directions) and record the change in predicted risk.

    Constrained candidates only: the last-line height does not change, line membership stays as at reception and
    the player stays on the pitch. This is model sensitivity, not a causal effect. Returns one row per possession
    and valid candidate: slot, player_id, direction, delta (risk after - risk before).
    """
    pos = np.arange(len(samples)) if rows is None else np.asarray([samples.index.get_loc(r) for r in rows])
    sub = samples.iloc[pos]
    cf = LB.counterfactual_batch(model, sub, tracks["xn"][pos], tracks["yn"][pos], sub.pitch_length.to_numpy(),
                                 sub.pitch_width.to_numpy(), shift=shift)
    i, j, k = np.nonzero(cf["valid"])
    return pd.DataFrame({"match_id": sub.match_id.to_numpy()[i], "event_id": sub.event_id.to_numpy()[i], "slot": j,
                         "player_id": tracks["pid"][pos][i, j], "direction": np.array(LB.DIRECTIONS)[k],
                         "risk_before": cf["base"][i], "delta": cf["delta"][i, j, k]})


def evaluate_model_agreement(delta_a: np.ndarray, delta_b: np.ndarray, n_tie_breaks: int = 20, seed: int = LB.SEED) -> dict:
    """Do two models recommend the same defender / direction? Arrays (n, 10, 4) of risk changes, NaN = invalid.

    Ties at the minimum are broken at random (averaged over ``n_tie_breaks``). Chance level = two independent
    uniform picks among the same valid candidates. Returns exact, player and direction agreement and chance levels.
    """
    a, b = np.asarray(delta_a, float), np.asarray(delta_b, float)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != len(LB.DIRECTIONS):
        raise ValueError("delta arrays must both have shape (n, players, 4)")
    n = len(a)
    fa, fb = a.reshape(n, -1), b.reshape(n, -1)
    valid = ~np.isnan(fa)
    if not (valid == ~np.isnan(fb)).all():
        raise ValueError("the two models must be evaluated on the same valid candidates")
    has = valid.any(1)
    rng = np.random.default_rng(seed)

    def pick(f):
        f = np.where(np.isnan(f), np.inf, f)
        is_min = np.isclose(f, f.min(1, keepdims=True), rtol=0, atol=1e-12) & np.isfinite(f)
        return np.where(is_min, rng.random(f.shape), -1).argmax(1)

    npl = a.shape[2]  # number of directions
    pa = np.stack([pick(fa) for _ in range(n_tie_breaks)])
    pb = np.stack([pick(fb) for _ in range(n_tie_breaks)])
    nv = valid.sum(1)[has]
    player_of, dir_of = np.arange(fa.shape[1]) // npl, np.arange(fa.shape[1]) % npl
    pp = np.stack([valid[has][:, player_of == p].sum(1) for p in range(a.shape[1])], 1) / nv[:, None]
    dd = np.stack([valid[has][:, dir_of == d].sum(1) for d in range(npl)], 1) / nv[:, None]
    return {"exact": float((pa == pb).mean(0)[has].mean()), "player": float((pa // npl == pb // npl).mean(0)[has].mean()),
            "direction": float((pa % npl == pb % npl).mean(0)[has].mean()),
            "chance_exact": float((1 / nv).mean()), "chance_player": float((pp ** 2).sum(1).mean()),
            "chance_direction": float((dd ** 2).sum(1).mean()), "n": int(has.sum())}


def plot_defensive_scenario(xn: np.ndarray, yn: np.ndarray, ball: tuple[float, float], pitch: tuple[float, float],
                            moved: int | None = None, moved_to: tuple[float, float] | None = None, ax=None, title: str = ""):
    """Draw the ten defending outfield players (defending coordinates, own goal on the left) and the ball.

    ``moved``/``moved_to`` draw an arrow from a player's position to a shifted position.
    """
    from mplsoccer import Pitch

    L, W = pitch
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5.5))
    Pitch(pitch_type="skillcorner", pitch_length=L, pitch_width=W, line_color="#9a9a9a").draw(ax=ax)
    ax.scatter(xn, yn, s=110, color="#1f63b8", edgecolor="white", zorder=3, label="defenders")
    ax.scatter(*ball, s=50, color="black", edgecolor="white", zorder=4, label="ball")
    if moved is not None and moved_to is not None:
        ax.annotate("", xy=moved_to, xytext=(xn[moved], yn[moved]), arrowprops=dict(arrowstyle="-|>", color="#b8501c", lw=2), zorder=5)
        ax.scatter(*moved_to, s=110, facecolor="none", edgecolor="#b8501c", lw=2, zorder=5)
    ax.set_title(title, loc="left")
    return ax
