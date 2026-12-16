"""Unit tests for the core geometry, shift and evaluation functions. They use synthetic data: no SkillCorner files needed.

Run: ``python -m pytest -q``
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acup import api  # noqa: E402
from acup import linebreak as LB  # noqa: E402
from acup import model as M  # noqa: E402

L, W = 105.0, 68.0


def back_four_shape():
    """A 4-4-2 block in defending coordinates (own goal at x = -52.5): back line at h = 30 m."""
    h = np.array([30, 30, 31, 30, 45, 44, 45, 46, 60, 61], float)
    y = np.array([-20, -7, 7, 20, -21, -7, 7, 21, -6, 6], float)
    return (h - L / 2)[None, :], y[None, :]


def test_assign_lines_recovers_three_lines():
    xn, _ = back_four_shape()
    lab = LB.assign_lines(xn + L / 2)[0]
    assert list(lab) == [0, 0, 0, 0, 1, 1, 1, 1, 2, 2]


def test_assign_lines_keeps_at_least_two_per_line():
    h = np.array([[10, 40, 41, 42, 43, 44, 45, 46, 47, 48]], float)  # one isolated deep player
    lab = LB.assign_lines(h)[0]
    assert np.bincount(lab, minlength=3).min() >= 2


def test_geometry_features_values():
    xn, yn = back_four_shape()
    ball_xn, ball_yn = np.array([10.0]), np.array([0.0])          # ball at h = 62.5
    g = LB.geometry_features(xn, yn, ball_xn, ball_yn, np.array([L / 2])).iloc[0]
    assert g.line_height == pytest.approx(30.0)
    assert g.line_gap == pytest.approx(45.0 - 30.25)
    assert g.last_line_max_gap_y == pytest.approx(14.0)
    assert g.n_behind_ball == 10
    assert g.block_width == pytest.approx(42.0)
    assert g.nearest_def_dist == pytest.approx(np.hypot(61 - 62.5, 6))


def test_shift_directions():
    xn, yn = back_four_shape()
    ball_yn = np.array([0.0])
    for direction, (dx, dy) in {"ileri_x": (3, 0), "geri_x": (-3, 0), "topa_dogru_y": (0, 3), "topdan_uzak_y": (0, -3)}.items():
        xs, ys = LB.shift_players(xn, yn, None, ball_yn, 5, direction, np.array([L / 2]), np.array([W / 2]), 3.0, clip=False)
        assert xs[0, 5] - xn[0, 5] == pytest.approx(dx) and ys[0, 5] - yn[0, 5] == pytest.approx(dy)  # player 5 at y=-7: toward ball = +y
        assert np.array_equal(np.delete(xs, 5), np.delete(xn, 5))


def test_constraints_protect_last_line_height():
    xn, yn = back_four_shape()
    args = (np.array([0.0]),)
    hl, hw = np.array([L / 2]), np.array([W / 2])
    # deepest player (slot 0, h = 30) cannot move in x; the line height would change
    assert not LB.candidate_valid(xn, yn, *args, 0, "geri_x", hl, hw)[0]
    assert not LB.candidate_valid(xn, yn, *args, 0, "ileri_x", hl, hw)[0]
    # slot 2 (h = 31) cannot drop 3 m behind the last line (h = 30)
    assert not LB.candidate_valid(xn, yn, *args, 2, "geri_x", hl, hw)[0]
    # a midfielder may drop 3 m and anyone may move sideways
    assert LB.candidate_valid(xn, yn, *args, 5, "geri_x", hl, hw)[0]
    assert LB.candidate_valid(xn, yn, *args, 0, "topa_dogru_y", hl, hw)[0]
    # leaving the pitch is invalid (slot 3 at y = 20 moved away from the ball near the touchline)
    yn2 = yn.copy(); yn2[0, 3] = 33.0
    assert not LB.candidate_valid(xn, yn2, *args, 3, "topdan_uzak_y", hl, hw)[0]


def test_leakage_guard():
    LB.assert_no_leakage(LB.ALL_FEATURES)
    with pytest.raises(AssertionError):
        LB.assert_no_leakage(["line_height", "pass_outcome"])


def test_selection_corrected_effect_uses_independent_model():
    d_sel = np.array([[[-0.05, 0.0, np.nan, 0.01]]])
    d_eval = np.array([[[-0.01, -0.09, np.nan, 0.0]]])
    assert LB.selection_corrected_effect(d_sel, d_eval)[0] == pytest.approx(-0.01)


def test_capture_at_budget_and_queue():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    p = np.array([.9, .8, .1, .1, .2, .7, .1, .1, .1, .1])
    r = api.capture_at_budget(y, p, 0.2)
    assert r["k"] == 2 and r["hits"] == 1 and r["recall"] == 0.5
    grp = np.repeat([0, 1], 5)
    rg = api.capture_at_budget(y, p, 0.2, groups=grp)
    assert rg["k"] == 2 and rg["hits"] == 1
    s = pd.DataFrame({"match_id": 1, "event_id": [str(i) for i in range(10)], "def_team_id": grp})
    q = api.generate_analyst_queue(s, p, budget=0.2)
    assert q.in_queue.sum() == 2 and set(q[q.in_queue].event_id) == {"0", "5"}


def test_model_agreement_perfect_and_chance():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(200, 10, 4))
    r = api.evaluate_model_agreement(d, d.copy())
    assert r["exact"] == 1.0 and r["player"] == 1.0
    assert r["chance_exact"] == pytest.approx(1 / 40) and r["chance_player"] == pytest.approx(0.1)
    r2 = api.evaluate_model_agreement(d, rng.normal(size=d.shape))
    assert abs(r2["exact"] - 1 / 40) < 0.03


def test_pipeline_fits_and_predicts():
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame({"ball_x": rng.uniform(-50, 50, n), "ball_abs_y": rng.uniform(0, 34, n),
                       "pressure_ord": rng.integers(0, 5, n).astype(float), "phase_type": rng.choice(list(LB.BLOCK_PHASES), n)})
    for f in LB.GEOMETRY_FEATURES:
        df[f] = rng.normal(size=n)
    df["y_main"] = (rng.random(n) < 1 / (1 + np.exp(-df.line_height))).astype(int)
    df["match_id"] = np.repeat(np.arange(8), n // 8)
    m1 = api.fit_line_break_model(df)
    p = api.predict_line_break_attempt(m1, df)
    assert p.shape == (n,) and ((p > 0) & (p < 1)).all()
    assert M.metrics(df.y_main.to_numpy(), p)["auc"] > 0.6


def test_feature_equivalent_shifts_get_identical_predictions():
    """Two shifts that change the six geometry features identically must get the same delta under any model.

    This is why tied 'best' moves of the logistic model cannot be split by a tree model either (tie_equivalence.py).
    """
    rng = np.random.default_rng(2)
    n = 300
    df = pd.DataFrame({"ball_x": rng.uniform(-50, 50, n), "ball_abs_y": rng.uniform(0, 34, n),
                       "pressure_ord": rng.integers(0, 5, n).astype(float), "phase_type": rng.choice(list(LB.BLOCK_PHASES), n)})
    for f in LB.GEOMETRY_FEATURES:
        df[f] = rng.normal(size=n)
    df["y_main"] = (rng.random(n) < 1 / (1 + np.exp(-df.line_height))).astype(int)
    tree = M.make_tree_model("hgb").fit(df[LB.ALL_FEATURES], df.y_main)
    a, b = df.iloc[[0]].copy(), df.iloc[[0]].copy()
    a["line_gap"] += 0.7   # e.g. defender A drops
    b["line_gap"] += 0.7   # defender B drops: same feature change
    assert tree.predict_proba(a[LB.ALL_FEATURES])[0, 1] == tree.predict_proba(b[LB.ALL_FEATURES])[0, 1]
    with pytest.raises(ValueError):
        M.make_tree_model("svm")
