"""Tests for the M5 pipeline and evaluation helpers (synthetic data, no SkillCorner files needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from acup import evaluate as V  # noqa: E402


def test_alarm_rate_precision_recall():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.linspace(1, 0.1, 10)
    r = V.at_alarm_rate(y, p, 0.2)
    assert r["precision"] == 1 and r["recall"] == 1 and r["lift"] == pytest.approx(5)


def test_alarm_rate_with_tied_scores_equals_base_rate():
    y = np.array([1, 0, 0, 0] * 5)
    assert V.at_alarm_rate(y, np.full(20, 0.5), 0.1)["precision"] == pytest.approx(0.25)


def test_bootstrap_difference_of_identical_models_is_zero():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 200), rng.random(200)
    t = V.bootstrap_difference(y, p, p, np.repeat(np.arange(5), 40), B=50)
    assert np.allclose(t[["difference", "ci_low", "ci_high"]], 0)


def test_m5_feature_list_is_leakage_free():
    V.LB.assert_no_leakage(V.M5F)
    assert len(V.M5F) == 20 and set(V.SPLINED) <= set(V.M5F)


def test_calibration_slope_detects_overconfidence():
    rng = np.random.default_rng(1)
    z = rng.normal(size=20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-z))).astype(int)
    assert V.calibration_slope(y, 1 / (1 + np.exp(-2 * z))) == pytest.approx(0.5, abs=0.05)
