import numpy as np

from acup import evaluate as V


def test_queue_is_built_inside_groups():
    y = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0]
    p = [0.9, 0.1, 0.1, 0.1, 0.1, 0.05, 0.04, 0.03, 0.02, 0.01]
    groups = [1] * 5 + [2] * 5
    s = V.queue_summary(y, p, groups, rate=0.2)
    assert s["reviewed"] == 2 and s["hits"] == 2          # group 2 is reviewed although its scores are low
    assert np.isclose(s["random_hits"], 0.4) and np.isclose(s["lift"], 5.0)


def test_bootstrap_interval_contains_estimate():
    rng = np.random.default_rng(0)
    y, p, g = rng.integers(0, 2, 200), rng.random(200), np.repeat(np.arange(5), 40)
    s = V.queue_summary(y, p, g, rate=0.1)
    lo, hi = V.queue_bootstrap(s, B=500)["lift_ci"]
    assert lo <= s["lift"] <= hi
