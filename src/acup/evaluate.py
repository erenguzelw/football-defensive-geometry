"""Model specifications and the evaluation protocol.

* Cross-validation is grouped by match; every preprocessing step (spline knots, imputation, scaling, encoding) and
  every hyper-parameter is fitted inside the training fold.
* ``HELD_OUT`` are five matches drawn at random before any extended feature was computed. Variables were screened on
  the other fifteen matches only.
* All intervals resample whole matches (cluster bootstrap on fixed predictions; refitting uncertainty is not included).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, log_loss, matthews_corrcoef, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, SplineTransformer, StandardScaler

from . import extended as E
from . import linebreak as LB

SEED = LB.SEED
HELD_OUT = (1996436, 2010085, 2015213, 2016236, 2017461)
C_GRID = np.logspace(-3, 1, 7)
L1_RATIOS = (0.2, 0.5, 0.8)
ALARM_RATES = (0.05, 0.10, 0.20)

M0F = LB.CONTEXT_FEATURES
M1F = M0F + LB.GEOMETRY_FEATURES
M5F = M1F + E.SHAPE + E.LANES + E.ATTACK
SPLINED = ["nearest_def_dist", "n_behind_ball", "last_line_max_gap_y"]
GROUPS = {"context": M0F, "line geometry (M1)": LB.GEOMETRY_FEATURES, "defensive shape": E.SHAPE,
          "passing lanes": E.LANES, "attack": E.ATTACK}
CA = M0F + E.PURE_ATTACK                                 # attack only
CAG = CA + LB.GEOMETRY_FEATURES + E.SHAPE                # attack + defensive shape

# name -> (kind, features, splined features)
MODELS = {
    "M0": ("lr", M0F, []),
    "M1": ("lr", M1F, []),
    "M5": ("lr", M5F, SPLINED),
    "M6": ("lgbm", M5F, []),
    "CA": ("lr", CA, []),
    "CAG": ("lr", CAG, []),
}


# ------------------------------------------------------------------ pipelines
def lr_pipeline(features: list[str], splined: list[str] | None = None, C: float = 1.0,
                l1_ratio: float = 0.0) -> Pipeline:
    """Penalised logistic regression. ``l1_ratio=0`` is ridge (L2); values in (0, 1) give an elastic net."""
    LB.assert_no_leakage(features)
    spl = [c for c in LB.CONTEXT_SPLINE + list(splined or []) if c in features]
    ordinal = [c for c in LB.CONTEXT_ORDINAL if c in features]
    cat = [c for c in LB.CONTEXT_CATEGORICAL if c in features]
    num = [c for c in features if c not in spl + ordinal + cat]
    parts = []
    if spl:
        parts.append(("spl", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("spl", SplineTransformer(n_knots=4, degree=3, knots="quantile",
                                                                 include_bias=False, extrapolation="constant")),
                                       ("sc", StandardScaler())]), spl))
    if ordinal:
        parts.append(("ord", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                                       ("sc", StandardScaler())]), ordinal))
    if cat:
        parts.append(("cat", Pipeline([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                                       ("sc", StandardScaler())]), cat))
    if num:
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True,
                                                             keep_empty_features=True)),
                                       ("sc", StandardScaler())]), num))
    solver = "lbfgs" if l1_ratio == 0 else "saga"
    clf = LogisticRegression(C=C, l1_ratio=l1_ratio, solver=solver, max_iter=5000, random_state=SEED)
    return Pipeline([("prep", ColumnTransformer(parts)), ("clf", clf)])


def lgbm_pipeline(features: list[str]) -> Pipeline:
    from lightgbm import LGBMClassifier

    LB.assert_no_leakage(features)
    cat = [c for c in LB.CONTEXT_CATEGORICAL if c in features]
    num = [c for c in features if c not in cat]
    ct = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
                            ("num", "passthrough", num)])
    ct.set_output(transform="pandas")
    return Pipeline([("prep", ct), ("clf", LGBMClassifier(learning_rate=0.02, subsample=0.8, subsample_freq=1,
                                                          colsample_bytree=0.8, reg_lambda=2.0, random_state=SEED,
                                                          n_jobs=2, verbosity=-1))])


def _folds(n: int, X, y, groups):
    return list(GroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(X, y, groups))


def fit(name: str, train: pd.DataFrame, penalty: str = "ridge") -> Pipeline:
    """Fit one of ``MODELS`` on ``train``; hyper-parameters by inner match-grouped CV on log loss.

    ``penalty="elasticnet"`` (logistic models only) also selects the L1/L2 mix.
    """
    kind, features, splined = MODELS[name]
    y, g = train.y_main.to_numpy(), train.match_id.to_numpy()
    cv = _folds(4, train, y, g)
    if kind == "lgbm":
        model = lgbm_pipeline(features)
        grid = {"clf__num_leaves": [7, 15], "clf__min_child_samples": [50, 150], "clf__n_estimators": [150, 400]}
    else:
        ratio = 0.5 if penalty == "elasticnet" else 0.0
        model = lr_pipeline(features, splined, l1_ratio=ratio)
        grid = {"clf__C": list(C_GRID)}
        if penalty == "elasticnet":
            grid["clf__l1_ratio"] = list(L1_RATIOS)
    search = GridSearchCV(model, grid, scoring="neg_log_loss", cv=cv, refit=True, n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(train[features], y)
    return search.best_estimator_


def predict(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.predict_proba(X[list(model.feature_names_in_)])[:, 1]


def inner_oof(model: Pipeline, train: pd.DataFrame) -> np.ndarray:
    """Out-of-match predictions inside the training data (for thresholds and recalibration)."""
    from sklearn.base import clone

    y, g = train.y_main.to_numpy(), train.match_id.to_numpy()
    features = list(model.feature_names_in_)
    p = np.full(len(train), np.nan)
    for a, b in _folds(4, train, y, g):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = clone(model).fit(train[features].iloc[a], y[a])
        p[b] = predict(m, train.iloc[b])
    return p


def max_f1_threshold(y, p) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def platt(y_train, p_train, p_new) -> np.ndarray:
    """Platt recalibration learned on training-data out-of-match predictions only."""
    m = LogisticRegression(C=np.inf, max_iter=5000).fit(_logit(p_train)[:, None], y_train)
    return m.predict_proba(_logit(p_new)[:, None])[:, 1]


def evaluate_split(train: pd.DataFrame, test: pd.DataFrame, name: str, penalty: str = "ridge",
                   recalibrate: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Fit on ``train``, predict ``test``. Returns (probabilities, row-wise max-F1 threshold from training data)."""
    model = fit(name, train, penalty)
    p = predict(model, test)
    p_in = inner_oof(model, train)
    y_train = train.y_main.to_numpy()
    if recalibrate:
        p, p_in = platt(y_train, p_in, p), platt(y_train, p_in, p_in)
    return p, np.full(len(test), max_f1_threshold(y_train, p_in))


def cross_validate(df: pd.DataFrame, name: str, penalty: str = "ridge", recalibrate: bool = False):
    """5-fold match-grouped out-of-fold predictions and thresholds over all rows."""
    y, g = df.y_main.to_numpy(), df.match_id.to_numpy()
    p, thr = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for tr, te in _folds(5, df, y, g):
        p[te], thr[te] = evaluate_split(df.iloc[tr], df.iloc[te], name, penalty, recalibrate)
    return p, thr


# ------------------------------------------------------------------ metrics
def calibration_slope(y, p) -> float:
    """Slope of logit(observed) on logit(predicted); 1 is ideal, below 1 means predictions are too extreme."""
    m = LogisticRegression(C=np.inf, max_iter=5000).fit(_logit(p)[:, None], y)
    return float(m.coef_[0, 0])


def at_alarm_rate(y, p, rate: float) -> dict:
    """Review the top ``rate`` share of possessions. Ties at the cut are counted in expectation."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    k = int(np.ceil(rate * len(y)))
    cut = np.sort(p)[::-1][k - 1]
    above, tied = p > cut, p == cut
    hits = y[above].sum() + (k - above.sum()) * y[tied].mean()
    precision = hits / k
    return {"reviewed": k, "precision": precision, "recall": hits / y.sum(), "lift": precision / y.mean()}


def queue_summary(y, p, groups, rate: float, matches=None) -> dict:
    """Review list built inside each group: the top ``max(1, round(rate * n))`` of each group (the rule of
    ``api.generate_analyst_queue``), against picking the same number at random in the same group.

    With ``matches`` (match id per row) also returns per-match counts, used for the match bootstrap.
    """
    y, p, groups = np.asarray(y, float), np.asarray(p, float), np.asarray(groups)
    matches = groups if matches is None else np.asarray(matches)
    rows = []
    for u in pd.unique(groups):
        i = np.flatnonzero(groups == u)
        k = max(1, int(np.round(rate * len(i))))
        top = i[np.argsort(-p[i], kind="stable")[:k]]
        rows.append((matches[i[0]], k, y[top].sum(), k * y[i].mean(), y[i].sum()))
    t = pd.DataFrame(rows, columns=["match", "reviewed", "hits", "random_hits", "positives"])
    s = t[["reviewed", "hits", "random_hits", "positives"]].sum()
    return {"reviewed": int(s.reviewed), "hits": float(s.hits), "random_hits": float(s.random_hits),
            "precision": s.hits / s.reviewed, "random_precision": s.random_hits / s.reviewed,
            "recall": s.hits / s.positives, "lift": s.hits / s.random_hits,
            "per_match": t.groupby("match")[["reviewed", "hits", "random_hits"]].sum()}


def queue_bootstrap(summary: dict, B: int = 5000, seed: int = SEED) -> dict:
    """95% intervals for precision and lift of a ``queue_summary`` by resampling whole matches."""
    a = summary["per_match"][["reviewed", "hits", "random_hits"]].to_numpy(float)
    draws = a[np.random.default_rng(seed).integers(0, len(a), (B, len(a)))].sum(1)
    return {"precision_ci": np.percentile(draws[:, 1] / draws[:, 0], [2.5, 97.5]),
            "lift_ci": np.percentile(draws[:, 1] / draws[:, 2], [2.5, 97.5])}


def metrics(y, p, threshold) -> dict:
    y = np.asarray(y)
    flag = (np.asarray(p) >= threshold).astype(int)
    base = np.full(len(y), y.mean())
    return {
        "ROC-AUC": roc_auc_score(y, p), "Average precision": average_precision_score(y, p),
        "Log loss": log_loss(y, p), "Brier skill": 1 - np.mean((p - y) ** 2) / np.mean((base - y) ** 2),
        "Calibration slope": calibration_slope(y, p), "Precision": precision_score(y, flag, zero_division=0),
        "Recall": recall_score(y, flag), "F1": f1_score(y, flag), "MCC": matthews_corrcoef(y, flag),
        "Lift@10%": at_alarm_rate(y, p, 0.10)["lift"],
    }


def bootstrap_difference(y, p_a, p_b, groups, B: int = 5000, seed: int = SEED) -> pd.DataFrame:
    """``a - b`` in AUC, log loss and Lift@10% with a 95% interval from resampling whole matches."""
    y, p_a, p_b, groups = map(np.asarray, (y, p_a, p_b, groups))
    stats = {"ROC-AUC": lambda t, p: roc_auc_score(y[t], p[t]),
             "Log loss": lambda t, p: log_loss(y[t], p[t], labels=[0, 1]),
             "Lift@10%": lambda t, p: at_alarm_rate(y[t], p[t], 0.10)["lift"]}
    index = [np.flatnonzero(groups == u) for u in np.unique(groups)]
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in stats}
    for _ in range(B):
        t = np.concatenate([index[i] for i in rng.integers(0, len(index), len(index))])
        for k, f in stats.items():
            draws[k].append(f(t, p_a) - f(t, p_b))
    full = np.arange(len(y))
    rows = [{"metric": k, "a": f(full, p_a), "b": f(full, p_b), "difference": f(full, p_a) - f(full, p_b),
             "ci_low": np.percentile(draws[k], 2.5), "ci_high": np.percentile(draws[k], 97.5)}
            for k, f in stats.items()]
    return pd.DataFrame(rows).set_index("metric")


def partial_effect(model: Pipeline, X: pd.DataFrame, feature: str, points: int = 25) -> tuple[np.ndarray, np.ndarray]:
    """Average predicted probability when ``feature`` is set to each value from its 5th to 95th percentile."""
    grid = np.linspace(*X[feature].quantile([0.05, 0.95]), points)
    out = []
    for v in grid:
        out.append(predict(model, X.assign(**{feature: v})).mean())
    return grid, np.array(out)
