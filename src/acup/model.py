"""Line-break model: L2 logistic regression (SplineTransformer + StandardScaler), M0 (context) vs M1 (context + geometry).

Input (``samples`` DataFrame, see ``linebreak.build_samples``): the ``linebreak.ALL_FEATURES`` columns
(ball_x, ball_abs_y [event coordinates], pressure_ord, phase_type + 6 geometry features), a label column
(y_main / y_secondary), and match_id / def_team_id for grouping.

Leakage protection: every transformation (spline knots, scaler, imputer, one-hot) is fitted inside the Pipeline on
the training fold only. The regularisation strength C is chosen by inner GroupKFold (groups = match_id) log-loss
inside each outer training fold; the outer test fold never takes part in choosing C.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, make_scorer, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from . import linebreak as LB

SEED = LB.SEED
C_GRID = np.logspace(-3, 1, 7)  # 0.001 ... 10; chosen by inner CV
FEATURE_SETS = {"M0": LB.CONTEXT_FEATURES, "M1": LB.ALL_FEATURES}


def build_pipeline(feature_set: str = "M1", C: float = 1.0) -> Pipeline:
    """sklearn Pipeline for M0 (context) or M1 (context + geometry).

    * ball_x, ball_abs_y: SplineTransformer(cubic, 4 quantile knots, constant extrapolation) -> StandardScaler
    * pressure_ord: median imputer (+ missing indicator) -> StandardScaler
    * phase_type: one-hot (3 levels) -> StandardScaler (all coefficients on a standardised scale)
    * geometry: StandardScaler (M1 only)
    Pitch zone categories (third/channel) are NOT model inputs.
    """
    assert feature_set in FEATURE_SETS
    LB.assert_no_leakage(FEATURE_SETS[feature_set])
    parts = [
        ("ball", Pipeline([("spl", SplineTransformer(n_knots=4, degree=3, knots="quantile", include_bias=False,
                                                     extrapolation="constant")),
                           ("sc", StandardScaler())]), LB.CONTEXT_SPLINE),
        ("press", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                            ("sc", StandardScaler())]), LB.CONTEXT_ORDINAL),
        ("phase", Pipeline([("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                            ("sc", StandardScaler())]), LB.CONTEXT_CATEGORICAL),
    ]
    if feature_set == "M1":
        parts.append(("geo", StandardScaler(), LB.GEOMETRY_FEATURES))
    ct = ColumnTransformer(parts, verbose_feature_names_out=True)
    return Pipeline([("prep", ct), ("clf", LogisticRegression(C=C, max_iter=3000))])


def _group_kfold(n: int, seed: int = SEED) -> GroupKFold:
    return GroupKFold(n_splits=n, shuffle=True, random_state=seed)


def fit_select_C(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, feature_set: str,
                 c_grid=C_GRID, inner_splits: int = 4) -> tuple[Pipeline, float]:
    """Choose C by inner GroupKFold (groups = match_id) log-loss, then refit on all given rows.

    Sees only the data it is given (the training fold). Returns (fitted Pipeline, chosen C).
    """
    X = X[FEATURE_SETS[feature_set]]
    cv = list(_group_kfold(inner_splits).split(X, y, groups))
    scorer = make_scorer(log_loss, greater_is_better=False, response_method="predict_proba", labels=[0, 1])
    gs = GridSearchCV(build_pipeline(feature_set), {"clf__C": list(c_grid)}, scoring=scorer, cv=cv, refit=True, n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gs.fit(X, y)
    return gs.best_estimator_, float(gs.best_params_["clf__C"])


def oof_predictions(X: pd.DataFrame, y: np.ndarray, match_ids: np.ndarray, feature_set: str,
                    scheme: str = "group_kfold", team_ids: np.ndarray | None = None) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold predictions.

    scheme="group_kfold": 5-fold GroupKFold (groups = match_id, shuffled, fixed seed).
    scheme="leave_team_out": leave-one-team-out (groups = defending team ``team_ids``); the opponent's defending
      rows from the same matches may stay in training, but none of the test team's defending rows do
      (a stricter check would drop those matches entirely).
    In every fold C is chosen inside the training fold only.
    Returns (OOF probabilities (N,), list of folds [{"test_idx", "model", "C"}]).
    """
    y = np.asarray(y)
    if scheme == "group_kfold":
        splits = _group_kfold(5).split(X, y, match_ids)
    elif scheme == "leave_team_out":
        assert team_ids is not None
        splits = LeaveOneGroupOut().split(X, y, team_ids)
    else:
        raise ValueError(scheme)
    oof, folds = np.full(len(y), np.nan), []
    for tr, te in splits:
        model, C = fit_select_C(X.iloc[tr], y[tr], match_ids[tr], feature_set)
        oof[te] = model.predict_proba(X.iloc[te][FEATURE_SETS[feature_set]])[:, 1]
        folds.append({"test_idx": te, "model": model, "C": C})
    assert not np.isnan(oof).any()
    return oof, folds


# ------------------------------------------------------------------ metrics
def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    """Log-loss, Brier score and ROC-AUC (y binary, p probability of the positive class)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return {"logloss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p)),
            "auc": float(roc_auc_score(y, p))}


def cluster_bootstrap(y: np.ndarray, p0: np.ndarray, p1: np.ndarray, groups: np.ndarray,
                      B: int = 2000, seed: int = SEED) -> dict:
    """Match-level cluster bootstrap (matches drawn with replacement; fixed seed) on fixed predictions.

    For every metric: point estimate and 95% percentile interval for M0, M1 and the paired difference M1 - M0.
    A negative difference favours M1 for log-loss/Brier, a positive one for AUC.
    """
    y, p0, p1, groups = map(np.asarray, (y, p0, p1, groups))
    ug = np.unique(groups)
    idx = [np.flatnonzero(groups == g) for g in ug]
    rng = np.random.default_rng(seed)
    names = ["logloss", "brier", "auc"]
    boot = {m: {"M0": np.empty(B), "M1": np.empty(B)} for m in names}
    for b in range(B):
        take = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
        yb = y[take]
        for key, p in (("M0", p0), ("M1", p1)):
            r = metrics(yb, p[take])
            for m in names:
                boot[m][key][b] = r[m]
    out = {}
    for m in names:
        pt0, pt1 = metrics(y, p0)[m], metrics(y, p1)[m]
        d = boot[m]["M1"] - boot[m]["M0"]
        out[m] = {
            "M0": {"point": pt0, "lo": float(np.percentile(boot[m]["M0"], 2.5)), "hi": float(np.percentile(boot[m]["M0"], 97.5))},
            "M1": {"point": pt1, "lo": float(np.percentile(boot[m]["M1"], 2.5)), "hi": float(np.percentile(boot[m]["M1"], 97.5))},
            "delta_M1_minus_M0": {"point": pt1 - pt0, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5))},
        }
    return out


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Equal-count decile calibration table from OOF predictions: n, mean prediction, observed rate."""
    d = pd.DataFrame({"y": y, "p": p})
    d["decile"] = pd.qcut(d.p.rank(method="first"), bins, labels=False) + 1
    g = d.groupby("decile").agg(n=("y", "size"), mean_pred=("p", "mean"), obs_rate=("y", "mean"), n_pos=("y", "sum"))
    g["se_obs"] = np.sqrt(g.obs_rate * (1 - g.obs_rate) / g.n)
    return g.reset_index()


def coefficient_table(X: pd.DataFrame, y: np.ndarray, match_ids: np.ndarray, feature_set: str,
                      B: int = 300, seed: int = SEED) -> pd.DataFrame:
    """Standardised coefficients of a model fitted on all data (descriptive, NOT an evaluation).

    C is chosen by inner GroupKFold on all data; 95% intervals from a match-level cluster bootstrap (B refits,
    C fixed). Spline columns are basis-function coefficients and are not interpretable on their own.
    """
    y = np.asarray(y)
    model, C = fit_select_C(X, y, match_ids, feature_set)
    names = model.named_steps["prep"].get_feature_names_out()
    coef = model.named_steps["clf"].coef_[0]
    ug = np.unique(match_ids)
    idx = [np.flatnonzero(match_ids == g) for g in ug]
    rng = np.random.default_rng(seed)
    Xs = X[FEATURE_SETS[feature_set]]
    draws = []
    for _ in range(B):
        take = np.concatenate([idx[i] for i in rng.integers(0, len(ug), len(ug))])
        m = build_pipeline(feature_set, C)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(Xs.iloc[take], y[take])
        draws.append(m.named_steps["clf"].coef_[0])
    draws = np.array(draws)
    return pd.DataFrame({"model": feature_set, "feature": names, "coef": coef, "odds_ratio_per_sd": np.exp(coef),
                         "ci_lo": np.percentile(draws, 2.5, axis=0), "ci_hi": np.percentile(draws, 97.5, axis=0),
                         "C": C, "intercept": model.named_steps["clf"].intercept_[0]})


def fit_on_match_halves(X: pd.DataFrame, y: np.ndarray, match_ids: np.ndarray, feature_set: str, C: float,
                        seed: int = SEED) -> tuple[Pipeline, Pipeline]:
    """Split the training matches at random (fixed seed) into two disjoint halves; fit one model per half (same C).

    Used for the selection-bias correction: one half-model picks the best shift, the other measures it.
    Returns (model_A, model_B); each is noisier than the full model (half the data).
    """
    y = np.asarray(y)
    ug = np.random.default_rng(seed).permutation(np.unique(match_ids))
    half = set(ug[: len(ug) // 2])
    in_a = np.array([m in half for m in match_ids])
    models = []
    for mask in (in_a, ~in_a):
        m = build_pipeline(feature_set, C)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(X[FEATURE_SETS[feature_set]][mask], y[mask])
        models.append(m)
    return models[0], models[1]


# ------------------------------------------------------------------ other model families (for agreement checks)
def make_tree_model(kind: str, seed: int = SEED) -> Pipeline:
    """Random forest (``"rf"``) or gradient boosting (``"hgb"``) on the M1 features, fixed hyper-parameters.

    Used to compare model families.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

    num = LB.CONTEXT_SPLINE + LB.CONTEXT_ORDINAL + LB.GEOMETRY_FEATURES
    prep = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), LB.CONTEXT_CATEGORICAL)])
    if kind == "rf":
        clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt", n_jobs=-1, random_state=seed)
    elif kind == "hgb":
        clf = HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=50, l2_regularization=1.0,
                                             max_iter=400, early_stopping=True, random_state=seed)
    else:
        raise ValueError(f"kind must be 'rf' or 'hgb', got {kind!r}")
    return Pipeline([("prep", prep), ("clf", clf)])
