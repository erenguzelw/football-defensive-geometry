"""End-to-end preparation of the analysis table: events + tracking -> samples -> features."""
from __future__ import annotations

import pandas as pd

from . import extended as E
from . import linebreak as LB


def build_dataset(verbose: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (table with all features and the label, player snapshots, coverage counts)."""
    samples, _, coverage = LB.build_samples(verbose=verbose)
    snap = E.build_snapshots(samples, verbose=verbose)
    features = E.extended_features(samples, snap)
    return pd.concat([samples.reset_index(drop=True), features], axis=1), snap, coverage
