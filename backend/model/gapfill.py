"""Filling the information gaps the model is told about.

Two kinds of missing value, filled differently on purpose:

  * A lookup-derived number that did not arrive (domain age, days to expiry,
    address count, mail records). Filling these with the training median puts
    every failed lookup at a plausible-looking value and lets the trees carve
    odd regions around that spike; on the live test set it made very old
    domains look like phishing. They are filled with -1 instead, a value no
    real observation can take, so a tree can separate "we never found out"
    from any real age or count.

  * Everything else is filled with the training median, as before.

`statistics_` holds the fill value per column in feature order, so the SHAP
reference row means the same thing it always did.
"""

import numpy as np


SENTINEL_FEATURES = ("domain_age_days", "days_to_expiry", "dns_a_count", "dns_has_mx")
SENTINEL_VALUE = -1.0


class GapImputer:
    def __init__(self, sentinel_features=SENTINEL_FEATURES, sentinel_value=SENTINEL_VALUE):
        self.sentinel_features = tuple(sentinel_features)
        self.sentinel_value = sentinel_value

    def fit(self, X, y=None):
        # read the column names before converting, or they are lost
        names = [str(c) for c in getattr(X, "columns", [])]
        self.feature_names_in_ = np.array(names, dtype=object)
        X = np.asarray(X, dtype=float)
        self.statistics_ = []
        for i in range(X.shape[1]):
            name = names[i] if i < len(names) else ""
            if name in self.sentinel_features:
                self.statistics_.append(self.sentinel_value)
            else:
                column = X[:, i]
                self.statistics_.append(float(np.nanmedian(column)) if not np.all(np.isnan(column)) else 0.0)
        self.statistics_ = np.asarray(self.statistics_, dtype=float)
        return self

    def transform(self, X):
        values = np.array(X, dtype=float, copy=True)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        names = list(getattr(X, "columns", []))
        for i in range(values.shape[1]):
            column = values[:, i]
            missing = np.isnan(column)
            if missing.any():
                column[missing] = self.statistics_[i]
            values[:, i] = column
        return values

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
