"""Przetwarzanie cech – wszystko w postaci transformatorów sklearn."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from . import config as C


def make_linear_preprocessor(add_indicators: bool = True, seed: int = C.SEED) -> ColumnTransformer:
    """Preprocessing dla modeli wrażliwych na skalę (logit, MLP)."""
    numeric = Pipeline(
        [
            ("quantile", QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=seed)),
            ("impute", SimpleImputer(strategy="constant", fill_value=0.0)),
        ]
    )
    selector = make_column_selector(dtype_include=np.number)
    transformers = [("num", numeric, selector)]
    if add_indicators:
        transformers.append(("miss", MissingIndicator(features="missing-only", error_on_new=False), selector))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def univariate_auc(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """Siła dyskryminacyjna pojedynczych wskaźników: max(AUC, 1 − AUC) na obserwacjach bez braków."""
    out = {}
    for c in X.columns:
        m = X[c].notna().to_numpy()
        if m.sum() < 10 or len(np.unique(y[m])) < 2:
            continue
        auc = roc_auc_score(y[m], X.loc[m, c])
        out[c] = max(auc, 1 - auc)
    return pd.Series(out).sort_values(ascending=False)


def missing_indicators(X: pd.DataFrame) -> pd.DataFrame:
    """Macierz 0/1: czy wskaźnik jest brakujący (do testu „braki jako sygnał”)."""
    return X.isna().astype(float).add_prefix("missing_")


def altman_zprime(X: pd.DataFrame) -> pd.Series:
    """Z' Altmana (1983, spółki niepubliczne) ze STAŁYMI wagami z literatury."""
    return sum(w * X[c] for c, w in C.ALTMAN_ZPRIME_COEF.items())
