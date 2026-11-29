"""Przetwarzanie cech – wszystko w postaci transformatorów sklearn.

Każdy krok uczony na danych (kwantyle, imputacja, wybór cech do kombinacji) jest
częścią Pipeline, więc w walidacji krzyżowej jest dopasowywany WYŁĄCZNIE na foldzie
treningowym. To podstawowa ochrona przed przeciekiem informacji z walidacji/testu.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from . import config as C


def make_linear_preprocessor(add_indicators: bool = True, seed: int = C.SEED) -> ColumnTransformer:
    """Preprocessing dla modeli wrażliwych na skalę (logit, MLP).

    1. QuantileTransformer -> rozkład normalny: wskaźniki finansowe mają ekstremalne
       wartości (dzielenie przez mianownik bliski zeru, skośność |γ| ~ 50); transformacja
       rangowa jest monotoniczna i odporna na outliery. Braki (NaN) są pomijane przy
       dopasowaniu i zachowywane przy transformacji.
    2. Imputacja stałą 0 = mediana w przestrzeni po transformacji.
    3. Wskaźniki braków (MissingIndicator) – brak danych bywa informacją (patrz EDA).
    """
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


class RatioCombiner(TransformerMixin, BaseEstimator):
    """Jawne kombinacje wskaźników: ilorazy i iloczyny par z `top_k` najsilniejszych cech.

    Wybór `top_k` cech (wg jednowymiarowego AUC) odbywa się w `fit`, czyli w CV tylko na
    foldzie treningowym. Dla top_k = 10 powstaje 45 par × len(ops) nowych cech.
    Inspiracja: „synthetic features” w Zięba, Tomczak & Tomczak (2016).
    """

    def __init__(self, top_k: int = 10, ops: tuple = ("div", "mul")):
        self.top_k = top_k
        self.ops = ops

    def fit(self, X, y):
        X = pd.DataFrame(X).copy()
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.selected_ = list(univariate_auc(X, np.asarray(y)).index[: self.top_k])
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        new = {}
        for a, b in itertools.combinations(self.selected_, 2):
            if "div" in self.ops:
                with np.errstate(divide="ignore", invalid="ignore"):
                    new[f"{a}_div_{b}"] = X[a] / X[b]
            if "mul" in self.ops:
                new[f"{a}_mul_{b}"] = X[a] * X[b]
        extra = pd.DataFrame(new, index=X.index).replace([np.inf, -np.inf], np.nan)
        return pd.concat([X, extra], axis=1)

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_)
        for a, b in itertools.combinations(self.selected_, 2):
            if "div" in self.ops:
                names.append(f"{a}_div_{b}")
            if "mul" in self.ops:
                names.append(f"{a}_mul_{b}")
        return np.asarray(names, dtype=object)


def missing_indicators(X: pd.DataFrame) -> pd.DataFrame:
    """Macierz 0/1: czy wskaźnik jest brakujący (do testu „braki jako sygnał”)."""
    return X.isna().astype(float).add_prefix("missing_")


def altman_zprime(X: pd.DataFrame) -> pd.Series:
    """Z' Altmana (1983, spółki niepubliczne) ze STAŁYMI wagami z literatury."""
    return sum(w * X[c] for c, w in C.ALTMAN_ZPRIME_COEF.items())
