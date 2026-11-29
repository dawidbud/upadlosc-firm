"""Specyfikacje modeli, przestrzenie hiperparametrów i procedura strojenia."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import altman_zprime, make_linear_preprocessor

# Kolejność i etykiety modeli w tabelach i na wykresach
MODEL_LABELS = {
    "dummy": "Dummy (częstość klasy)",
    "altman_z": "Altman Z′ (stałe wagi)",
    "logit_altman": "Logit – 5 wskaźników Altmana (benchmark)",
    "logit_all": "Logit – 64 wskaźniki",
    "tree": "Drzewo decyzyjne",
    "rf": "Random Forest",
    "xgb": "XGBoost",
    "mlp": "MLP (sieć neuronowa)",
    "logit_all_comb": "Logit – 64 + kombinacje",
    "xgb_comb": "XGBoost + kombinacje",
}
BENCHMARK = "logit_altman"


class AltmanZPrimeClassifier(ClassifierMixin, BaseEstimator):
    """Z' Altmana ze stałymi wagami; uczona jest tylko kalibracja (logit na samym Z').

    Dzięki temu klasyczny model jest „zwykłym” klasyfikatorem sklearn (predict_proba),
    a jego wagi nie są dopasowywane do naszych danych – to czysty benchmark z literatury.
    """

    def fit(self, X, y):
        z = altman_zprime(pd.DataFrame(X))
        self.z_median_ = float(np.nanmedian(z))
        # Z' ma ekstremalne wartości (np. X8 przy zobowiązaniach bliskich zeru) – do kalibracji
        # przycinamy je do percentyli 1–99 treningu; ranking firm się nie zmienia.
        self.z_lo_, self.z_hi_ = (float(v) for v in np.nanpercentile(z, [1, 99]))
        z = self._prep(z)
        self.z_mean_, self.z_std_ = z.mean(), z.std() + 1e-12
        self.calibrator_ = LogisticRegression().fit((z - self.z_mean_) / self.z_std_, y)
        self.classes_ = self.calibrator_.classes_
        return self

    def _prep(self, z):
        return z.fillna(self.z_median_).clip(self.z_lo_, self.z_hi_).to_numpy().reshape(-1, 1)

    def predict_proba(self, X):
        z = self._prep(altman_zprime(pd.DataFrame(X)))
        return self.calibrator_.predict_proba((z - self.z_mean_) / self.z_std_)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@dataclass
class ModelSpec:
    name: str
    estimator: Any
    param_distributions: dict | None = None
    n_iter: int = 0
    features: list[str] | None = None  # None = wszystkie 64 wskaźniki
    search_n_jobs: int = -1  # dla RF/XGB równoległość jest w samym modelu
    notes: str = ""

    @property
    def label(self) -> str:
        return MODEL_LABELS.get(self.name, self.name)

    def select(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.features] if self.features else X


def _xgb_classifier(**kwargs):
    from xgboost import XGBClassifier  # import lokalny: komunikat o braku pakietu tylko gdy potrzebny

    params = dict(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=C.SEED,
    )
    params.update(kwargs)
    return XGBClassifier(**params)


def build_specs(y_train: np.ndarray) -> dict[str, ModelSpec]:
    """Benchmarki i modele wymagane w projekcie (+ przestrzenie strojenia)."""
    neg_pos = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    lin_params = {"clf__C": loguniform(1e-3, 1e2), "clf__class_weight": [None, "balanced"]}
    specs = {
        "dummy": ModelSpec("dummy", DummyClassifier(strategy="prior"), notes="punkt odniesienia: brak modelu"),
        "altman_z": ModelSpec(
            "altman_z",
            AltmanZPrimeClassifier(),
            features=C.ALTMAN_FEATURES,
            notes="klasyczny model ze stałymi wagami, bez strojenia",
        ),
        "logit_altman": ModelSpec(
            "logit_altman",
            Pipeline([("pre", make_linear_preprocessor()), ("clf", LogisticRegression(max_iter=5000))]),
            lin_params,
            C.N_ITER["logit"],
            features=C.ALTMAN_FEATURES,
            notes="BENCHMARK: liniowa kombinacja 5 klasycznych wskaźników",
        ),
        "logit_all": ModelSpec(
            "logit_all",
            Pipeline([("pre", make_linear_preprocessor()), ("clf", LogisticRegression(max_iter=5000))]),
            lin_params,
            C.N_ITER["logit"],
            notes="liniowa kombinacja wszystkich 64 wskaźników",
        ),
        "tree": ModelSpec(
            "tree",
            DecisionTreeClassifier(random_state=C.SEED),  # natywna obsługa NaN (sklearn >= 1.4)
            {
                "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
                "min_samples_leaf": randint(1, 100),
                "criterion": ["gini", "entropy"],
                "class_weight": [None, "balanced"],
                "ccp_alpha": [0.0, 1e-4, 1e-3, 3e-3],
            },
            C.N_ITER["tree"],
            notes="pojedyncze drzewo – interpretowalne reguły, wysoka wariancja",
        ),
        "rf": ModelSpec(
            "rf",
            RandomForestClassifier(n_estimators=C.RF_N_ESTIMATORS, n_jobs=-1, random_state=C.SEED),
            {
                "max_features": ["sqrt", 0.2, 0.35, 0.5],
                "min_samples_leaf": [1, 2, 4, 8, 16],
                "max_depth": [None, 8, 16],
                "class_weight": [None, "balanced_subsample"],
                "max_samples": [None, 0.7],
            },
            C.N_ITER["rf"],
            search_n_jobs=1,
            notes="bagging drzew – nieliniowe kombinacje, niska wariancja",
        ),
        "xgb": ModelSpec(
            "xgb",
            None,  # tworzony leniwie (import xgboost)
            {
                "n_estimators": randint(150, 900),
                "learning_rate": loguniform(0.01, 0.2),
                "max_depth": randint(2, 8),
                "min_child_weight": loguniform(0.5, 20),
                "subsample": uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.4, 0.6),
                "reg_lambda": loguniform(0.1, 20),
                "gamma": [0.0, 0.5, 1.0, 2.0],
                "scale_pos_weight": [1.0, float(np.sqrt(neg_pos)), neg_pos],
            },
            C.N_ITER["xgb"],
            search_n_jobs=1,
            notes="boosting – sekwencyjnie uczone interakcje, natywne NaN",
        ),
        "mlp": ModelSpec(
            "mlp",
            Pipeline(
                [
                    ("pre", make_linear_preprocessor()),
                    (
                        "clf",
                        MLPClassifier(
                            early_stopping=True,
                            validation_fraction=0.15,
                            n_iter_no_change=20,
                            max_iter=1000,
                            random_state=C.SEED,
                        ),
                    ),
                ]
            ),
            {
                "clf__hidden_layer_sizes": [(16,), (32,), (64,), (32, 16), (64, 32), (128, 64)],
                "clf__alpha": loguniform(1e-5, 1.0),
                "clf__learning_rate_init": loguniform(1e-4, 1e-2),
                "clf__batch_size": [64, 128, 256],
            },
            C.N_ITER["mlp"],
            notes="sieć neuronowa na cechach przekształconych kwantylowo",
        ),
    }
    return specs


def get_estimator(spec: ModelSpec):
    return _xgb_classifier() if spec.name == "xgb" and spec.estimator is None else spec.estimator


@dataclass
class TuningResult:
    name: str
    best_estimator: Any
    best_params: dict
    cv_pr_auc_mean: float
    cv_pr_auc_std: float
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    train_pr_auc_mean: float
    train_roc_auc_mean: float
    seconds: float
    cv_results: pd.DataFrame = field(repr=False, default=None)


def tune(spec: ModelSpec, X: pd.DataFrame, y: np.ndarray, splits: list, verbose: bool = True) -> TuningResult:
    """RandomizedSearchCV na zbiorze treningowym (stałe foldy grupowe), metryka: PR-AUC.

    Zwraca model z najlepszymi hiperparametrami dopasowany na CAŁYM zbiorze treningowym
    (refit) oraz statystyki CV najlepszej konfiguracji (także wyniki na foldach treningowych,
    do diagnozy przeuczenia).
    """
    Xs = spec.select(X)
    est = get_estimator(spec)
    t0 = time.time()
    scoring = {"pr_auc": "average_precision", "roc_auc": "roc_auc"}
    if spec.param_distributions:
        search = RandomizedSearchCV(
            est,
            spec.param_distributions,
            n_iter=spec.n_iter,
            scoring=scoring,
            refit="pr_auc",
            cv=splits,
            n_jobs=spec.search_n_jobs,
            random_state=C.SEED,
            return_train_score=True,
            error_score="raise",
        )
        search.fit(Xs, y)
        res = pd.DataFrame(search.cv_results_)
        best = search.best_index_
        best_est, best_params = search.best_estimator_, search.best_params_
    else:  # modele bez hiperparametrów: tylko ocena CV + dopasowanie na całym treningu
        from sklearn.model_selection import cross_validate

        cvres = cross_validate(est, Xs, y, cv=splits, scoring=scoring, return_train_score=True)
        res = pd.DataFrame(
            {
                "mean_test_pr_auc": [cvres["test_pr_auc"].mean()],
                "std_test_pr_auc": [cvres["test_pr_auc"].std()],
                "mean_test_roc_auc": [cvres["test_roc_auc"].mean()],
                "std_test_roc_auc": [cvres["test_roc_auc"].std()],
                "mean_train_pr_auc": [cvres["train_pr_auc"].mean()],
                "mean_train_roc_auc": [cvres["train_roc_auc"].mean()],
            }
        )
        best = 0
        best_est, best_params = clone(est).fit(Xs, y), {}
    seconds = time.time() - t0
    r = res.iloc[best]
    out = TuningResult(
        spec.name,
        best_est,
        {k: (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()},
        float(r["mean_test_pr_auc"]),
        float(r["std_test_pr_auc"]),
        float(r["mean_test_roc_auc"]),
        float(r["std_test_roc_auc"]),
        float(r["mean_train_pr_auc"]),
        float(r["mean_train_roc_auc"]),
        seconds,
        res,
    )
    if verbose:
        print(
            f"{spec.label:45s} CV PR-AUC {out.cv_pr_auc_mean:.3f} ± {out.cv_pr_auc_std:.3f} | "
            f"ROC-AUC {out.cv_roc_auc_mean:.3f} | train PR-AUC {out.train_pr_auc_mean:.3f} | {seconds:5.0f} s"
        )
    return out


def oof_predict(estimator, X: pd.DataFrame, y: np.ndarray, splits: list) -> np.ndarray:
    """Predykcje out-of-fold na zbiorze treningowym (do wyboru progu decyzji bez dotykania testu)."""
    return cross_val_predict(clone(estimator), X, y, cv=splits, method="predict_proba")[:, 1]


# --------------------------------------------------------------------------------------
# Zapis / odczyt modeli (estymator + lista cech wejściowych)
# --------------------------------------------------------------------------------------
def save_model(name: str, estimator, features: list[str] | None) -> None:
    import joblib

    joblib.dump({"estimator": estimator, "features": features, "label": MODEL_LABELS.get(name, name)},
                C.MODELS_DIR / f"{name}.joblib")


def load_model(name: str) -> dict:
    import joblib

    path = C.MODELS_DIR / f"{name}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Brak {path} – uruchom najpierw notatnik 02_modele_i_walidacja.ipynb")
    return joblib.load(path)


def predict_proba(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    Xs = X[bundle["features"]] if bundle["features"] else X
    return bundle["estimator"].predict_proba(Xs)[:, 1]
