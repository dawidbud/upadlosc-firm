"""Ścieżki, seed i założenia projektu."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED = 42

# BANKRUPTCY_FAST=1 - mniej iteracji strojenia i bootstrapu (do testów)
FAST = os.environ.get("BANKRUPTCY_FAST", "0") == "1"


def set_seed(seed: int = SEED) -> None:
    """Ustawia ziarno losowości dla `random` i `numpy`."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
SPLIT_FILE = ROOT / "data" / "split_5year.csv"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"

for _d in (DATA_RAW, MODELS_DIR, FIG_DIR, RES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

UCI_URL = "https://archive.ics.uci.edu/static/public/365/polish+companies+bankruptcy+data.zip"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data"
UCI_DOI = "https://doi.org/10.24432/C5F600"

# liczności z opisu UCI: (obserwacje, upadłe)
EXPECTED_COUNTS = {
    1: (7027, 271),
    2: (10173, 400),
    3: (10503, 495),
    4: (9792, 515),
    5: (5910, 410),
}

# plik kYear -> upadłość po (6 - k) latach
HORIZON_YEARS = {k: 6 - k for k in range(1, 6)}

MAIN_YEAR = 5  # horyzont 1 rok
TARGET = "class"
FEATURES = [f"Attr{i}" for i in range(1, 65)]

# wskaźniki z modelu Altmana Z' (1983)
ALTMAN_FEATURES = ["Attr3", "Attr6", "Attr7", "Attr8", "Attr9"]
ALTMAN_ZPRIME_COEF = {"Attr3": 0.717, "Attr6": 0.847, "Attr7": 3.107, "Attr8": 0.420, "Attr9": 0.998}

N_SPLITS_HOLDOUT = 5  # 1/5 danych na test
N_SPLITS_CV = 5
SCORING_MAIN = "average_precision"  # PR-AUC

N_ITER = (
    {"logit": 6, "tree": 10, "rf": 4, "xgb": 8, "mlp": 6}
    if FAST
    else {"logit": 20, "tree": 40, "rf": 20, "xgb": 40, "mlp": 25}
)
RF_N_ESTIMATORS = 150 if FAST else 300
N_BOOTSTRAP = 200 if FAST else 1000

EAD_PLN = 1_000_000
LGD = 0.40  # F-IRB, BCBS CRE32.6
MARGIN = 0.05

COST_FN = LGD * EAD_PLN  # kredyt dla firmy, która upadnie
COST_FP = MARGIN * EAD_PLN  # odmowa zdrowej firmie
# próg teoretyczny (dla skalibrowanych PD)
THEORETICAL_THRESHOLD = COST_FP / (COST_FP + COST_FN)
