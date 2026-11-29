"""Centralna konfiguracja projektu: ścieżki, seed, parametry walidacji i założenia ekonomiczne.

Wszystkie notatniki importują stałe z tego pliku, więc zmiana założenia (np. LGD)
w jednym miejscu propaguje się na cały projekt.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------------------
# Reprodukowalność
# --------------------------------------------------------------------------------------
SEED = 42

# Tryb szybki (do testów): ustaw zmienną środowiskową BANKRUPTCY_FAST=1.
# Zmniejsza liczbę iteracji strojenia i powtórzeń bootstrapu – wyniki będą mniej dokładne.
FAST = os.environ.get("BANKRUPTCY_FAST", "0") == "1"


def set_seed(seed: int = SEED) -> None:
    """Ustawia ziarno losowości dla `random` i `numpy`.

    Modele (sklearn, XGBoost) dostają `random_state=SEED` jawnie w konstruktorach,
    a podziały CV są zapisywane / generowane deterministycznie.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# --------------------------------------------------------------------------------------
# Ścieżki
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
SPLIT_FILE = ROOT / "data" / "split_5year.csv"
MODELS_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "reports" / "results"

for _d in (DATA_RAW, MODELS_DIR, FIG_DIR, RES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------------
# Dane
# --------------------------------------------------------------------------------------
UCI_URL = "https://archive.ics.uci.edu/static/public/365/polish+companies+bankruptcy+data.zip"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data"
UCI_DOI = "https://doi.org/10.24432/C5F600"

# Oczekiwane liczności z opisu UCI: rok -> (liczba obserwacji, liczba upadłych)
EXPECTED_COUNTS = {
    1: (7027, 271),
    2: (10173, 400),
    3: (10503, 495),
    4: (9792, 515),
    5: (5910, 410),
}

# Plik "kYear" zawiera wskaźniki z k-tego roku okresu prognozy, a etykieta mówi,
# czy firma upadła po (6 - k) latach. Horyzont predykcji w latach:
HORIZON_YEARS = {k: 6 - k for k in range(1, 6)}

MAIN_YEAR = 5  # 5year.arff -> upadłość w ciągu 1 roku (12-miesięczne PD)
TARGET = "class"
FEATURES = [f"Attr{i}" for i in range(1, 65)]

# Benchmark: wskaźniki z modelu Altmana Z' (wersja dla spółek niepublicznych, 1983)
# T1 = kapitał obrotowy / aktywa (X3), T2 = zyski zatrzymane / aktywa (X6),
# T3 = EBIT / aktywa (X7), T4 = księgowa wartość kapitału własnego / zobowiązania (X8),
# T5 = przychody / aktywa (X9)
ALTMAN_FEATURES = ["Attr3", "Attr6", "Attr7", "Attr8", "Attr9"]
ALTMAN_ZPRIME_COEF = {"Attr3": 0.717, "Attr6": 0.847, "Attr7": 3.107, "Attr8": 0.420, "Attr9": 0.998}

# --------------------------------------------------------------------------------------
# Walidacja
# --------------------------------------------------------------------------------------
N_SPLITS_HOLDOUT = 5  # 1 z 5 grup-foldów = zbiór testowy (~20%)
N_SPLITS_CV = 5  # walidacja krzyżowa na zbiorze treningowym
SCORING_MAIN = "average_precision"  # PR-AUC: właściwa przy 7% klasy pozytywnej

N_ITER = (
    {"logit": 6, "tree": 10, "rf": 4, "xgb": 8, "mlp": 6}
    if FAST
    else {"logit": 20, "tree": 40, "rf": 20, "xgb": 40, "mlp": 25}
)
RF_N_ESTIMATORS = 150 if FAST else 300
N_BOOTSTRAP = 200 if FAST else 1000

# --------------------------------------------------------------------------------------
# Ekonomia decyzji kredytowej
# --------------------------------------------------------------------------------------
# Decyzja: bank przyznaje (predykcja 0) albo odrzuca / kieruje do analizy (predykcja 1)
# finansowanie obrotowe na 12 miesięcy.
EAD_PLN = 1_000_000  # ekspozycja na firmę (założenie ilustracyjne; wyniki skalują się liniowo)
LGD = 0.40  # Bazylea III, F-IRB: niezabezpieczone uprzywilejowane ekspozycje wobec
#             przedsiębiorstw niefinansowych (BCBS, CRE32.6)
MARGIN = 0.05  # utracony roczny dochód (marża odsetkowa + prowizje) z odrzuconej zdrowej firmy

COST_FN = LGD * EAD_PLN  # kredyt dla firmy, która upadnie (fałszywie negatywna)
COST_FP = MARGIN * EAD_PLN  # odrzucenie zdrowej firmy (fałszywie pozytywna)
# Próg optymalny dla skalibrowanych prawdopodobieństw: odrzuć, gdy PD > C_FP / (C_FP + C_FN)
THEORETICAL_THRESHOLD = COST_FP / (COST_FP + COST_FN)
