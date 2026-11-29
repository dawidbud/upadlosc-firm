"""Pobieranie, wczytywanie i podział danych Polish Companies Bankruptcy (UCI, id 365)."""
from __future__ import annotations

import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C

# --------------------------------------------------------------------------------------
# Słownik cech (tłumaczenie definicji X1–X64 z dokumentacji UCI)
# --------------------------------------------------------------------------------------
FEATURE_DESCRIPTIONS_PL = {
    "Attr1": "zysk netto / aktywa ogółem",
    "Attr2": "zobowiązania ogółem / aktywa ogółem",
    "Attr3": "kapitał obrotowy / aktywa ogółem",
    "Attr4": "aktywa obrotowe / zobowiązania krótkoterminowe",
    "Attr5": "[(środki pieniężne + krótkoterm. pap. wart. + należności − zobow. krótkoterm.) / (koszty operacyjne − amortyzacja)] × 365",
    "Attr6": "zyski zatrzymane / aktywa ogółem",
    "Attr7": "EBIT / aktywa ogółem",
    "Attr8": "wartość księgowa kapitału własnego / zobowiązania ogółem",
    "Attr9": "przychody ze sprzedaży / aktywa ogółem",
    "Attr10": "kapitał własny / aktywa ogółem",
    "Attr11": "(zysk brutto + zyski nadzwyczajne + koszty finansowe) / aktywa ogółem",
    "Attr12": "zysk brutto / zobowiązania krótkoterminowe",
    "Attr13": "(zysk brutto + amortyzacja) / przychody ze sprzedaży",
    "Attr14": "(zysk brutto + odsetki) / aktywa ogółem",
    "Attr15": "(zobowiązania ogółem × 365) / (zysk brutto + amortyzacja)",
    "Attr16": "(zysk brutto + amortyzacja) / zobowiązania ogółem",
    "Attr17": "aktywa ogółem / zobowiązania ogółem",
    "Attr18": "zysk brutto / aktywa ogółem",
    "Attr19": "zysk brutto / przychody ze sprzedaży",
    "Attr20": "(zapasy × 365) / przychody ze sprzedaży",
    "Attr21": "przychody (rok n) / przychody (rok n−1)",
    "Attr22": "zysk z działalności operacyjnej / aktywa ogółem",
    "Attr23": "zysk netto / przychody ze sprzedaży",
    "Attr24": "zysk brutto (z 3 lat) / aktywa ogółem",
    "Attr25": "(kapitał własny − kapitał zakładowy) / aktywa ogółem",
    "Attr26": "(zysk netto + amortyzacja) / zobowiązania ogółem",
    "Attr27": "zysk z działalności operacyjnej / koszty finansowe",
    "Attr28": "kapitał obrotowy / aktywa trwałe",
    "Attr29": "logarytm aktywów ogółem",
    "Attr30": "(zobowiązania ogółem − środki pieniężne) / przychody ze sprzedaży",
    "Attr31": "(zysk brutto + odsetki) / przychody ze sprzedaży",
    "Attr32": "(zobowiązania bieżące × 365) / koszt sprzedanych produktów",
    "Attr33": "koszty operacyjne / zobowiązania krótkoterminowe",
    "Attr34": "koszty operacyjne / zobowiązania ogółem",
    "Attr35": "zysk ze sprzedaży / aktywa ogółem",
    "Attr36": "przychody ogółem / aktywa ogółem",
    "Attr37": "(aktywa obrotowe − zapasy) / zobowiązania długoterminowe",
    "Attr38": "kapitał stały / aktywa ogółem",
    "Attr39": "zysk ze sprzedaży / przychody ze sprzedaży",
    "Attr40": "(aktywa obrotowe − zapasy − należności) / zobowiązania krótkoterminowe",
    "Attr41": "zobowiązania ogółem / ((zysk operacyjny + amortyzacja) × (12/365))",
    "Attr42": "zysk z działalności operacyjnej / przychody ze sprzedaży",
    "Attr43": "rotacja należności + rotacja zapasów (w dniach)",
    "Attr44": "(należności × 365) / przychody ze sprzedaży",
    "Attr45": "zysk netto / zapasy",
    "Attr46": "(aktywa obrotowe − zapasy) / zobowiązania krótkoterminowe",
    "Attr47": "(zapasy × 365) / koszt sprzedanych produktów",
    "Attr48": "EBITDA (zysk operacyjny − amortyzacja) / aktywa ogółem",
    "Attr49": "EBITDA (zysk operacyjny − amortyzacja) / przychody ze sprzedaży",
    "Attr50": "aktywa obrotowe / zobowiązania ogółem",
    "Attr51": "zobowiązania krótkoterminowe / aktywa ogółem",
    "Attr52": "(zobowiązania krótkoterminowe × 365) / koszt sprzedanych produktów",
    "Attr53": "kapitał własny / aktywa trwałe",
    "Attr54": "kapitał stały / aktywa trwałe",
    "Attr55": "kapitał obrotowy (wartość bezwzględna)",
    "Attr56": "(przychody − koszt sprzedanych produktów) / przychody",
    "Attr57": "(aktywa obrotowe − zapasy − zobow. krótkoterm.) / (przychody − zysk brutto − amortyzacja)",
    "Attr58": "koszty ogółem / przychody ogółem",
    "Attr59": "zobowiązania długoterminowe / kapitał własny",
    "Attr60": "przychody ze sprzedaży / zapasy",
    "Attr61": "przychody ze sprzedaży / należności",
    "Attr62": "(zobowiązania krótkoterminowe × 365) / przychody ze sprzedaży",
    "Attr63": "przychody ze sprzedaży / zobowiązania krótkoterminowe",
    "Attr64": "przychody ze sprzedaży / aktywa trwałe",
}

# Grupy ekonomiczne – używane w EDA i interpretacji
FEATURE_GROUPS_PL = {
    "rentowność": [1, 6, 7, 11, 13, 14, 18, 19, 22, 23, 24, 31, 35, 39, 42, 45, 48, 49, 56],
    "zadłużenie i struktura kapitału": [2, 8, 10, 17, 25, 38, 51, 53, 54, 59],
    "płynność": [3, 4, 5, 28, 37, 40, 46, 50, 57],
    "obsługa długu i przepływy": [12, 15, 16, 26, 27, 30, 41],
    "sprawność (rotacja, koszty)": [9, 20, 32, 33, 34, 36, 43, 44, 47, 52, 58, 60, 61, 62, 63, 64],
    "wielkość i dynamika": [21, 29, 55],
}


def feature_group(col: str) -> str:
    n = int(col.replace("Attr", ""))
    for group, ids in FEATURE_GROUPS_PL.items():
        if n in ids:
            return group
    return "inne"


def display_name(col: str, width: int = 46) -> str:
    """Krótka etykieta do wykresów, np. 'X27 zysk z działalności operacyjnej / koszty fin…'."""
    if not col.startswith("Attr"):
        # cechy syntetyczne, np. Attr27_div_Attr46 -> X27 / X46
        return (
            col.replace("Attr", "X").replace("_div_", " / ").replace("_mul_", " × ").replace("missing_", "brak: ")
        )
    label = f"X{col[4:]} {FEATURE_DESCRIPTIONS_PL.get(col, '')}"
    return label if len(label) <= width else label[: width - 1] + "…"


def feature_dictionary() -> pd.DataFrame:
    """Tabela: kolumna, symbol X, definicja, grupa ekonomiczna."""
    return pd.DataFrame(
        {
            "kolumna": C.FEATURES,
            "symbol": [f"X{i}" for i in range(1, 65)],
            "definicja": [FEATURE_DESCRIPTIONS_PL[c] for c in C.FEATURES],
            "grupa": [feature_group(c) for c in C.FEATURES],
        }
    )


# --------------------------------------------------------------------------------------
# Pobieranie i wczytywanie
# --------------------------------------------------------------------------------------
def _arff_path(year: int) -> Path:
    return C.DATA_RAW / f"{year}year.arff"


def _extract_arff(zf: zipfile.ZipFile, dest: Path) -> list[str]:
    """Wyciąga pliki kYear.arff (obsługuje także zagnieżdżone archiwa ZIP)."""
    found = []
    for name in zf.namelist():
        base = Path(name).name
        if re.fullmatch(r"[1-5]year\.arff", base):
            (dest / base).write_bytes(zf.read(name))
            found.append(base)
        elif base.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(zf.read(name))) as inner:
                found += _extract_arff(inner, dest)
    return found


def download_data(force: bool = False, url: str = C.UCI_URL) -> None:
    """Pobiera archiwum z UCI i rozpakowuje 5 plików ARFF do data/raw/."""
    if not force and all(_arff_path(k).exists() for k in range(1, 6)):
        return
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    print(f"Pobieram dane z {url} …")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp:
            payload = resp.read()
    except Exception as exc:  # pragma: no cover - zależne od sieci
        raise RuntimeError(
            "Nie udało się pobrać danych automatycznie. Pobierz ręcznie archiwum ze strony\n"
            f"  {C.UCI_PAGE}\n"
            f"i umieść pliki 1year.arff … 5year.arff w katalogu {C.DATA_RAW}"
        ) from exc
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        found = _extract_arff(zf, C.DATA_RAW)
    missing = {f"{k}year.arff" for k in range(1, 6)} - set(found)
    if missing:
        raise RuntimeError(f"W archiwum brakuje plików: {sorted(missing)}")
    print("Zapisano:", ", ".join(sorted(found)))


def load_year(year: int, auto_download: bool = True) -> pd.DataFrame:
    """Wczytuje plik `{year}year.arff` jako DataFrame: Attr1..Attr64 (float) + class (int 0/1)."""
    path = _arff_path(year)
    if not path.exists():
        if not auto_download:
            raise FileNotFoundError(path)
        download_data()
    raw, _meta = arff.loadarff(str(path))
    df = pd.DataFrame(raw)
    df[C.TARGET] = df[C.TARGET].map(lambda v: int(v.decode() if isinstance(v, bytes) else v)).astype(int)
    df[C.FEATURES] = df[C.FEATURES].astype(float)
    return df[C.FEATURES + [C.TARGET]]


def validate_counts(df: pd.DataFrame, year: int) -> None:
    """Sprawdza zgodność liczności z dokumentacją UCI (ochrona przed złym/ uszkodzonym plikiem)."""
    n_exp, pos_exp = C.EXPECTED_COUNTS[year]
    n, pos = len(df), int(df[C.TARGET].sum())
    if (n, pos) != (n_exp, pos_exp):
        raise ValueError(f"{year}year.arff: {n} obs. / {pos} upadłych, oczekiwano {n_exp} / {pos_exp}")


def load_all(validate: bool = True) -> dict[int, pd.DataFrame]:
    out = {}
    for k in range(1, 6):
        df = load_year(k)
        if validate:
            validate_counts(df, k)
        out[k] = df
    return out


def overview_table(frames: dict[int, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for k, df in frames.items():
        rows.append(
            {
                "plik": f"{k}year.arff",
                "wskaźniki z roku okresu prognozy": k,
                "horyzont do etykiety [lata]": C.HORIZON_YEARS[k],
                "obserwacje": len(df),
                "upadłe": int(df[C.TARGET].sum()),
                "% upadłych": round(100 * df[C.TARGET].mean(), 2),
                "% wierszy z brakiem": round(100 * df[C.FEATURES].isna().any(axis=1).mean(), 1),
                "zduplikowane wiersze": int(df[C.FEATURES].duplicated().sum()),
            }
        )
    return pd.DataFrame(rows).set_index("plik")


# --------------------------------------------------------------------------------------
# Grupy i podział
# --------------------------------------------------------------------------------------
def row_groups(X: pd.DataFrame) -> np.ndarray:
    """Identyfikator grupy = identyczny wektor cech.

    Zbiór nie zawiera ID firm, ale zawiera zduplikowane rekordy. Wspólny identyfikator
    gwarantuje, że duplikaty trafią zawsze do tego samego foldu (brak przecieku
    „ta sama obserwacja w treningu i teście”).
    """
    hashes = pd.util.hash_pandas_object(X[C.FEATURES], index=False).to_numpy()
    codes, _ = pd.factorize(hashes)
    return codes


def make_split(df: pd.DataFrame, seed: int = C.SEED) -> pd.DataFrame:
    """Stratyfikowany podział grupowy: 1 z 5 foldów StratifiedGroupKFold = test (~20%)."""
    groups = row_groups(df)
    sgkf = StratifiedGroupKFold(n_splits=C.N_SPLITS_HOLDOUT, shuffle=True, random_state=seed)
    _train_idx, test_idx = next(sgkf.split(df[C.FEATURES], df[C.TARGET], groups))
    split = pd.DataFrame({"row_id": np.arange(len(df)), "group_id": groups, "set": "train"})
    split.loc[test_idx, "set"] = "test"
    return split


def load_main_split(seed: int = C.SEED, save_if_missing: bool = True):
    """Zwraca (X_train, X_test, y_train, y_test, groups_train) dla pliku głównego (5year).

    Podział jest zapisywany w data/split_5year.csv, żeby wszystkie notatniki
    (i wszyscy członkowie zespołu) pracowali na identycznym zbiorze testowym.
    """
    df = load_year(C.MAIN_YEAR)
    validate_counts(df, C.MAIN_YEAR)
    if C.SPLIT_FILE.exists():
        split = pd.read_csv(C.SPLIT_FILE)
        if len(split) != len(df):
            raise ValueError("Plik podziału nie pasuje do danych – usuń data/split_5year.csv i uruchom ponownie.")
    else:
        split = make_split(df, seed)
        if save_if_missing:
            split.to_csv(C.SPLIT_FILE, index=False)
    tr = split["set"].to_numpy() == "train"
    X, y = df[C.FEATURES], df[C.TARGET].to_numpy()
    return (
        X.loc[tr].reset_index(drop=True),
        X.loc[~tr].reset_index(drop=True),
        y[tr],
        y[~tr],
        split.loc[tr, "group_id"].to_numpy(),
    )


def cv_splits(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, seed: int = C.SEED) -> list:
    """Stałe foldy CV (StratifiedGroupKFold) – te same dla wszystkich modeli."""
    sgkf = StratifiedGroupKFold(n_splits=C.N_SPLITS_CV, shuffle=True, random_state=seed)
    return list(sgkf.split(X, y, groups))
