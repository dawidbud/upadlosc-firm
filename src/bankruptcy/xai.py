"""Wartości SHAP dla XGBoost i pomocnicze opisy słowne."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import FEATURE_DESCRIPTIONS_PL, display_name

# Krótkie komentarze ekonomiczne – drukowane automatycznie dla najważniejszych cech.
# (teoria analizy finansowej; kierunek wpływu w danych należy zawsze sprawdzić na wykresie SHAP)
ECONOMIC_NOTES_PL = {
    "Attr1": "ROA netto – podstawowa miara rentowności majątku.",
    "Attr2": "Wskaźnik zadłużenia ogólnego – im wyższy, tym mniejszy bufor kapitału własnego.",
    "Attr3": "Kapitał obrotowy / aktywa (składnik Z′ Altmana) – płynność strukturalna.",
    "Attr5": "Interwał obronny w dniach – na ile dni wystarczą płynne aktywa netto do pokrycia kosztów operacyjnych.",
    "Attr6": "Zyski zatrzymane / aktywa (Altman) – skumulowana historia rentowności, pośrednio „wiek” firmy.",
    "Attr7": "EBIT / aktywa (Altman) – rentowność operacyjna majątku.",
    "Attr8": "Kapitał własny / zobowiązania (Altman Z′) – bufor kapitałowy dla wierzycieli.",
    "Attr9": "Rotacja aktywów (Altman) – efektywność wykorzystania majątku.",
    "Attr11": "Rentowność aktywów przed kosztami finansowymi.",
    "Attr13": "(Zysk brutto + amortyzacja) / przychody – przybliżenie marży przepływów pieniężnych.",
    "Attr15": "Liczba dni potrzebna do spłaty zobowiązań z nadwyżki finansowej.",
    "Attr16": "(Zysk brutto + amortyzacja) / zobowiązania – zdolność obsługi długu z przepływów.",
    "Attr21": "Dynamika przychodów r/r – spadek sprzedaży zwykle poprzedza utratę płynności. Brak wartości oznacza "
    "brak przychodów z roku poprzedniego w bazie (nowa firma, przerwa w sprawozdawczości) – może być też artefaktem "
    "sposobu zbierania danych (patrz test w notatniku 05).",
    "Attr22": "Zysk operacyjny / aktywa – operacyjne ROA.",
    "Attr24": "Skumulowany zysk brutto z 3 lat / aktywa – trwałość rentowności; długotrwałe straty erodują kapitał.",
    "Attr25": "(Kapitał własny − kapitał zakładowy) / aktywa – zakumulowane wyniki; wartość ujemna = straty przejadły kapitał.",
    "Attr26": "(Zysk netto + amortyzacja) / zobowiązania – odwrotność okresu spłaty długu z przepływów.",
    "Attr27": "Pokrycie kosztów finansowych zyskiem operacyjnym (interest coverage). Niski lub ujemny = firma nie "
    "zarabia na obsługę długu – klasyczny sygnał zagrożenia. Brak wartości prawdopodobnie oznacza zerowe lub "
    "nieraportowane koszty finansowe (dzielenie przez zero).",
    "Attr29": "Wielkość firmy (logarytm aktywów) – większe firmy są zwykle bardziej zdywersyfikowane.",
    "Attr31": "(Zysk brutto + odsetki) / przychody – marża przed kosztem długu.",
    "Attr34": "Koszty operacyjne / zobowiązania – skala działalności względem długu; niska wartość = dług duży "
    "w relacji do obrotów.",
    "Attr35": "Zysk ze sprzedaży / aktywa – rentowność majątku z podstawowej działalności.",
    "Attr36": "Rotacja aktywów liczona przychodami ogółem.",
    "Attr39": "Marża na sprzedaży – wartość ujemna oznacza, że podstawowa działalność przynosi stratę.",
    "Attr40": "Wskaźnik płynności gotówkowej (natychmiastowej).",
    "Attr41": "Zobowiązania / roczna nadwyżka operacyjna – ile lat trwałaby spłata długu z przepływów.",
    "Attr42": "Marża operacyjna.",
    "Attr44": "Cykl ściągania należności w dniach – długi cykl zamraża gotówkę.",
    "Attr46": "Wskaźnik szybkiej płynności (quick ratio) – aktywa płynne bez zapasów na pokrycie zobowiązań bieżących.",
    "Attr48": "Zysk operacyjny − amortyzacja, odniesiony do aktywów (tak definiuje go UCI, mimo etykiety EBITDA).",
    "Attr54": "Kapitał stały / aktywa trwałe – „złota reguła bilansowa” finansowania majątku trwałego.",
    "Attr55": "Kapitał obrotowy w wartości bezwzględnej – łączy płynność ze skalą firmy.",
    "Attr56": "Marża brutto na sprzedaży.",
    "Attr58": "Koszty ogółem / przychody ogółem – wartość > 1 oznacza stratę.",
    "Attr60": "Rotacja zapasów.",
    "Attr61": "Rotacja należności – niska wartość oznacza wolne ściąganie należności.",
}


def economic_note(col: str) -> str:
    return ECONOMIC_NOTES_PL.get(col, "Brak gotowego komentarza – zinterpretuj na podstawie definicji wskaźnika.")


def xgb_shap_values(model, X: pd.DataFrame):
    """Dokładne wartości TreeSHAP liczone natywnie przez XGBoost (`pred_contribs=True`).

    To ten sam algorytm co `shap.TreeExplainer` (Lundberg i in., 2020), ale liczony przez
    bibliotekę XGBoost – odporny na niezgodności wersji xgboost/shap. Jednostka: log-odds.

    Zwraca (values [n × p], base_values [n], max_additivity_error).
    """
    import xgboost as xgb

    booster = model.get_booster()
    dm = xgb.DMatrix(X, missing=np.nan)
    contrib = booster.predict(dm, pred_contribs=True)
    values, base = contrib[:, :-1], contrib[:, -1]
    margin = booster.predict(dm, output_margin=True)
    err = float(np.max(np.abs(values.sum(axis=1) + base - margin)))
    return values, base, err


def make_explanation(values, base, X: pd.DataFrame, pretty: bool = True):
    import shap

    names = [display_name(c, 40) for c in X.columns] if pretty else list(X.columns)
    return shap.Explanation(values=values, base_values=base, data=X.to_numpy(), feature_names=names)


def shap_importance(values, X: pd.DataFrame) -> pd.DataFrame:
    imp = pd.DataFrame(
        {
            "cecha": X.columns,
            "etykieta": [display_name(c, 60) for c in X.columns],
            "średnie |SHAP|": np.abs(values).mean(axis=0),
        }
    ).sort_values("średnie |SHAP|", ascending=False)
    imp["ranking"] = np.arange(1, len(imp) + 1)
    return imp.reset_index(drop=True)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def describe_effect(values, X: pd.DataFrame, col: str, min_gap: float = 0.1) -> str:
    """Opis słowny wpływu cechy: siła, kierunek, kształt i efekt braków.

    Kierunek wyznaczamy z różnicy średniego SHAP między górnym a dolnym decylem wartości
    (wynik „netto”: co dzieje się z ryzykiem, gdy wskaźnik jest wysoki zamiast niski).
    Sam ρ Spearmana bywa mylący przy zależnościach niemonotonicznych (np. X27 – pokrycie
    kosztów finansowych, gdzie skrajnie ujemne wartości oznaczają duże straty, a wartości
    bliskie zera – mały dług), dlatego służy tylko do oceny, czy zależność jest monotoniczna.
    """
    j = list(X.columns).index(col)
    v, x = values[:, j], X[col].to_numpy()
    rank = int((np.abs(values).mean(0) > np.abs(v).mean()).sum()) + 1
    obs = ~np.isnan(x)
    rho = spearmanr(x[obs], v[obs]).statistic if obs.sum() > 10 else np.nan
    q_lo, q_hi = np.nanpercentile(x, [10, 90])
    lo, hi = v[obs & (x <= q_lo)].mean(), v[obs & (x >= q_hi)].mean()
    gap = hi - lo
    if np.isnan(gap) or abs(gap) < min_gap:
        direction = "brak wyraźnego kierunku (górny i dolny decyl dają podobny SHAP) – zobacz wykres zależności"
    elif gap > 0:
        direction = "im WYŻSZA wartość wskaźnika, tym WYŻSZE przewidywane ryzyko upadłości"
    else:
        direction = "im WYŻSZA wartość wskaźnika, tym NIŻSZE przewidywane ryzyko upadłości"
    monotonic = not np.isnan(rho) and abs(rho) >= 0.2 and np.sign(rho) == np.sign(gap)
    shape = (
        f"monotoniczna (ρ Spearmana wartość↔SHAP = {rho:+.2f})"
        if monotonic
        else f"NIEMONOTONICZNA (ρ Spearmana = {rho:+.2f} nie zgadza się z kierunkiem decyli) – "
        "kierunek opisuje tylko porównanie skrajnych wartości, sprawdź wykres zależności"
    )
    lines = [
        f"{display_name(col, 120)}  [{col}]",
        f"  • ranking ważności: {rank}; średnie |SHAP| = {np.abs(v).mean():.3f} log-odds",
        f"  • kierunek: {direction}",
        f"  • średni SHAP: dolne 10% wartości (≤ {q_lo:.3g}) = {lo:+.3f}; górne 10% (≥ {q_hi:.3g}) = {hi:+.3f}",
        f"  • kształt zależności: {shape}",
    ]
    if (~obs).sum() > 0:
        lines.append(
            f"  • braki danych: {(~obs).mean():.1%} obserwacji; średni SHAP przy braku = {v[~obs].mean():+.3f} "
            f"vs {v[obs].mean():+.3f} przy wartości obecnej"
        )
    return "\n".join(lines)


def describe_observation(values, base, X: pd.DataFrame, i: int, top: int = 5) -> str:
    """Najważniejsze składniki predykcji jednej obserwacji (lokalne wyjaśnienie)."""
    v = values[i]
    order = np.argsort(-np.abs(v))[:top]
    logit = base[i] + v.sum()
    out = [f"log-odds = {base[i]:+.2f} (wartość bazowa) {v.sum():+.2f} (suma SHAP) = {logit:+.2f}  →  PD = {sigmoid(logit):.2%}"]
    for j in order:
        col = X.columns[j]
        val = X.iloc[i, j]
        val_txt = "BRAK" if pd.isna(val) else f"{val:.4g}"
        arrow = "↑ ryzyko" if v[j] > 0 else "↓ ryzyko"
        out.append(f"  {v[j]:+.3f} {arrow}  {display_name(col, 70)} = {val_txt}")
    return "\n".join(out)


__all__ = [
    "FEATURE_DESCRIPTIONS_PL",
    "xgb_shap_values",
    "make_explanation",
    "shap_importance",
    "describe_effect",
    "describe_observation",
    "economic_note",
    "ECONOMIC_NOTES_PL",
    "sigmoid",
]
