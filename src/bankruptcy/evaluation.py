"""Metryki klasyfikacji, próg decyzji, koszt błędu i przedziały bootstrapowe."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

from . import config as C


# --------------------------------------------------------------------------------------
# Krzywa kosztu i progi
# --------------------------------------------------------------------------------------
def threshold_table(y: np.ndarray, score: np.ndarray, c_fn: float = C.COST_FN, c_fp: float = C.COST_FP) -> pd.DataFrame:
    """Dla każdego kandydującego progu: TP, FP, TN, FN, koszt, F1.

    Konwencja: predykcja 1 (score >= próg) = „wysokie ryzyko → odrzuć wniosek”.
    Progi kandydujące to środki między kolejnymi unikalnymi wartościami score
    (+ skrajne: „odrzuć wszystkich” i „akceptuj wszystkich”).
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    u = np.unique(s)
    mids = (u[:-1] + u[1:]) / 2 if len(u) > 1 else np.array([])
    thr = np.concatenate([[u[0] - 1e-9], mids, [u[-1] + 1e-9]])
    pos, neg = np.sort(s[y == 1]), np.sort(s[y == 0])
    tp = len(pos) - np.searchsorted(pos, thr, side="left")
    fp = len(neg) - np.searchsorted(neg, thr, side="left")
    fn, tn = len(pos) - tp, len(neg) - fp
    cost = fn * c_fn + fp * c_fp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return pd.DataFrame({"threshold": thr, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "cost": cost, "f1": f1})


def cost_optimal_threshold(y, score, c_fn: float = C.COST_FN, c_fp: float = C.COST_FP) -> float:
    t = threshold_table(y, score, c_fn, c_fp)
    return float(t.loc[t["cost"].idxmin(), "threshold"])


def f1_optimal_threshold(y, score) -> float:
    t = threshold_table(y, score)
    return float(t.loc[t["f1"].idxmax(), "threshold"])


# --------------------------------------------------------------------------------------
# Metryki
# --------------------------------------------------------------------------------------
def accept_all_cost(y, c_fn: float = C.COST_FN) -> float:
    """Koszt polityki „akceptuj wszystkich” (brak modelu): każda upadłość = strata LGD × EAD."""
    return float(np.sum(y) * c_fn)


def evaluate(y, score, threshold: float, c_fn: float = C.COST_FN, c_fp: float = C.COST_FP, is_proba: bool = True) -> dict:
    """Pełny zestaw metryk dla jednego modelu przy zadanym progu."""
    y = np.asarray(y).astype(int)
    s = np.asarray(score, dtype=float)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    cost = fn * c_fn + fp * c_fp
    base = accept_all_cost(y, c_fn)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "ROC-AUC": roc_auc_score(y, s),
        "PR-AUC": average_precision_score(y, s),
        "Brier": brier_score_loss(y, s) if is_proba else np.nan,
        "próg": threshold,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "precyzja": precision,
        "czułość (recall)": recall,
        "specyficzność": tn / (tn + fp) if tn + fp else 0.0,
        "F1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "% odrzuconych": 100 * pred.mean(),
        "koszt [PLN]": float(cost),
        "koszt / firmę [PLN]": float(cost / len(y)),
        "oszczędność vs akceptuj wszystkich [PLN]": float(base - cost),
        "oszczędność vs akceptuj wszystkich [%]": 100 * (base - cost) / base if base else np.nan,
    }


def evaluate_many(y, scores: dict, thresholds: dict, **kwargs) -> pd.DataFrame:
    rows = {name: evaluate(y, s, thresholds[name], **kwargs) for name, s in scores.items()}
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------------------
def _stratified_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap(
    y,
    scores: dict,
    thresholds: dict,
    reference: str,
    n_boot: int = C.N_BOOTSTRAP,
    seed: int = C.SEED,
    c_fn: float = C.COST_FN,
    c_fp: float = C.COST_FP,
):
    """Stratyfikowany bootstrap zbioru testowego (stała liczba upadłych w każdej próbie).

    Zwraca:
      ci   – średnia i 95% przedział percentylowy dla ROC-AUC, PR-AUC i kosztu/firmę,
      diff – różnice sparowane (model − benchmark) z 95% CI i odsetkiem prób, w których
             model NIE jest lepszy (empiryczne „p”).
    Progi decyzji są stałe (wybrane wcześniej na treningu) – bootstrap mierzy tylko
    niepewność wynikającą z małej liczby upadłości w teście.
    """
    y = np.asarray(y).astype(int)
    rng = np.random.default_rng(seed)
    names = list(scores)
    rec = {n: {"ROC-AUC": [], "PR-AUC": [], "koszt / firmę [PLN]": []} for n in names}
    for _ in range(n_boot):
        idx = _stratified_indices(y, rng)
        yb = y[idx]
        for n in names:
            sb = np.asarray(scores[n])[idx]
            pred = sb >= thresholds[n]
            fn = np.sum(~pred & (yb == 1))
            fp = np.sum(pred & (yb == 0))
            rec[n]["ROC-AUC"].append(roc_auc_score(yb, sb))
            rec[n]["PR-AUC"].append(average_precision_score(yb, sb))
            rec[n]["koszt / firmę [PLN]"].append((fn * c_fn + fp * c_fp) / len(yb))
    ci_rows, diff_rows = [], []
    for n in names:
        for metric, vals in rec[n].items():
            v = np.asarray(vals)
            ci_rows.append(
                {"model": n, "metryka": metric, "średnia": v.mean(), "CI 2.5%": np.percentile(v, 2.5), "CI 97.5%": np.percentile(v, 97.5)}
            )
            if n != reference:
                d = v - np.asarray(rec[reference][metric])
                better = d > 0 if metric != "koszt / firmę [PLN]" else d < 0
                diff_rows.append(
                    {
                        "model": n,
                        "metryka": metric,
                        "różnica vs benchmark": d.mean(),
                        "CI 2.5%": np.percentile(d, 2.5),
                        "CI 97.5%": np.percentile(d, 97.5),
                        "P(nie lepszy)": 1 - better.mean(),
                    }
                )
    return pd.DataFrame(ci_rows), pd.DataFrame(diff_rows)
