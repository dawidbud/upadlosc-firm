"""Spójny styl wykresów (matplotlib) i wykresy wielokrotnego użytku.

Kolory modeli są stałe w całym projekcie (kolor = model, nie ranking), paleta
kategoryczna jest walidowana pod kątem daltonizmu; teksty w neutralnych odcieniach.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config as C
from .models import MODEL_LABELS

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
AXIS = "#999999"
NEUTRAL = "#8a8a8a"

# Paleta kategoryczna (kolejność stała): niebieski, pomarańczowy, morski, żółty, magenta, zielony, fiolet, czerwień
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

MODEL_COLORS = {
    "xgb": PALETTE[0],
    "logit_altman": PALETTE[1],
    "logit_all": PALETTE[2],
    "rf": PALETTE[3],
    "mlp": PALETTE[4],
    "tree": PALETTE[5],
    "xgb_comb": PALETTE[6],
    "logit_all_comb": PALETTE[7],
    "altman_z": NEUTRAL,
    "dummy": "#bdbdbd",
}
MODEL_STYLES = {"altman_z": "--", "dummy": ":"}

CLASS_COLORS = {0: PALETTE[0], 1: PALETTE[1]}
CLASS_LABELS = {0: "działające (0)", 1: "upadłe (1)"}

SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#c22f30"])


def set_style() -> None:
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.labelcolor": TEXT_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
            "legend.fontsize": 9,
        }
    )


def savefig(fig, name: str) -> None:
    path = C.FIG_DIR / f"{name}.png"
    fig.savefig(path)
    print(f"zapisano wykres: {path.relative_to(C.ROOT)}")


def label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


# --------------------------------------------------------------------------------------
# Krzywe ROC i PR
# --------------------------------------------------------------------------------------
def plot_roc_pr(y, scores: dict, title_suffix: str = ""):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for name, s in scores.items():
        color, ls = MODEL_COLORS.get(name, NEUTRAL), MODEL_STYLES.get(name, "-")
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        lw = 2.6 if name in ("xgb", "logit_altman") else 1.6
        ax1.plot(fpr, tpr, color=color, ls=ls, lw=lw, label=label(name))
        ax2.plot(rec, prec, color=color, ls=ls, lw=lw, label=label(name), drawstyle="steps-post")
    ax1.plot([0, 1], [0, 1], color=GRID, lw=1)
    prev = float(np.mean(y))
    ax2.axhline(prev, color=GRID, lw=1)
    ax2.annotate(f"częstość upadłości = {prev:.1%} (model losowy)", (0.01, prev), xytext=(0, 4), textcoords="offset points",
                 ha="left", va="bottom", color=TEXT_2, fontsize=8)
    ax1.set(xlabel="odsetek fałszywych alarmów (1 − specyficzność)", ylabel="czułość (wykryte upadłości)",
            title=f"Krzywa ROC{title_suffix}", xlim=(0, 1), ylim=(0, 1.01))
    ax2.set(xlabel="czułość (recall)", ylabel="precyzja", title=f"Krzywa precision–recall{title_suffix}",
            xlim=(0, 1), ylim=(0, 1.01))
    ax1.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# Macierz pomyłek
# --------------------------------------------------------------------------------------
def plot_confusion(ax, tn: int, fp: int, fn: int, tp: int, title: str) -> None:
    cm = np.array([[tn, fp], [fn, tp]])
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap=SEQ_BLUE, vmin=0, vmax=1)
    names = [["TN: akceptacja\nzdrowej", "FP: odrzucenie\nzdrowej"], ["FN: kredyt dla\nupadającej", "TP: odrzucenie\nupadającej"]]
    for i in range(2):
        for j in range(2):
            ink = "white" if pct[i, j] > 0.55 else TEXT
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]}  ({pct[i, j]:.0%})", ha="center", va="center", color=ink, fontsize=9)
    ax.set_xticks([0, 1], ["predykcja: 0\n(akceptuj)", "predykcja: 1\n(odrzuć)"])
    ax.set_yticks([0, 1], ["faktycznie: 0", "faktycznie: 1"])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(title, fontsize=10)


# --------------------------------------------------------------------------------------
# Koszt vs próg
# --------------------------------------------------------------------------------------
def plot_cost_curve(ax, y, scores: dict, thresholds: dict, n_firms: int | None = None) -> None:
    from .evaluation import accept_all_cost, threshold_table

    n = n_firms or len(y)
    for name, s in scores.items():
        full = threshold_table(y, s)
        t = full[(full["threshold"] >= 0) & (full["threshold"] <= 1)]
        color = MODEL_COLORS.get(name, NEUTRAL)
        ax.plot(t["threshold"], t["cost"] / n / 1000, color=color, label=label(name))
        # koszt przy progu wybranym na treningu (punkt): pierwszy próg kandydujący >= wybrany
        thr = thresholds[name]
        pred = np.asarray(s) >= thr
        yy = np.asarray(y)
        cost_at = (np.sum(~pred & (yy == 1)) * C.COST_FN + np.sum(pred & (yy == 0)) * C.COST_FP) / n / 1000
        ax.plot(thr, cost_at, "o", ms=8, color=color, mec="white", mew=2, zorder=5)
    ax.axhline(accept_all_cost(y) / n / 1000, color=NEUTRAL, ls="--", lw=1)
    ax.annotate("akceptuj wszystkich", (1, accept_all_cost(y) / n / 1000), xytext=(0, 4), textcoords="offset points",
                ha="right", color=TEXT_2, fontsize=8)
    ax.set(xlabel="próg odrzucenia (PD ≥ próg → odrzuć)", ylabel="oczekiwany koszt na firmę [tys. PLN]", xlim=(0, 1))
    ax.legend(fontsize=8)


def plot_bar_h(ax, values: pd.Series, color: str = PALETTE[0], fmt: str = "{:.3f}", xlabel: str = "") -> None:
    """Poziomy wykres słupkowy z etykietami wartości (najwyższa wartość na górze)."""
    v = values[::-1]
    ax.barh(range(len(v)), v.to_numpy(), color=color, height=0.7)
    ax.set_yticks(range(len(v)), v.index)
    for i, val in enumerate(v.to_numpy()):
        ax.text(val, i, " " + fmt.format(val), va="center", fontsize=8, color=TEXT_2)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
