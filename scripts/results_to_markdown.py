"""Drukuje tabele wyników w Markdown – do wklejenia w README / na slajdy.

Użycie (po wykonaniu notatników 01–05):
    python scripts/results_to_markdown.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "reports" / "results"


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def main() -> None:
    path = RES / "test_metrics_cost_threshold.csv"
    if not path.exists():
        sys.exit("Brak wyników – uruchom najpierw notatniki 01–03.")
    m = pd.read_csv(path, index_col=0)
    m.index.name = "Model"
    t = m[["ROC-AUC", "PR-AUC", "F1", "czułość (recall)", "% odrzuconych", "koszt / firmę [PLN]",
           "oszczędność vs akceptuj wszystkich [%]"]].sort_values("PR-AUC", ascending=False)
    t["koszt / firmę [PLN]"] = t["koszt / firmę [PLN]"].map(lambda v: f"{v:,.0f}".replace(",", " "))
    t["% odrzuconych"] = t["% odrzuconych"].map(lambda v: f"{v:.1f}%")
    t["oszczędność vs akceptuj wszystkich [%]"] = t["oszczędność vs akceptuj wszystkich [%]"].map(lambda v: f"{v:.1f}%")
    print("### Wyniki na zbiorze testowym (próg kosztowy wybrany na OOF)\n")
    print(md_table(t))

    hz = RES / "robustness_horizon.csv"
    if hz.exists():
        h = pd.read_csv(hz)
        h = h[h["model"].isin(["xgb", "logit_altman"])].pivot_table(index="horyzont [lata]", columns="model",
                                                                      values=["ROC-AUC", "PR-AUC"])
        h.columns = [f"{a} {b}" for a, b in h.columns]
        h.index.name = "Horyzont [lata]"
        print("\n### Plot twist: zmiana horyzontu\n")
        print(md_table(h))


if __name__ == "__main__":
    main()
