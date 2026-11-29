"""Wykonuje wszystkie notatniki po kolei i zapisuje je z wynikami (odtworzenie projektu od zera).

Użycie (z katalogu głównego projektu, w aktywnym środowisku):
    python scripts/run_all.py              # pełne strojenie (ok. 30–60 min na 4 rdzeniach)
    python scripts/run_all.py --fast       # szybki test (ok. 15–20 min; mniej iteracji strojenia i bootstrapu)
    python scripts/run_all.py --from 03    # od notatnika 03 (wymaga artefaktów z 01–02)
"""
import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("0*.ipynb"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="tryb szybki (BANKRUPTCY_FAST=1)")
    parser.add_argument("--from", dest="start", default="01", help="numer pierwszego notatnika, np. 03")
    parser.add_argument("--kernel", default="python3", help="nazwa kernela Jupyter")
    args = parser.parse_args()

    import nbformat
    from nbclient import NotebookClient

    if args.fast:
        os.environ["BANKRUPTCY_FAST"] = "1"
    for path in NOTEBOOKS:
        if path.name[:2] < args.start:
            continue
        t0 = time.time()
        print(f"> {path.name} ...", flush=True)
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(nb, timeout=None, kernel_name=args.kernel,
                                resources={"metadata": {"path": str(path.parent)}})
        client.execute()
        nbformat.write(nb, path)
        print(f"  OK - gotowe w {time.time() - t0:.0f} s", flush=True)
    print("\nWszystkie notatniki wykonane. Wykresy: reports/figures/, tabele: reports/results/")


if __name__ == "__main__":
    main()
