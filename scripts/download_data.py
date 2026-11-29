"""Pobiera zbiór Polish Companies Bankruptcy (UCI, id 365) do data/raw/ i sprawdza liczności.

Użycie (z katalogu głównego projektu):
    python scripts/download_data.py            # pobierz, jeśli brak
    python scripts/download_data.py --force    # pobierz ponownie
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bankruptcy import data as D  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="pobierz ponownie, nawet jeśli pliki istnieją")
    args = parser.parse_args()
    D.download_data(force=args.force)
    frames = D.load_all(validate=True)
    print(D.overview_table(frames).to_string())
    print("\nOK - dane kompletne i zgodne z dokumentacja UCI.")


if __name__ == "__main__":
    main()
