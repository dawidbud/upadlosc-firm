# Upadłość polskich przedsiębiorstw

Projekt zaliczeniowy z przedmiotu Uczenie maszynowe i sztuczna inteligencja w finansach, grupa 5.

Pytanie badawcze: czy kombinacje wskaźników finansowych pozwalają lepiej przewidzieć upadłość firmy niż klasyczny model Altmana?

Na podstawie 64 wskaźników ze sprawozdań finansowych przewidujemy, czy firma upadnie w ciągu roku. Jako benchmark bierzemy regresję logistyczną na 5 wskaźnikach Altmana. Porównujemy ją z logitem na wszystkich 64 wskaźnikach oraz z modelami nieliniowymi: drzewem decyzyjnym, Random Forest, XGBoost i siecią MLP. Oprócz metryk liczymy też, ile banku kosztują błędne decyzje kredytowe.

## Problem i hipotezy

- Zmienna objaśniana: `class` = 1, jeśli firma zbankrutowała w ciągu roku.
- Obserwacja: sprawozdanie jednej firmy z jednego roku (64 wskaźniki X1-X64).
- Decyzja: czy bank daje firmie roczny kredyt obrotowy.
- Koszty błędów: przeoczony bankrut (FN) kosztuje 400 tys. zł (LGD 40% z 1 mln), odrzucenie zdrowej firmy (FP) to 50 tys. zł utraconej marży (5%).

Hipotezy:
- H1a: logit na 64 wskaźnikach jest lepszy od benchmarku (więcej informacji),
- H1b: modele nieliniowe są lepsze od logitu na tych samych 64 wskaźnikach,
- H2: lepszy model oznacza niższy koszt decyzji kredytowych.

Dane: [Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data) z UCI (licencja CC BY 4.0). Główny plik to `5year.arff`: 5910 sprawozdań, 6,9% upadłych, prawie połowa wierszy ma jakiś brak danych. Pozostałe pliki (dłuższy horyzont) wykorzystujemy w teście odporności.

## Jak uruchomić

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/run_all.py        # wykonuje notatniki 01-05 po kolei, ok. 30-60 min
```

Można też otwierać notatniki po kolei w VS Code albo Jupyterze. Dane pobierają się same przy pierwszym uruchomieniu. Seed = 42, a podział train/test jest zapisany w `data/split_5year.csv`, więc wyniki są powtarzalne.

Notatniki:
1. `01_dane_i_cel`: opis problemu, EDA, braki danych, ryzyko przecieku, podział train/test
2. `02_modele_i_walidacja`: modele i strojenie w walidacji krzyżowej
3. `03_metryki_i_ekonomia`: ROC/PR-AUC, F1, macierz pomyłek, wybór progu, koszty, bootstrap
4. `04_xai_shap`: wyjaśnienia SHAP
5. `05_test_odpornosci`: zmiana horyzontu (plot twist) i inne założenia kosztowe

Funkcje wspólne dla notatników są w `src/bankruptcy/`, wytrenowane modele w `models/`, wykresy w `reports/figures/`, tabele w `reports/results/`, a prezentacja w `slides/prezentacja.pptx`.

## Metodologia

20% danych odkładamy jako zbiór testowy jeszcze przed EDA i używamy go tylko raz, w notatniku 03. Na pozostałych 80% stroimy modele (RandomizedSearchCV, 5 foldów StratifiedGroupKFold, metryka PR-AUC). Próg decyzji wybieramy na predykcjach out-of-fold tak, żeby minimalizował koszt.

Kilka decyzji, które warto wyjaśnić:
- Podziału w czasie nie da się zrobić, bo dane nie mają dat. Zamiast tego sprawdzamy model na plikach z innym horyzontem.
- W danych są duplikaty, dlatego trzymamy je zawsze w tej samej części podziału (grupy).
- Preprocessing jest w `Pipeline`, więc w CV uczy się tylko na foldzie treningowym. Niezbalansowanie klas rozwiązujemy wagami, bez SMOTE.
- Nie robiliśmy LSTM, bo bez ID firm nie da się zbudować sekwencji lat.

## Wyniki

Zbiór testowy: 1182 firmy, z czego 82 upadłe.

| Model | ROC-AUC | PR-AUC [95% CI] | Koszt na firmę [zł] | Oszczędność vs brak modelu |
|---|---|---|---|---|
| XGBoost (najlepszy w CV) | 0,944 | 0,792 [0,72; 0,86] | 8 714 | 68,6% |
| Random Forest | 0,939 | 0,759 [0,68; 0,84] | 7 868 | 71,6% |
| MLP | 0,938 | 0,753 [0,67; 0,83] | 9 306 | 66,5% |
| Logit, 64 wskaźniki | 0,906 | 0,666 [0,58; 0,76] | 10 237 | 63,1% |
| Drzewo decyzyjne | 0,921 | 0,663 [0,58; 0,75] | 10 702 | 61,4% |
| Logit Altmana (benchmark) | 0,796 | 0,336 [0,26; 0,45] | 17 428 | 37,2% |
| Altman Z' (stałe wagi) | 0,735 | 0,299 [0,22; 0,41] | 18 486 | 33,4% |
| Brak modelu (akceptuj wszystkich) | - | 0,069 | 27 750 | 0% |

Wnioski:
- H1a potwierdzona. Sam logit na 64 wskaźnikach podwaja PR-AUC benchmarku (0,34 -> 0,67) i daje ok. 72% całej poprawy.
- H1b potwierdzona, jeśli chodzi o ranking. XGBoost dokłada jeszcze 0,12 PR-AUC względem logitu (95% CI od 0,06 do 0,19).
- H2 potwierdzona względem benchmarku: koszt spada o ok. 8,8 tys. zł na firmę, czyli ok. 8,8 mln zł na 1000 wniosków. Różnica między XGBoost a logitem na 64 wskaźnikach jest już nieistotna. Wynik nie zmienia się przy proporcjach kosztów FN:FP od 2:1 do 40:1.
- Plot twist: na sprawozdaniach sprzed 4 lat XGBoost wypada gorzej niż brak modelu (-27%). Model nauczył się, że brak wartości X21 (dynamika przychodów) oznacza upadłość. W pliku 1-rocznym to prawda, ale w starszych plikach brak X21 ma 22-31% zdrowych firm.
- SHAP: najważniejsze są X27 (pokrycie odsetek zyskiem operacyjnym), X21, X39 (marża), X58 (koszty/przychody) i X46 (szybka płynność). Przy X27 i X21 dużą rolę gra sam brak wartości.

Ograniczenia: brak dat i identyfikatorów firm, braki danych niosące informację, nieskalibrowane PD (traktujemy je jako ranking), tylko 82 upadłości w teście i uproszczone założenia kosztowe.

## Źródła

- Tomczak, S. (2016). Polish Companies Bankruptcy [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F600
- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. The Journal of Finance, 23(4), 589-609.
- Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. KDD 2016.
- Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS 2017.
- Saito, T., Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. PLoS ONE, 10(3).
