# Upadłość polskich przedsiębiorstw
### Czy kombinacje wskaźników finansowych poprawią ocenę ryzyka?

Projekt zaliczeniowy z przedmiotu **Uczenie maszynowe i sztuczna inteligencja w finansach** · Grupa 5

Na podstawie 64 wskaźników finansowych ze sprawozdań polskich spółek przewidujemy, czy firma **upadnie w ciągu roku**. Klasyczny model Altmana (5 wskaźników) porównujemy z modelami, które łączą informację z wielu wskaźników liniowo (regresja logistyczna) i nieliniowo (drzewo decyzyjne, Random Forest, XGBoost, sieć neuronowa MLP). Każdy model oceniamy statystycznie oraz **ekonomicznie** – kosztem błędnych decyzji kredytowych banku – a najlepszy wyjaśniamy za pomocą SHAP i poddajemy testom odporności.

---

## Spis treści
1. [Pytanie badawcze i definicja problemu](#1-pytanie-badawcze-i-definicja-problemu)
2. [Dane](#2-dane)
3. [Struktura repozytorium](#3-struktura-repozytorium)
4. [Instalacja](#4-instalacja)
5. [Uruchomienie](#5-uruchomienie)
6. [Reprodukowalność](#6-reprodukowalność)
7. [Metodologia](#7-metodologia)
8. [Wyniki](#8-wyniki)
9. [Ograniczenia](#9-ograniczenia)
10. [Mapa wymagań projektu](#10-mapa-wymagań-projektu)
11. [Bibliografia](#11-bibliografia)

---

## 1. Pytanie badawcze i definicja problemu

| Element | Definicja |
|---|---|
| Zmienna objaśniana | `class` = 1, jeśli firma zbankrutowała w horyzoncie prognozy; 0, jeśli działa |
| Jednostka obserwacji | sprawozdanie finansowe firmy z jednego roku (firma-rok), 64 wskaźniki X1–X64 |
| Horyzont predykcji | **1 rok** (plik `5year.arff`); horyzonty 2–5 lat wykorzystujemy w teście odporności |
| Decyzja finansowa | czy bank ma udzielić firmie 12-miesięcznego finansowania obrotowego (1 = odmowa lub analiza pogłębiona) |
| Koszt błędu | FN = LGD × EAD = 40% × 1 mln PLN; FP = utracona marża 5% × 1 mln PLN |

**Hipotezy.**
**H1:** kombinacje wskaźników mają wyższe PR-AUC niż benchmark (logit na 5 wskaźnikach Altmana). Rozbijamy ją na dwa kroki:
**H1a** – liniowa kombinacja wszystkich 64 wskaźników (logit-64) bije benchmark (efekt *więcej informacji*);
**H1b** – modele nieliniowe biją logit-64 na **tych samych** wskaźnikach (efekt *nieliniowych kombinacji*).
**H2:** przewaga przekłada się na niższy koszt decyzji kredytowej.
**H3:** jawne kombinacje (ilorazy i iloczyny par wskaźników) nie poprawiają modeli drzewiastych.

## 2. Dane

- **Źródło:** [Polish Companies Bankruptcy](https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data), UCI Machine Learning Repository (id 365); Tomczak, S. (2016), DOI [10.24432/C5F600](https://doi.org/10.24432/C5F600). Dane pochodzą z bazy EMIS.
- **Licencja:** CC BY 4.0. Danych nie przechowujemy w repozytorium – pobiera je skrypt `scripts/download_data.py` (lub automatycznie pierwszy notatnik).
- **Zakres:** 43 405 obserwacji w 5 plikach (horyzont 1–5 lat), 64 wskaźniki. Upadłe firmy obserwowano w latach 2000–2012, działające w latach 2007–2013.
- **Plik główny `5year.arff`:** 5 910 obserwacji, 410 upadłych (6,9%), 48,7% wierszy z co najmniej jednym brakiem, 60 par identycznych rekordów.
- **Kontrola integralności:** przy wczytaniu liczności każdego pliku są porównywane z dokumentacją UCI.

## 3. Struktura repozytorium

```
upadlosc-firm/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_dane_i_cel.ipynb            # definicja problemu, EDA, braki, ryzyko leakage
│   ├── 02_modele_i_walidacja.ipynb    # benchmark + drzewo, RF, XGBoost, MLP; strojenie w CV
│   ├── 03_metryki_i_ekonomia.ipynb    # ROC/PR-AUC, F1, macierz pomyłek, próg, koszt, bootstrap
│   ├── 04_xai_shap.ipynb              # SHAP globalnie i lokalnie, SHAP ≠ przyczynowość
│   └── 05_test_odpornosci.ipynb       # plot twist: zmiana horyzontu + 4 testy ograniczeń
├── src/bankruptcy/                    # wspólny kod (importowany przez notatniki)
│   ├── config.py                      # seed, ścieżki, założenia ekonomiczne
│   ├── data.py                        # pobieranie, wczytywanie, słownik cech, podział grupowy
│   ├── features.py                    # preprocessing w Pipeline, kombinacje wskaźników, Z′ Altmana
│   ├── models.py                      # specyfikacje modeli, przestrzenie strojenia, zapis modeli
│   ├── evaluation.py                  # metryki, próg kosztowy, bootstrap
│   ├── plots.py                       # spójny styl wykresów
│   └── xai.py                         # SHAP dla XGBoost, opisy słowne
├── scripts/
│   ├── download_data.py               # pobranie danych z UCI
│   ├── run_all.py                     # wykonanie wszystkich notatników od zera
│   └── results_to_markdown.py         # tabele wyników do README/slajdów
├── data/
│   ├── raw/                           # pliki ARFF (pobierane, poza gitem)
│   └── split_5year.csv                # zapisany podział train/test (wersjonowany)
├── models/                            # wytrenowane modele .joblib (poza gitem)
├── reports/
│   ├── figures/                       # wszystkie wykresy (PNG)
│   └── results/                       # tabele wyników (CSV/JSON)
└── slides/                            # prezentacja
```

## 4. Instalacja

Wymagany **Python 3.10+** (zalecany 3.11 lub 3.12).

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_data.py
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
```

**VS Code:** zainstaluj rozszerzenia *Python* i *Jupyter*, otwórz folder projektu, a w notatniku wybierz kernel z `.venv` (prawy górny róg → *Select Kernel* → *Python Environments* → `.venv`).

## 5. Uruchomienie

Notatniki uruchamiamy **po kolei** (każdy zapisuje artefakty potrzebne kolejnym):

| Krok | Notatnik | Czas* | Wynik |
|---|---|---|---|
| 1 | `01_dane_i_cel` | < 1 min | `data/split_5year.csv`, wykresy EDA |
| 2 | `02_modele_i_walidacja` | 30–60 min (tryb fast: ok. 15 min) | modele w `models/`, predykcje OOF i testowe |
| 3 | `03_metryki_i_ekonomia` | 2–4 min | metryki testowe, progi, bootstrap |
| 4 | `04_xai_shap` | < 1 min | wykresy SHAP, `shap_importance.csv` |
| 5 | `05_test_odpornosci` | 2–5 min | testy odporności |

\*zależnie od liczby rdzeni procesora; zmierzone na 4 rdzeniach – najdłużej trwa strojenie XGBoost.

W VS Code: *Run All* w każdym notatniku. Całość z terminala:

```bash
python scripts/run_all.py          # pełne odtworzenie wyników
python scripts/run_all.py --fast   # szybki test całego potoku (ok. 15–20 min, wyniki przybliżone)
```

Tryb szybki można też włączyć zmienną środowiskową `BANKRUPTCY_FAST=1` – zmniejsza liczbę iteracji strojenia i prób bootstrapu. **Wyniki raportowane w pracy pochodzą z trybu pełnego.**

## 6. Reprodukowalność

- **Seed:** `SEED = 42` (`src/bankruptcy/config.py`) – przekazywany jawnie do podziału danych, foldów CV, `RandomizedSearchCV`, wszystkich modeli i bootstrapu.
- **Stały zbiór testowy:** podział zapisany w `data/split_5year.csv`; każdy notatnik i każdy członek zespołu używa tych samych obserwacji testowych.
- **Stałe foldy CV:** te same 5 foldów (`StratifiedGroupKFold`) dla wszystkich modeli.
- **Integralność danych:** liczności sprawdzane z dokumentacją UCI przy każdym wczytaniu.
- **Wersje bibliotek:** `requirements.txt`. Drobne różnice w trzecim miejscu po przecinku między systemami operacyjnymi lub wersjami bibliotek (np. XGBoost wielowątkowy) są normalne.

## 7. Metodologia

**Walidacja bez przecieków**
```
5year.arff (5 910)
├── TEST 20%  ─ stratyfikowany + grupowy (duplikaty razem) ─ odłożony, oceniany raz (notatnik 03)
└── TRENING 80%
     ├── 5× StratifiedGroupKFold → RandomizedSearchCV (metryka: PR-AUC)
     ├── predykcje out-of-fold → wybór progu decyzji
     └── refit na całym treningu → predykcja testu
```
- **Podział chronologiczny jest niewykonalny:** zbiór nie zawiera dat sprawozdań, a pliki opisują odległość do zdarzenia, a nie rok kalendarzowy. Zastępczo testujemy przeniesienie modelu na inne horyzonty.
- **Kontrola grupowania:** zbiór nie ma ID firm, więc (1) uczymy na jednym pliku, żeby ta sama firma nie pojawiła się w kilku latach, (2) identyczne rekordy łączymy w grupy i nigdy nie rozdzielamy ich między trening a walidację lub test.
- **Brak przecieku w preprocessingu:** transformacja kwantylowa, imputacja i selekcja cech do kombinacji są częścią `Pipeline`, więc dopasowuje się je tylko na foldzie treningowym. Nie stosujemy SMOTE; niezbalansowanie obsługują wagi klas strojone w CV.
- **LSTM pominięto:** bez ID firm nie da się zbudować rzeczywistych sekwencji.

**Modele:** Dummy, Altman Z′ (stałe wagi z 1983 r.), **benchmark: logit na 5 wskaźnikach Altmana**, logit na 64 wskaźnikach, drzewo decyzyjne, Random Forest, XGBoost, MLP oraz eksperyment z jawnymi kombinacjami wskaźników (`RatioCombiner`: ilorazy i iloczyny par z 10 najsilniejszych wskaźników).

**Metryki:** ROC-AUC, PR-AUC (główna), F1, macierz pomyłek, Brier; próg decyzji minimalizujący koszt, wybrany na predykcjach OOF; koszt na firmę i oszczędność względem polityki „akceptuj wszystkich”; 95% przedziały ufności z bootstrapu stratyfikowanego i różnice sparowane względem benchmarku oraz względem logitu na 64 wskaźnikach (żeby oddzielić efekt nieliniowości od efektu większej liczby wskaźników); najlepszy model wybierany na podstawie CV, nie testu.

**XAI:** TreeSHAP dla XGBoost (bar, beeswarm, wykresy zależności, waterfall dla typowej i zaskakującej predykcji) oraz omówienie, dlaczego SHAP ≠ przyczynowość.

**Testy odporności:** (1) **plot twist – zmiana horyzontu** 1 → 5 lat, (2) braki danych jako sygnał, (3) usunięcie najważniejszej cechy, (4) trening vs walidacja vs test, (5) wrażliwość na założenia kosztowe i próg.

## 8. Wyniki

> Wyniki z pełnego uruchomienia (`python scripts/run_all.py`, 29.11.2026; seed 42; Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.1, shap 0.54.1; ok. 34 min na 4 rdzeniach). Zbiór testowy: 1 182 firmy, w tym 82 upadłe. Tabele odtwarza `python scripts/results_to_markdown.py`.

**Wyniki na zbiorze testowym (próg kosztowy wybrany na OOF)**

| Model | ROC-AUC | PR-AUC [95% CI] | F1 | Czułość | % odrzuconych | Koszt / firmę [PLN] | Oszczędność vs brak modelu |
|---|---|---|---|---|---|---|---|
| **XGBoost** (wybrany w CV) | 0,944 | **0,792** [0,72; 0,86] | 0,570 | 0,817 | 12,9% | 8 714 | 68,6% |
| XGBoost + kombinacje | 0,933 | 0,792 [0,71; 0,86] | 0,567 | 0,829 | 13,4% | 8 545 | 69,2% |
| Random Forest | 0,939 | 0,759 [0,68; 0,84] | 0,566 | 0,866 | 14,3% | **7 868** | **71,6%** |
| MLP (sieć neuronowa) | 0,938 | 0,753 [0,67; 0,83] | 0,577 | 0,780 | 11,8% | 9 306 | 66,5% |
| Logit – 64 + kombinacje | 0,909 | 0,718 [0,63; 0,80] | 0,539 | 0,756 | 12,5% | 10 406 | 62,5% |
| Logit – 64 wskaźniki | 0,906 | 0,666 [0,58; 0,76] | 0,549 | 0,756 | 12,2% | 10 237 | 63,1% |
| Drzewo decyzyjne | 0,921 | 0,663 [0,58; 0,75] | 0,655 | 0,659 | 7,0% | 10 702 | 61,4% |
| *Logit – 5 wskaźników Altmana (benchmark)* | 0,796 | 0,336 [0,26; 0,45] | 0,333 | 0,659 | 20,5% | 17 428 | 37,2% |
| Altman Z′ (stałe wagi) | 0,735 | 0,299 [0,22; 0,41] | 0,349 | 0,512 | 13,5% | 18 486 | 33,4% |
| Dummy (częstość klasy) | 0,500 | 0,069 | 0,000 | 0,000 | 0,0% | 27 750 | 0,0% |

Brak modelu („akceptuj wszystkich”) kosztuje 27 750 PLN na firmę. CI to 95% przedziały ze stratyfikowanego bootstrapu (1 000 prób). Najlepszy model wybraliśmy według CV PR-AUC (XGBoost 0,801), a nie według wyniku na teście.

**Rozkład poprawy: więcej wskaźników czy nieliniowość?** (różnice sparowane, bootstrap)

| Krok | Δ PR-AUC [95% CI] | Δ koszt / firmę [PLN, 95% CI] | Udział w poprawie PR-AUC |
|---|---|---|---|
| 1. Benchmark → logit-64 (więcej wskaźników, liniowo) | +0,326 [+0,21; +0,43] ✔ | −7 229 [−10 491; −4 018] ✔ | 72% |
| 2. Logit-64 → XGBoost (nieliniowość, te same wskaźniki) | +0,124 [+0,06; +0,19] ✔ | −1 552 [−3 765; +465] ✘ | 28% |
| Łącznie: benchmark → XGBoost | +0,450 [+0,35; +0,54] ✔ | −8 781 [−11 888; −6 133] ✔ | 100% |

✔ = 95% CI nie obejmuje zera, ✘ = różnica nieistotna. Na 1 000 wniosków (EAD 1 mln PLN) krok 1 daje ok. 7,2 mln PLN oszczędności, a krok 2 dokłada ok. 1,6 mln PLN, przy czym ta dopłata nie jest statystycznie pewna.

**Jawne kombinacje wskaźników (H3)**

| Model | CV PR-AUC bez → z kombinacjami | Test: Δ PR-AUC [95% CI] |
|---|---|---|
| XGBoost | 0,801 → 0,771 | −0,001 [−0,03; +0,03] |
| Logit – 64 wskaźniki | 0,722 → 0,715 | +0,050 [+0,00; +0,11] |

**Plot twist – model 1-roczny zastosowany do sprawozdań sporządzonych wcześniej**

| Horyzont [lata] | PR-AUC benchmark | PR-AUC XGBoost | Oszczędność: XGBoost | Oszczędność: XGBoost bez informacji o brakach | Oszczędność: benchmark |
|---|---|---|---|---|---|
| 1 (test) | 0,336 | 0,792 | 68,6% | 65,5% | 37,2% |
| 2 | 0,126 | 0,667 | 55,0% | 57,7% | 4,4% |
| 3 | 0,095 | 0,471 | 32,4% | 42,0% | −4,5% |
| 4 | 0,064 | 0,222 | **−27,4%** | −2,4% | −28,7% |
| 5 | 0,102 | 0,355 | 4,6% | 25,8% | −3,8% |

**Kluczowe wykresy**

| | |
|---|---|
| ![ROC i PR](reports/figures/03_roc_pr_test.png) | ![PR-AUC z CI](reports/figures/03_pr_auc_ci.png) |
| ![SHAP beeswarm](reports/figures/04_shap_beeswarm.png) | ![Plot twist](reports/figures/05_plot_twist_horyzont.png) |

**Wnioski**
- **H1a – potwierdzona.** Liniowa kombinacja 64 wskaźników podwaja PR-AUC benchmarku (0,336 → 0,666). To 72% całej poprawy: najwięcej zyskujemy na tym, że w ogóle korzystamy z szerokiego zestawu wskaźników, a nie z 5 klasycznych wskaźników Altmana.
- **H1b – potwierdzona dla jakości rankingu.** XGBoost bije logit-64 na tych samych wskaźnikach (+0,124 PR-AUC, 95% CI [+0,06; +0,19]). Random Forest (+0,09) i MLP (+0,09) też istotnie poprawiają wynik, a pojedyncze drzewo nie poprawia go wcale.
- **H2 – potwierdzona względem benchmarku, niepewna dla samej nieliniowości.** Względem benchmarku każdy model na 64 wskaźnikach obniża koszt istotnie, o 6,7–9,6 tys. PLN na firmę. Dodatkowa oszczędność z nieliniowości (XGBoost vs logit-64: −1 552 PLN) jest nieistotna, bo koszt zależy od jednego punktu krzywej (progu), a w teście jest tylko 82 upadłości. Najniższy koszt ma Random Forest (7 868 PLN, oszczędność 71,6%), choć ma niższe PR-AUC niż XGBoost. Różnice między najlepszymi modelami nieliniowymi mieszczą się w niepewności.
- **H3 – potwierdzona.** Jawne ilorazy i iloczyny par wskaźników nie pomagają XGBoostowi: w CV pogarszają wynik o 0,03, na teście nic nie zmieniają. Drzewa same uczą się interakcji. Logitowi kombinacje dają +0,05 na teście (granica istotności), ale w CV nic, więc to raczej szum.
- **Wniosek ekonomiczny jest odporny na założenia kosztowe.** Przy proporcji FN:FP od 2:1 do 40:1 XGBoost zawsze oszczędza więcej niż logit-64, a logit-64 więcej niż benchmark (notatnik 05, test 5).
- **Plot twist.** Model jest świetny na losowym teście, ale nie jest odporny. Na sprawozdaniach sprzed 4 lat XGBoost przynosi bankowi stratę (−27% względem braku modelu) i odrzuca 37% zdrowych firm. Mechanizm to wzorzec braków danych. W pliku 1-rocznym brak X21 (dynamika przychodów) ma 0,1% firm działających i 24% upadłych, więc model nauczył się reguły „brak X21 ⇒ odrzuć”. W innych plikach ten brak ma 22–31% zdrowych firm, a model odrzuca 84–100% z nich. XGBoost z imputacją medianą traci na teście tylko 0,02 PR-AUC, a na dłuższych horyzontach jest wyraźnie stabilniejszy (np. 25,8% zamiast 4,6% oszczędności przy horyzoncie 5 lat). Do wdrożenia bezpieczniejszy jest więc model, który nie polega na brakach danych.
- **SHAP.** Najważniejsze cechy to X27 (pokrycie kosztów finansowych zyskiem operacyjnym), X21 (dynamika przychodów), X39 (marża na sprzedaży), X58 (koszty / przychody) i X46 (quick ratio). Dla X27 i X21 duża część wpływu pochodzi z samego **braku** wartości (średni SHAP przy braku: +4,4 i +9,8 log-odds). Usunięcie X27 obniża PR-AUC testu o 0,13, a usunięcie top-5 cech o 0,27.

## 9. Ograniczenia

- **Brak dat kalendarzowych** – nie można wykonać podziału chronologicznego ani sprawdzić odporności na kryzys 2008–2009; upadłe i działające firmy pochodzą z różnych okresów.
- **Brak ID firm** – pełna kontrola grupowania i modele sekwencyjne (LSTM) są niemożliwe.
- **Informacyjne braki danych** – część sygnału pochodzi z samego faktu braku danych (notatnik 05), co może być artefaktem sposobu zbierania danych.
- **Nielosowa próba i brak kalibracji** – odsetek upadłych (6,9%) nie odpowiada populacji polskich firm, więc PD należy traktować jako ranking ryzyka, a nie skalibrowane prawdopodobieństwo. Dotyczy to zwłaszcza XGBoost z `scale_pos_weight` ≈ 13: jego wartość bazowa PD wynosi ok. 95%, a próg kosztowy tylko 0,011 (próg teoretyczny dla skalibrowanych PD to 0,111). Do zastosowania w banku potrzebna byłaby kalibracja, np. izotoniczna na OOF.
- **Mała liczba upadłości w teście (82)** – szerokie przedziały ufności; różnice między najlepszymi modelami są zwykle nieistotne.
- **Założenia kosztowe** (LGD, marża, EAD) są uproszczone; wrażliwość na nie badamy w notatniku 05.

## 10. Mapa wymagań projektu

| # | Wymaganie | Gdzie |
|---|---|---|
| 01 | Dane i cel: zmienna, jednostka, horyzont, decyzja; rozkłady, braki, leakage | `01_dane_i_cel` – sekcje 1, 5–10 |
| 02 | Benchmark + drzewo, RF, XGBoost, MLP; LSTM tylko dla sekwencji | `02_modele_i_walidacja` – tabela modeli, strojenie; uzasadnienie pominięcia LSTM |
| 03 | Osobny test, strojenie tylko na treningu, chronologia / grupowanie | `01` sekcja 3, `02` schemat walidacji, `StratifiedGroupKFold` |
| 04 | ROC-AUC, PR-AUC/F1, macierz pomyłek, próg; metryka finansowa | `03_metryki_i_ekonomia` – sekcje 1–5 |
| 05 | SHAP globalnie (bar/beeswarm) i lokalnie (waterfall); 2 czynniki; zaskakująca predykcja; SHAP ≠ przyczynowość | `04_xai_shap` – sekcje 2–6 |
| 06 | Plot twist / test odporności | `05_test_odpornosci` – test 1 (horyzont) + testy 2–5 |
| 07 | Notebook, slajdy, README (źródło, instalacja, uruchomienie, seed); odtwarzalność | ten plik, `slides/`, `scripts/run_all.py` |

## 11. Bibliografia

- Tomczak, S. (2016). *Polish Companies Bankruptcy* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F600
- Zięba, M., Tomczak, S. K., Tomczak, J. M. (2016). Ensemble boosted trees with synthetic features generation in application to bankruptcy prediction. *Expert Systems with Applications*, 58, 93–101.
- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. *The Journal of Finance*, 23(4), 589–609.
- Altman, E. I. (1983). *Corporate Financial Distress*. Wiley (model Z′ dla spółek niepublicznych).
- Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of KDD 2016*.
- Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017*.
- Lundberg, S. M. i in. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, 2, 56–67.
- Saito, T., Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS ONE*, 10(3).
- Basel Committee on Banking Supervision. *The Basel Framework*, CRE32 – IRB approach: risk components (LGD w podejściu F-IRB).
