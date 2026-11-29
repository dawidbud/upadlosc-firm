# Slajdy – proponowana struktura (ok. 12 slajdów, 10–12 minut)

Umieśćcie tu finalną prezentację (np. `prezentacja.pdf`). Wszystkie wykresy generują notatniki w katalogu `reports/figures/`, a tabele drukuje `python scripts/results_to_markdown.py`.

| # | Slajd | Treść | Wykres / źródło |
|---|---|---|---|
| 1 | Tytuł | Upadłość polskich przedsiębiorstw – czy kombinacje wskaźników poprawią ocenę ryzyka? Grupa 5 | – |
| 2 | Problem i decyzja | zmienna, jednostka, horyzont 1 rok, decyzja kredytowa, koszty FN/FP (8:1) | tabela z `01`, sekcja 1 |
| 3 | Dane | UCI/EMIS, 5 910 firm-lat, 6,9% upadłych, 64 wskaźniki | `01_rozklad_klas.png` |
| 4 | Pułapki w danych | skośność, informacyjne braki (X21, X27), duplikaty, brak dat i ID | `01_braki_wg_klas.png` |
| 5 | Walidacja bez przecieków | schemat: test 20% grupowy → CV 5× → OOF → próg | schemat z `02` |
| 6 | Wyniki | tabela metryk + PR-AUC z CI | `03_pr_auc_ci.png`, `03_roc_pr_test.png` |
| 7 | Ekonomia decyzji | koszt vs próg, macierze pomyłek, oszczędność na 1 000 wniosków | `03_koszt_vs_prog.png`, `03_macierze_pomylek.png` |
| 8 | SHAP globalnie | najważniejsze wskaźniki i ich kierunek | `04_shap_beeswarm.png` |
| 9 | SHAP lokalnie | waterfall typowego bankruta + zaskakująca predykcja | `04_shap_waterfall_*.png` |
| 10 | 🎬 Plot twist | model 1-roczny w horyzoncie 2–5 lat | `05_plot_twist_horyzont.png` |
| 11 | Ograniczenia | braki jako sygnał, redundancja cech, SHAP ≠ przyczynowość | `05_braki_jako_sygnal.png` |
| 12 | Wnioski | odpowiedź na H1–H3 + rekomendacja dla banku | `03`, sekcja 7 |
