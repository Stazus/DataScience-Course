# Lekcja 14 - Zadanie 17

## Performance: Bulk Insert

## 1. Cel eksperymentu

Porownanie wydajnosci trzech metod zapisu produktow do bazy SQLite.

Kazda metoda zapisuje identyczny dataset.

## 2. Srodowisko techniczne

| Parametr | Wartosc |
|---|---|
| python | 3.12.3 |
| system | Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39 |
| sqlalchemy | 2.1.9 |
| pandas | 3.0.6 |
| numpy | 2.5.4 |
| sqlite | 3.45.1 |
| journal_mode | delete |
| synchronous | 2 |
| page_size | 4096 |

- Rozpoczecie: 2026-12-02T22:46:30.914765+01:00
- Zakonczenie: 2026-12-02T22:50:10.560999+01:00

## 3. Charakterystyka datasetu

| Parametr | Wartosc |
|---|---:|
| Produkty | 10,000 |
| Kategorie | 10 |
| Unikalne nazwy | 10,000 |
| Brakujace wartosci | 0 |
| Random seed | 42 |
| Minimalna cena | 4.14 PLN |
| Maksymalna cena | 9999.77 PLN |
| Srednia cena | 4966.53 PLN |
| Mediana ceny | 4988.98 PLN |
| Suma cen | 49,665,326.49 PLN |
| Pamiec DataFrame | 0.4232 MiB |

### Rozklad kategorii

| Kategoria | Produkty | Udzial |
|---|---:|---:|
| AGD | 1,022 | 10.22% |
| Dom i ogrod | 959 | 9.59% |
| Elektronika | 979 | 9.79% |
| Komputery | 1,043 | 10.43% |
| Kosmetyki | 982 | 9.82% |
| Ksiazki | 956 | 9.56% |
| Obuwie | 1,046 | 10.46% |
| Odziez | 971 | 9.71% |
| Sport | 1,031 | 10.31% |
| Zabawki | 1,011 | 10.11% |

## 4. Porownywane metody

### Metoda 1 - add() + commit per row

- Osobny obiekt ORM dla kazdego produktu.
- Osobny commit dla kazdego rekordu.
- 10,000 transakcji zapisu na pomiar.

### Metoda 2 - add_all() + single commit

- Utworzenie listy obiektow ORM.
- Dodanie wszystkich obiektow przez add_all().
- Jeden commit na koncu.

### Metoda 3 - Pandas to_sql(multi)

- Bez tworzenia obiektow Product dla kazdego rekordu.
- Wielowierszowe instrukcje INSERT.
- Rozmiar partii: 200 produktow.
- Liczba partii na pomiar: 50.
- Jedna transakcja dla wszystkich partii.

## 5. Metodologia pomiarow

- Liczba produktow na pomiar: 10,000.
- Powtorzenia kazdej metody: 3.
- Laczna liczba pomiarow: 9.
- Pomiar czasu: time.perf_counter().
- Identyczny DataFrame dla wszystkich metod.
- Czyszczenie tabeli przed kazdym pomiarem.
- Rotacyjna kolejnosc metod.
- Generowanie danych poza pomiarem.
- Weryfikacja danych poza pomiarem.
- Commit i przygotowanie obiektow wewnatrz metody sa uwzglednione w czasie.

## 6. Surowe wyniki

| Metoda | Powtorzenie | Rekordy | Czas [s] | Rekordy/s |
|---|---:|---:|---:|---:|
| add() + commit per row | 1 | 10,000 | 76.582073 | 130.58 |
| add_all() + single commit | 1 | 10,000 | 0.478220 | 20,910.87 |
| Pandas to_sql(multi) | 1 | 10,000 | 0.361288 | 27,678.74 |
| add_all() + single commit | 2 | 10,000 | 0.492492 | 20,304.88 |
| Pandas to_sql(multi) | 2 | 10,000 | 0.361173 | 27,687.60 |
| add() + commit per row | 2 | 10,000 | 72.430877 | 138.06 |
| Pandas to_sql(multi) | 3 | 10,000 | 0.362930 | 27,553.51 |
| add() + commit per row | 3 | 10,000 | 66.418977 | 150.56 |
| add_all() + single commit | 3 | 10,000 | 0.516506 | 19,360.87 |

Lacznie zapisano: **90,000 rekordow**.

Czas samego zapisu: 218.004536 s.

Czas calego benchmarku: 219.646045 s.

## 7. Porownanie wydajnosci

| Metoda | Srednia [s] | Rekordy/s | Speedup | Redukcja czasu |
|---|---:|---:|---:|---:|
| add() + commit per row | 71.810642 | 139.26 | 1.00x | 0.00% |
| add_all() + single commit | 0.495739 | 20,171.89 | 144.86x | 99.31% |
| Pandas to_sql(multi) | 0.361797 | 27,639.81 | 198.48x | 99.50% |

Speedup = sredni czas metody 1 / sredni czas badanej metody.

Rekordy/s = liczba rekordow / sredni czas zapisu.

## 8. Analiza statystyczna

| Metoda | Minimum [s] | Maksimum [s] | Std [s] | CV [%] |
|---|---:|---:|---:|---:|
| add() + commit per row | 66.418977 | 76.582073 | 5.109858 | 7.12 |
| add_all() + single commit | 0.478220 | 0.516506 | 0.019348 | 3.90 |
| Pandas to_sql(multi) | 0.361173 | 0.362930 | 0.000983 | 0.27 |

Odchylenie standardowe obliczono dla proby.

CV = odchylenie standardowe / srednia * 100%.

Najmniejsza zmiennosc: **Pandas to_sql(multi)**, CV = 0.27%.

## 9. Tekstowe porownanie czasow

```text
add() + commit per row         ████████████████████████████████████████ 71.810642 s
add_all() + single commit      █                                        0.495739 s
Pandas to_sql(multi)           █                                        0.361797 s
```

Krotszy slupek oznacza lepszy wynik.

Najwolniejsza metoda otrzymuje 40 znakow.
Minimalna dlugosc dodatniego slupka to jeden znak.

## 10. Transakcje i batching

| Parametr | Metoda 1 | Metoda 2 | Metoda 3 |
|---|---:|---:|---:|
| Rekordy na pomiar | 10,000 | 10,000 | 10,000 |
| Commity na pomiar | 10,000 | 1 | 1 |
| Commity we wszystkich powtorzeniach | 30,000 | 3 | 3 |
| Partie Pandas na pomiar | - | - | 50 |

Czeste commity zwiekszaja koszt obslugi transakcji i synchronizacji danych z dyskiem.

Metoda 2 ogranicza liczbe commitow.

Metoda 3 dodatkowo wykorzystuje wielowierszowe INSERT.

Liczby commitow wynikaja z implementacji metod. Nie byly mierzone licznikami zdarzen podczas wlasciwego benchmarku.

## 11. Weryfikacja identycznosci danych

Logiczna suma kontrolna SHA-256:

```text
47887c46e0143a1c0fd0a62be08241b95de71a87554266f8e9fd4fc3b95bb0c6
```

| Pomiar | Metoda | Zgodnosc |
|---:|---|---|
| 1 | add() + commit per row | OK |
| 2 | add_all() + single commit | OK |
| 3 | Pandas to_sql(multi) | OK |
| 4 | add_all() + single commit | OK |
| 5 | Pandas to_sql(multi) | OK |
| 6 | add() + commit per row | OK |
| 7 | Pandas to_sql(multi) | OK |
| 8 | add() + commit per row | OK |
| 9 | add_all() + single commit | OK |

Weryfikacja obejmuje liczbe rekordow, identyfikatory, nazwy, kategorie, ceny, sume cen i SHA-256.

## 12. Atomowosc transakcji

| Metoda | Zachowanie w przypadku bledu zapisu |
|---|---|
| Metoda 1 | Wczesniejsze commity pozostaja w bazie |
| Metoda 2 | Wycofanie calej transakcji |
| Metoda 3 | Wycofanie wszystkich partii transakcji |

Zachowanie potwierdzono we wczesniejszych testach na tymczasowych bazach SQLite.

## 13. Ranking metod

1. **Pandas to_sql(multi)** - 0.361797 s.
2. **add_all() + single commit** - 0.495739 s.
3. **add() + commit per row** - 71.810642 s.

## 14. Ograniczenia eksperymentu

- Wyniki dotycza konkretnego komputera i srodowiska WSL2.
- Wykorzystano SQLite, a nie serwerowa baze danych.
- Wykonano tylko trzy powtorzenia kazdej metody.
- Wyniki moga zalezec od obciazenia systemu i dysku.
- Czyszczenie tabeli nie odtwarza fizycznie pliku bazy.
- Rozmiar partii Pandas wynosi 200 rekordow.
- Nie badano innych rozmiarow partii.
- Typ Float nie jest optymalnym typem dla produkcyjnych danych finansowych.
- Wyniki nie dowodza uniwersalnej przewagi jednej metody we wszystkich zastosowaniach.

## 15. Wnioski koncowe

Najszybsza metoda: **Pandas to_sql(multi)**.

- Sredni czas: 0.361797 s.
- Speedup: 198.48x.
- Redukcja czasu: 99.50%.
- Wydajnosc: 27,639.81 rekordow/s.

Jeden commit, wielowierszowe INSERT oraz brak koniecznosci tworzenia osobnego obiektu ORM dla kazdego produktu ograniczaja narzut zapisu.

Eksperyment pokazuje znaczenie transakcji oraz batchingu w procesach przetwarzania danych.

Raport wygenerowany automatycznie na podstawie zapisanych pomiarow.
