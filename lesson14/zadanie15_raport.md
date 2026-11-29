# Lekcja 14 - Zadanie 15
## Optymalizacja typów danych

## 1. Cel zadania

Optymalizacja tabeli transactions zawierającej 1 000 000 rekordów oraz pomiar oszczędności przestrzeni dyskowej.

## 2. Środowisko testowe

- Python: 3.12.3
- SQLAlchemy ORM i Core
- SQLite
- Trzy niezależne bazy danych
- Random seed: 42
- Rozmiar partii: 10,000

## 3. Porównanie modeli

| Pole | Original | Optimized | Compact |
|---|---|---|---|
| id | String(36) | BinaryUUID | BinaryUUID |
| amount | Float | Numeric(7,2) | MoneyCents |
| status | String(20) | Enum | StatusCode |

BinaryUUID zapisuje UUID jako 16 bajtów.
MoneyCents zapisuje kwoty jako całkowitą liczbę groszy.
StatusCode zapisuje status jako liczbę 1, 2 lub 3.

## 4. Analiza sys.getsizeof()

| Obiekt Python | Rozmiar w bajtach |
|---|---:|
| uuid_string | 77 |
| uuid_object | 64 |
| uuid_binary | 49 |
| amount_float | 24 |
| amount_decimal | 104 |
| amount_cents | 28 |
| status_pending | 48 |
| status_completed | 50 |
| status_failed | 47 |
| status_code | 28 |

| Reprezentacja | Suma rozmiarów obiektów [B] |
|---|---:|
| Original | 149.33 |
| Optimized | 201.33 |
| Compact | 105.00 |

sys.getsizeof() mierzy płytki rozmiar obiektów Python, a nie rzeczywiste zużycie pamięci całej aplikacji ani rozmiar pliku SQLite.

Porównywane reprezentacje są przybliżeniem typów używanych do przechowywania danych. Nie są pomiarem kompletnych obiektów ORM.

## 5. Teoretyczna kalkulacja oszczędności

UUID tekstowy: 36 bajtów.
UUID binarny: 16 bajtów.

Oszczędność na jednym UUID: 20 bajtów.

20 B x 1 000 000 = 20 000 000 B = 20 MB.

Uproszczone założenia:

- Float i Numeric: szacunkowo 8 B.
- Średnia długość statusu tekstowego: 22/3 B.
- Kwota w groszach: maksymalnie 3 B ładunku liczby całkowitej SQLite.
- Średni ładunek kodu statusu: 2/3 B przy równomiernym rozkładzie.

| Model | Szacunkowy ładunek pól [B/rekord] |
|---|---:|
| Original | 51.33 |
| Optimized | 31.33 |
| Compact | 19.67 |

Teoretyczna oszczędność dla miliona rekordów:

- Optimized: około 20.00 MB.
- Compact: około 31.67 MB.

Szacunki nie uwzględniają indeksów, nagłówków rekordów, stron B-tree ani wolnego miejsca wewnątrz stron. SQLite stosuje zmienną długość reprezentacji liczb.

## 6. Metodologia eksperymentu

- Identyczne dane dla wszystkich trzech modeli.
- Powtarzalne identyfikatory UUID v5.
- Kwoty od 0 do 10000, z dokładnością do grosza.
- Trzy dozwolone statusy.
- Masowy zapis SQLAlchemy Core.
- Identyczna struktura logiczna tabel.
- Klucz główny i indeks UUID w każdej bazie.
- Brak operacji VACUUM po zapisie.

## 7. Rzeczywiste rozmiary baz danych

| Model | Rekordy | Bajty | MB | MiB | B/rekord |
|---|---:|---:|---:|---:|---:|
| Original | 1,000,000 | 112,898,048 | 112.8980 | 107.6680 | 112.8980 |
| Optimized | 1,000,000 | 69,476,352 | 69.4764 | 66.2578 | 69.4764 |
| Compact | 1,000,000 | 57,692,160 | 57.6922 | 55.0195 | 57.6922 |

MB = 1 000 000 B.
MiB = 1 048 576 B.

## 8. Rzeczywiste oszczędności

| Porównanie | Bajty | MB | MiB | Procent |
|---|---:|---:|---:|---:|
| Optimized vs Original | 43,421,696 | 43.4217 | 41.4102 | 38.4610% |
| Compact vs Original | 55,205,888 | 55.2059 | 52.6484 | 48.8989% |
| Compact vs Optimized | 11,784,192 | 11.7842 | 11.2383 | 16.9614% |

## 9. Analiza tabel i indeksów

| Model | Strony | Wolne strony | Rozmiar strony [B] | Integralność |
|---|---:|---:|---:|---|
| Original | 27,563 | 0 | 4096 | ok |
| Optimized | 16,962 | 0 | 4096 | ok |
| Compact | 14,085 | 0 | 4096 | ok |

| Model | Obiekt | Strony | Rozmiar MB | Payload MB | Unused MB |
|---|---|---:|---:|---:|---:|
| Original | sqlite_autoindex_transactions_1 | 12,392 | 50.7576 | 41.9671 | 5.6418 |
| Original | sqlite_schema | 1 | 0.0041 | 0.0005 | 0.0035 |
| Original | transactions | 15,170 | 62.1363 | 55.2746 | 0.6208 |
| Optimized | sqlite_autoindex_transactions_1 | 6,792 | 27.8200 | 21.9671 | 2.7714 |
| Optimized | sqlite_schema | 1 | 0.0041 | 0.0005 | 0.0035 |
| Optimized | transactions | 10,169 | 41.6522 | 35.2746 | 0.2216 |
| Compact | sqlite_autoindex_transactions_1 | 6,792 | 27.8200 | 21.9671 | 2.7714 |
| Compact | sqlite_schema | 1 | 0.0041 | 0.0005 | 0.0035 |
| Compact | transactions | 7,292 | 29.8680 | 23.6343 | 0.1265 |

## 10. Prognoza skalowania

| Rekordy | Original GB | Optimized GB | Compact GB | Oszczędność Compact GB |
|---|---:|---:|---:|---:|
| 1,000,000 | 0.1129 | 0.0695 | 0.0577 | 0.0552 |
| 10,000,000 | 1.1290 | 0.6948 | 0.5769 | 0.5521 |
| 100,000,000 | 11.2898 | 6.9476 | 5.7692 | 5.5206 |
| 1,000,000,000 | 112.8980 | 69.4764 | 57.6922 | 55.2059 |

Prognoza liniowa, a nie rzeczywisty pomiar większych baz danych.

## 11. Ograniczenia i wnioski

- SQLite nie rezerwuje 20 bajtów dla String(20).
- Enum SQLAlchemy jest przechowywany w SQLite jako tekst z ograniczeniem CHECK.
- Numeric w SQLite nie gwarantuje dokładnego dziesiętnego formatu zapisu.
- MoneyCents zapewnia dokładny zapis groszy.
- Agregacje MoneyCents należy wykonywać na surowych liczbach całkowitych, a następnie przeliczać wynik na jednostki pieniężne.
- Walidatory ORM nie są uruchamiane przez masowe operacje SQLAlchemy Core.
- Wyniki zależą od danych, indeksów i silnika bazodanowego.
- Wyników SQLite nie należy bezpośrednio przenosić na PostgreSQL.
- Niezależne transakcje trzech baz nie zapewniają wspólnej atomowości zapisu.

## 12. Rekomendowany model

TransactionOptimized realizuje podstawowe wymagania zadania: BinaryUUID, Numeric i Enum.

TransactionCompact stanowi dodatkową optymalizację dostosowaną do SQLite.

Model Optimized oszczędza 43.4217 MB (38.4610%).

Model Compact oszczędza 55.2059 MB (48.8989%).

Rekomendowany dla badanego przypadku: **TransactionCompact**.

Model zapewnia najmniejszy rozmiar bazy, dokładne przechowywanie kwot w groszach oraz czytelne typy Python dzięki TypeDecorator.
