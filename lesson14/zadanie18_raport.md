# Lekcja 14 - Zadanie 18

## Soft Delete Pattern

## 1. Cel zadania

Implementacja logicznego usuwania rekordow z wykorzystaniem SQLAlchemy ORM.

Rekord usuniety logicznie pozostaje w bazie, ale nie jest widoczny w domyslnych zapytaniach.

## 2. Srodowisko

- SQLAlchemy: 2.1.9
- SQLite: 3.45.1
- Baza lokalna: soft_delete.db
- Demonstracja: SQLite in-memory
- Random seed: 42
- Liczba produktow: 20

## 3. Model danych

| Kolumna | Typ | Ograniczenia |
|---|---|---|
| id | Integer | Primary Key |
| name | String(100) | NOT NULL |
| category | String(50) | NOT NULL |
| price | Numeric(10,2) | NOT NULL |
| is_deleted | Boolean | NOT NULL, default False |
| deleted_at | DateTime | Nullable |

## 4. Schemat modelu

```mermaid
erDiagram
    PRODUCTS {
        int id PK
        string name
        string category
        decimal price
        boolean is_deleted
        datetime deleted_at
    }
```

## 5. SoftDeleteMixin

Klasa wielokrotnego uzytku udostepnia kolumny is_deleted oraz deleted_at.

Metody:

- soft_delete()
- delete()
- restore()
- get_deleted_at_utc()

## 6. SoftDeleteSession

Nadpisana metoda Session.delete() wykonuje logiczne usuwanie modeli SoftDeleteMixin.

Pozostale modele zachowuja standardowe zachowanie SQLAlchemy.

## 7. Domyslny zakres zapytan

Mechanizm do_orm_execute oraz with_loader_criteria automatycznie filtruje aktywne rekordy ORM.

```python
select(Product)
```

Odczyt wszystkich rekordow:

```python
select(Product).execution_options(
    include_deleted=True
)
```

## 8. Funkcje dostepu do danych

| Funkcja | Przeznaczenie |
|---|---|
| get_active_products() | Aktywne produkty |
| get_deleted_products() | Usuniete logicznie |
| get_all_products() | Wszystkie rekordy |
| get_product_by_id() | Wyszukiwanie wedlug ID |
| get_soft_delete_statistics() | Statystyki |
| restore_product() | Przywracanie wedlug ID |
| permanently_delete() | Trwale usuwanie |

## 9. Cykl zycia rekordu

```mermaid
flowchart TD
    A[Aktywny rekord]
    B[Logicznie usuniety]
    C[Fizycznie usuniety]
    A -->|soft_delete| B
    B -->|restore| A
    B -->|permanently_delete| C
```

## 10. Wyniki demonstracji

| Etap | Wszystkie | Aktywne | Usuniete |
|---|---:|---:|---:|
| Poczatkowy dataset | 20 | 20 | 0 |
| Soft Delete | 20 | 15 | 5 |
| Restore | 20 | 17 | 3 |
| Permanent Delete | 18 | 17 | 1 |
| Przed rollback | 17 | 17 | 0 |
| Po rollback | 18 | 17 | 1 |

## 11. Operacje na produktach

- Logicznie usuniete ID: [2, 5, 8, 13, 18]
- Przywrocone ID: [2, 13]
- Fizycznie usuniete ID: [5, 8]
- Koncowe logicznie usuniete ID: [18]

## 12. Statystyki finansowe

| Parametr | Wartosc PLN |
|---|---:|
| Poczatkowa wartosc produktow | 38727.20 |
| Wartosc przywroconych produktow | 5281.28 |
| Wartosc fizycznie usunietych | 2193.52 |
| Koncowa wartosc wszystkich | 36533.68 |
| Koncowa wartosc aktywnych | 36357.05 |
| Koncowa wartosc usunietych | 176.63 |

## 13. Instrukcje SQL

Logiczne usuwanie:

```sql
UPDATE products
SET is_deleted = 1, deleted_at = ?
WHERE id = ?;
```

Przywracanie:

```sql
UPDATE products
SET is_deleted = 0, deleted_at = NULL
WHERE id = ?;
```

Trwale usuwanie:

```sql
DELETE FROM products WHERE id = ?;
```

## 14. Zabezpieczenia

- Piec ograniczen CHECK.
- Spojnosc is_deleted i deleted_at.
- Ochrona aktywnych rekordow przed hard delete.
- Kontrola przynaleznosci obiektu do sesji.
- Brak automatycznego commit() w metodach.
- Obsluga rollback().
- Idempotentne logiczne usuwanie i przywracanie.

## 15. Walidacja demonstracji

| Mechanizm | Wynik |
|---|---|
| Domyslny filtr | PASS |
| Odczyt usunietych rekordow | PASS |
| Ochrona aktywnego produktu | PASS |
| Trwale usuwanie | PASS |
| Brak restore po hard delete | PASS |
| Rollback | PASS |

## 16. Ograniczenia

- SQLite nie zachowuje informacji o strefie czasowej w typie DateTime.
- Daty usuniecia interpretowane sa jako UTC.
- SQLite Numeric nie zapewnia natywnej dokladnej arytmetyki dziesietnej.
- Surowy SQL oraz operacje bulk DELETE moga ominac zabezpieczenia sesji.
- Session.get() moze korzystac z identity map.
- Zalecana funkcja get_product_by_id() wykonuje jawne zapytanie z filtrem.
- Przywracanie nie zachowuje historii poprzednich usuniec.
- Rozwiazanie nie implementuje pelnego audytu ani kontroli uprawnien uzytkownikow.

## 17. Realizacja wymagan

| Wymaganie | Status |
|---|---|
| Model z Soft Delete | Zrealizowane |
| is_deleted Boolean | Zrealizowane |
| deleted_at DateTime | Zrealizowane |
| Metoda soft_delete() | Zrealizowane |
| Nadpisanie delete() | Zrealizowane |
| Domyslny query scope | Zrealizowane |
| permanently_delete() | Zrealizowane |
| Demonstracja dzialania | Zrealizowane |

## 18. Wnioski

Soft Delete pozwala zachowac rekordy i przywracac je bez ponownego tworzenia.

Permanent Delete umozliwia fizyczne usuniecie rekordow.

Demonstracja wykonuje operacje w niezaleznej bazie w pamieci RAM.

Wszystkie etapy demonstracji zakonczone pomyslnie.
