# Zadanie 19 - Auditing - Historia zmian

## 1. Cel zadania

Implementacja automatycznego audytu operacji ORM
INSERT, UPDATE i DELETE przy uzyciu SQLAlchemy.

## 2. Technologie

- SQLAlchemy: 2.1.9
- SQLite: 3.45.1
- Python, JSON, SQLAlchemy ORM.

## 3. Architektura bazy danych

```mermaid
erDiagram
    products {
        int id PK
        string name
        string category
        decimal price
        int stock
    }
    audit_log {
        int id PK
        string table_name
        int record_id
        string action
        json old_value
        json new_value
        datetime timestamp
        string user
    }
    products ||..o{ audit_log : historia_logiczna
```

Relacja jest logiczna, bez klucza obcego.
Historia pozostaje dostepna po usunieciu produktu.

## 4. Event listeners

| Listener | Przeznaczenie |
|---|---|
| after_insert | Zapis nowego stanu |
| before_update | Zapis starego i nowego stanu |
| before_delete | Pobranie stanu przed usunieciem |
| after_delete | Zapis historii usuniecia |

## 5. Mechanizm transakcyjny

```mermaid
flowchart TD
    A[Operacja ORM] --> B[Event listener]
    B --> C[Zapis produktu i audytu]
    C --> D{Wynik transakcji}
    D -->|Commit| E[Zapis obu operacji]
    D -->|Rollback| F[Wycofanie obu operacji]
```

## 6. Dane poczatkowe

| ID | Produkt | Kategoria | Cena PLN | Ilosc |
|---:|---|---|---:|---:|
| 1 | Laptop | Komputery | 3000.00 | 10 |
| 2 | Monitor | Komputery | 850.50 | 5 |
| 3 | Tablet | Elektronika | 1200.99 | 8 |
| 4 | Klawiatura | Akcesoria | 199.99 | 15 |
| 5 | Mysz | Akcesoria | 89.99 | 20 |

## 7. Pelna historia audytu

| Log ID | Record ID | Operacja | Uzytkownik |
|---:|---:|---|---|
| 1 | 1 | INSERT | admin |
| 2 | 2 | INSERT | admin |
| 3 | 3 | INSERT | admin |
| 4 | 4 | INSERT | admin |
| 5 | 5 | INSERT | admin |
| 6 | 1 | UPDATE | manager |
| 7 | 2 | UPDATE | manager |
| 8 | 1 | UPDATE | operator |
| 9 | 3 | DELETE | operator |
| 10 | 4 | UPDATE | warehouse |

## 8. Migawki JSON

### Log 1 - INSERT

Uzytkownik: `admin`

**Stan przed operacja:**

```json
null
```

**Stan po operacji:**

```json
{
    "category": "Komputery",
    "id": 1,
    "name": "Laptop",
    "price": "3000.00",
    "stock": 10
}
```

### Log 2 - INSERT

Uzytkownik: `admin`

**Stan przed operacja:**

```json
null
```

**Stan po operacji:**

```json
{
    "category": "Komputery",
    "id": 2,
    "name": "Monitor",
    "price": "850.50",
    "stock": 5
}
```

### Log 3 - INSERT

Uzytkownik: `admin`

**Stan przed operacja:**

```json
null
```

**Stan po operacji:**

```json
{
    "category": "Elektronika",
    "id": 3,
    "name": "Tablet",
    "price": "1200.99",
    "stock": 8
}
```

### Log 4 - INSERT

Uzytkownik: `admin`

**Stan przed operacja:**

```json
null
```

**Stan po operacji:**

```json
{
    "category": "Akcesoria",
    "id": 4,
    "name": "Klawiatura",
    "price": "199.99",
    "stock": 15
}
```

### Log 5 - INSERT

Uzytkownik: `admin`

**Stan przed operacja:**

```json
null
```

**Stan po operacji:**

```json
{
    "category": "Akcesoria",
    "id": 5,
    "name": "Mysz",
    "price": "89.99",
    "stock": 20
}
```

### Log 6 - UPDATE

Uzytkownik: `manager`

**Stan przed operacja:**

```json
{
    "category": "Komputery",
    "id": 1,
    "name": "Laptop",
    "price": "3000.00",
    "stock": 10
}
```

**Stan po operacji:**

```json
{
    "category": "Komputery",
    "id": 1,
    "name": "Laptop",
    "price": "3500.00",
    "stock": 8
}
```

### Log 7 - UPDATE

Uzytkownik: `manager`

**Stan przed operacja:**

```json
{
    "category": "Komputery",
    "id": 2,
    "name": "Monitor",
    "price": "850.50",
    "stock": 5
}
```

**Stan po operacji:**

```json
{
    "category": "Komputery",
    "id": 2,
    "name": "Monitor",
    "price": "850.50",
    "stock": 4
}
```

### Log 8 - UPDATE

Uzytkownik: `operator`

**Stan przed operacja:**

```json
{
    "category": "Komputery",
    "id": 1,
    "name": "Laptop",
    "price": "3500.00",
    "stock": 8
}
```

**Stan po operacji:**

```json
{
    "category": "Komputery",
    "id": 1,
    "name": "Laptop Pro",
    "price": "3500.00",
    "stock": 8
}
```

### Log 9 - DELETE

Uzytkownik: `operator`

**Stan przed operacja:**

```json
{
    "category": "Elektronika",
    "id": 3,
    "name": "Tablet",
    "price": "1200.99",
    "stock": 8
}
```

**Stan po operacji:**

```json
null
```

### Log 10 - UPDATE

Uzytkownik: `warehouse`

**Stan przed operacja:**

```json
{
    "category": "Akcesoria",
    "id": 4,
    "name": "Klawiatura",
    "price": "199.99",
    "stock": 15
}
```

**Stan po operacji:**

```json
{
    "category": "Akcesoria",
    "id": 4,
    "name": "Klawiatura",
    "price": "199.99",
    "stock": 12
}
```

## 9. Statystyki operacji

| Operacja | Liczba |
|---|---:|
| INSERT | 5 |
| UPDATE | 4 |
| DELETE | 1 |
| Lacznie | 10 |

## 10. Statystyki uzytkownikow

| Uzytkownik | Liczba operacji |
|---|---:|
| admin | 5 |
| manager | 2 |
| operator | 2 |
| warehouse | 1 |

## 11. Historyczne wersje laptopa

| Wersja | Operacja | Nazwa | Cena | Ilosc |
|---:|---|---|---:|---:|
| 1 | INSERT | Laptop | 3000.00 | 10 |
| 2 | UPDATE | Laptop | 3500.00 | 8 |
| 3 | UPDATE | Laptop Pro | 3500.00 | 8 |

## 12. Odtwarzanie usunietego produktu

Stan tabletu przed operacja DELETE:

```json
{
    "category": "Elektronika",
    "id": 3,
    "name": "Tablet",
    "price": "1200.99",
    "stock": 8
}
```

Odtwarzanie jest operacja odczytu.
Nie powoduje ponownego utworzenia produktu.

## 13. Aktualny stan magazynu

| Produkt | Cena PLN | Ilosc | Wartosc PLN |
|---|---:|---:|---:|
| Laptop Pro | 3500.00 | 8 | 28000.00 |
| Monitor | 850.50 | 4 | 3402.00 |
| Klawiatura | 199.99 | 12 | 2399.88 |
| Mysz | 89.99 | 20 | 1799.80 |

Wartosc magazynu: **35601.68 PLN**

## 14. Kontrola rollback

- Logi przed operacja: 10
- Logi podczas operacji: 11
- Logi po rollback: 10
- Status: PASS

## 15. Kontrola integralnosci

- Integralnosc SQLite: ok
- Wszystkie logi: 10
- Wszystkie rekordy: 5
- Aktywne rekordy: 4
- Usuniete rekordy: 1
- Zweryfikowane rekordy: 5
- Liczba bledow: 0
- Status: PASS

## 16. Realizacja wymagan

| Wymaganie | Status demonstracji |
|---|---|
| Model AuditLog | PASS |
| Automatyczny INSERT | PASS |
| Automatyczny UPDATE | PASS |
| Automatyczny DELETE | PASS |
| Historia zmian | PASS |
| Odtwarzanie stanu sprzed zmiany | PASS |
| Rollback | PASS |

## 17. Ograniczenia

- Audyt obejmuje standardowe operacje ORM.
- Bezposredni SQL i bulk DML moga ominac listenery.
- Pole user jest kontekstem sesji, nie systemem uwierzytelniania.
- Historia nie jest kryptograficznie zabezpieczona.
- Kontrola spojnosci nie wykrywa kazdej manipulacji.
- SQLite nie gwarantuje dokladnej arytmetyki Decimal.
- Timestamp oznacza czas operacji, nie czas commit.
- Demonstracja wykorzystuje niezalezna baze w pamieci.

## 18. Wnioski

System zapisuje migawki przed i po operacjach ORM.
Historia pozwala odtworzyc stan usunietych rekordow.
Zmiany danych i wpisy audytowe sa objete wspolna transakcja.
Wyniki dotycza przeprowadzonej demonstracji.
