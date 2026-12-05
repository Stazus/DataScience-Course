# Zadanie 20 – Multi-tenant Database

## Lekcja 14 – Data Scientist – LearnIT

**Autor:** Stanisław Flak  
**Repozytorium:** DataScience-Course  
**Technologie:** Python, SQLAlchemy ORM, SQLite, unittest  
**Data realizacji:** 5 grudnia 2026 r.

---

## Spis treści

1. Cel zadania
2. Wymagania
3. Środowisko programistyczne
4. Struktura projektu
5. Architektura Multi-tenant Database
6. Modele i relacje
7. TenantMixin
8. Kontekst organizacji
9. TenantQuery
10. TenantSession
11. Automatyczne filtrowanie
12. Ochrona operacji zapisu
13. Relacje ORM i Identity Map
14. Ochrona struktury zapytań
15. Wykryte i usunięte problemy
16. Dane demonstracyjne
17. Testy jednostkowe i integracyjne
18. Ochrona plików
19. Instrukcja uruchomienia
20. Ograniczenia bezpieczeństwa
21. Możliwości dalszego rozwoju
22. Podsumowanie

---

## 1. Cel zadania

Celem projektu jest zaprojektowanie i zaimplementowanie
wielodostępnej bazy danych (Multi-tenant Database),
umożliwiającej przechowywanie danych wielu niezależnych
organizacji w jednej fizycznej bazie.

Każda organizacja posiada własnych użytkowników,
produkty oraz zamówienia.

Dostęp do danych odbywa się w kontekście aktualnie
wybranej organizacji.

Głównym założeniem jest ograniczenie ryzyka przypadkowego
odczytu lub modyfikacji danych należących do innego tenanta.

---

## 2. Wymagania

| Wymaganie | Realizacja |
|---|---|
| Pole organization_id w każdej tabeli | Zrealizowano |
| Automatyczne filtrowanie zapytań | Zrealizowano |
| Kontekst aktualnej organizacji | Zrealizowano |
| Custom Query class | TenantQuery |
| Funkcja set_organization(id) | Zrealizowano |
| Demonstracja trzech organizacji | Alpha, Beta, Gamma |
| Separacja danych | Potwierdzona w testowanych scenariuszach |
| Ochrona przed wyciekiem danych | Wielowarstwowe zabezpieczenia ORM |

---

## 3. Środowisko programistyczne

| Element | Wersja |
|---|---|
| System | Ubuntu / WSL2 |
| Python | 3.12.3 |
| SQLAlchemy | 2.1.9 |
| SQLite | 3.45.1 |
| Środowisko wirtualne | ds_env |
| Framework testowy | unittest |
| Kontrola wersji | Git / GitHub |

Wersje bibliotek zostały odczytane bezpośrednio
ze środowiska wykonawczego.

---

## 4. Struktura projektu

```text
DataScience-Course/
└── lesson14/
    ├── zadanie20.py
    ├── zadanie20_test.py
    ├── zadanie20_raport.md
    └── multi_tenant.db
```

Plik `multi_tenant.db` jest przewidziany jako lokalna
baza danych i nie jest przeznaczony do publikacji w Git.

Testy wykorzystują bazę SQLite działającą w pamięci.

### Rozmiar implementacji przed dodaniem CLI

| Plik | Liczba linii |
|---|---:|
| zadanie20.py | 2087 |
| zadanie20_test.py | 3733 |
| Łącznie | 5820 |

Kod aplikacji został podzielony na 25 sekcji
odpowiadających poszczególnym elementom rozwiązania.

---

## 5. Architektura Multi-tenant Database

Zastosowano model współdzielonej bazy danych
i współdzielonego schematu:

- Shared Database.
- Shared Schema.
- Separacja rekordów przez organization_id.
- Automatyczna kontrola kontekstu organizacji.
- Zabezpieczenia na poziomie ORM.
- Ograniczenia integralności na poziomie SQLite.

```mermaid
flowchart TD
    A[Organization Context] --> B[TenantSession]
    B --> C[TenantQuery]
    B --> D[ORM Select]
    C --> E[Automatic Tenant Filter]
    D --> E
    E --> F[Statement Validation]
    F --> G[SQLite Database]
    B --> H[Write Protection]
    H --> I[Integrity Constraints]
    I --> G
    G --> J[Alpha]
    G --> K[Beta]
    G --> L[Gamma]
```

Organizacje korzystają z tych samych tabel,
ale operacje wykonywane przez chronioną sesję
są ograniczane do aktualnego kontekstu.

---

## 6. Modele i relacje

### 6.1. Diagram ERD

```mermaid
erDiagram
    ORGANIZATIONS ||--o{ USERS : contains
    ORGANIZATIONS ||--o{ PRODUCTS : contains
    ORGANIZATIONS ||--o{ ORDERS : contains
    USERS ||--o{ ORDERS : places
    PRODUCTS ||--o{ ORDERS : includes

    ORGANIZATIONS {
        int organization_id PK
        string name UK
    }

    USERS {
        int id PK
        int organization_id FK
        string name
        string email
    }

    PRODUCTS {
        int id PK
        int organization_id FK
        string name
        decimal price
        int stock
    }

    ORDERS {
        int id PK
        int organization_id FK
        int user_id FK
        int product_id FK
        int quantity
        datetime created_at
    }
```

### 6.2. Tabela organizations

| Kolumna | Typ | Ograniczenia |
|---|---|---|
| organization_id | INTEGER | PRIMARY KEY, NOT NULL |
| name | VARCHAR(150) | UNIQUE, NOT NULL |

Ograniczenie CHECK:

```sql
organization_id > 0
```

### 6.3. Tabela users

| Kolumna | Typ | Ograniczenia |
|---|---|---|
| id | INTEGER | PRIMARY KEY |
| organization_id | INTEGER | FOREIGN KEY, NOT NULL |
| name | VARCHAR(150) | NOT NULL |
| email | VARCHAR(255) | NOT NULL |

Ograniczenia unikalności:

- UNIQUE (organization_id, id)
- UNIQUE (organization_id, email)

Adres e-mail musi być unikalny w obrębie organizacji.
Różne organizacje mogą posiadać ten sam adres e-mail.

### 6.4. Tabela products

| Kolumna | Typ | Ograniczenia |
|---|---|---|
| id | INTEGER | PRIMARY KEY |
| organization_id | INTEGER | FOREIGN KEY, NOT NULL |
| name | VARCHAR(150) | NOT NULL |
| price | NUMERIC(12,2) | NOT NULL |
| stock | INTEGER | NOT NULL |

Ograniczenia:

- UNIQUE (organization_id, id)
- UNIQUE (organization_id, name)
- CHECK (price >= 0)
- CHECK (stock >= 0)

### 6.5. Tabela orders

| Kolumna | Typ | Ograniczenia |
|---|---|---|
| id | INTEGER | PRIMARY KEY |
| organization_id | INTEGER | FOREIGN KEY, NOT NULL |
| user_id | INTEGER | NOT NULL |
| product_id | INTEGER | NOT NULL |
| quantity | INTEGER | NOT NULL |
| created_at | DATETIME | NOT NULL |

Ograniczenie:

```sql
CHECK (quantity > 0)
```

### 6.6. Złożone klucze obce

```sql
FOREIGN KEY (organization_id, user_id)
REFERENCES users (organization_id, id)
ON DELETE RESTRICT
```

```sql
FOREIGN KEY (organization_id, product_id)
REFERENCES products (organization_id, id)
ON DELETE RESTRICT
```

Dzięki tym ograniczeniom zamówienie nie może wskazywać
użytkownika lub produktu należącego do innej organizacji,
gdy kontrola kluczy obcych jest aktywna.

### 6.7. Indeksy

| Indeks | Kolumny |
|---|---|
| ix_users_organization_id | organization_id |
| ix_products_organization_id | organization_id |
| ix_orders_organization_id | organization_id |
| ix_orders_organization_user | organization_id, user_id |
| ix_orders_organization_product | organization_id, product_id |

Indeksy wspierają filtrowanie danych oraz wyszukiwanie
powiązań w obrębie organizacji.

### 6.8. Konfiguracja SQLite

Silnik bazy danych aktywuje:

```sql
PRAGMA foreign_keys = ON;
PRAGMA busy_timeout = 5000;
```

Pierwsza opcja włącza kontrolę kluczy obcych.
Druga ustawia czas oczekiwania na zwolnienie blokady.

---

## 7. TenantMixin

Klasa TenantMixin zapewnia wspólne pole organization_id
dla modeli User, Product i Order.

Pole jest:

- Obowiązkowe.
- Indeksowane.
- Powiązane z tabelą organizations.
- Chronione kluczem obcym.

Dodatkowe metody:

```python
belongs_to_organization(organization_id)
ensure_organization(organization_id)
```

Metody pozwalają sprawdzić przynależność rekordu
do wskazanej organizacji.

Model Organization posiada własne pole organization_id
będące kluczem głównym.

---

## 8. Kontekst organizacji

Do przechowywania identyfikatora aktualnej organizacji
wykorzystano ContextVar.

Najważniejsze funkcje:

| Funkcja | Przeznaczenie |
|---|---|
| validate_organization_id() | Walidacja identyfikatora |
| set_organization() | Ustawienie organizacji |
| get_organization() | Pobranie kontekstu |
| require_organization() | Wymaganie aktywnego kontekstu |
| clear_organization() | Wyczyszczenie kontekstu |
| organization_scope() | Tymczasowy kontekst |

Przykład:

```python
set_organization(1)
```

Bezpieczniejsza organizacyjnie forma:

```python
with organization_scope(1):
    print(get_organization())
```

Po zakończeniu bloku przywracany jest poprzedni kontekst,
również w przypadku wystąpienia wyjątku.

ContextVar wspiera izolację kontekstów w wątkach
i zadaniach asynchronicznych.

Ustawienie kontekstu nie jest mechanizmem uwierzytelniania
ani autoryzacji użytkownika.

---

## 9. TenantQuery

TenantQuery rozszerza klasę Query biblioteki SQLAlchemy.

Odpowiada za:

- Powiązanie zapytania z kontekstem organizacji.
- Kontrolę zmiany kontekstu.
- Udostępnienie jawnego filtrowania tenantowego.
- Blokowanie zbiorczych operacji UPDATE i DELETE.

Automatyczne filtrowanie jest egzekwowane dodatkowo
przez zdarzenie do_orm_execute w TenantSession.

---

## 10. TenantSession

TenantSession rozszerza standardową klasę Session.

Sesja zostaje przypisana do organizacji w momencie
jej utworzenia.

Kontrolowane są między innymi metody:

- query()
- execute()
- scalars()
- scalar()
- get()
- add()
- add_all()
- delete()
- flush()
- commit()

Zmiana organizacji podczas korzystania z istniejącej
sesji powoduje zgłoszenie TenantSwitchError.

Fabryka sesji:

```python
factory = create_session_factory(engine)
```

Zarządzanie sesją:

```python
with tenant_session_scope(factory, 1) as session:
    users = session.query(User).all()
```

Mechanizm zarządza zatwierdzaniem transakcji,
wycofaniem zmian po błędzie i zamykaniem sesji.

---

## 11. Automatyczne filtrowanie

Wykorzystano mechanizmy SQLAlchemy:

- event.listens_for()
- do_orm_execute
- with_loader_criteria()

Filtr organization_id jest automatycznie dodawany
do obsługiwanych zapytań ORM.

Przykład:

```python
with tenant_session_scope(factory, 1) as session:
    users = session.query(User).all()
```

Logiczny odpowiednik SQL:

```sql
SELECT *
FROM users
WHERE organization_id = 1;
```

Obsługiwane i testowane scenariusze obejmują:

- Query API.
- Select API.
- Agregacje.
- Aliasy ORM.
- Podzapytania ORM.
- UNION ALL.
- Lazy loading.
- Joined loading.
- Select-in loading.

---

## 12. Ochrona operacji zapisu

Zdarzenie before_flush kontroluje nowe,
zmodyfikowane i usuwane obiekty.

### INSERT

- Automatyczne przypisanie organization_id.
- Weryfikacja jawnie podanego organization_id.
- Odrzucenie rekordów obcej organizacji.

### UPDATE

- Kontrola przynależności rekordu.
- Blokada zmiany organization_id.
- Blokada zmiany klucza głównego.

### DELETE

- Kontrola przynależności usuwanego rekordu.
- Ograniczenia integralności referencyjnej.

Zarządzanie organizacjami wymaga zaufanej
sesji administracyjnej.

---

## 13. Relacje ORM i Identity Map

Dodatkowe zabezpieczenia wykorzystują zdarzenia:

- before_attach
- loaded_as_persistent
- before_flush
- before_commit

Kontrolowana jest przynależność obiektów
do aktualnej organizacji.

Sprawdzane są również załadowane relacje ORM
oraz zawartość Identity Map.

Zabezpieczenia obejmują:

- Odrzucanie obiektów obcych organizacji.
- Odrzucanie dołączania obiektów detached.
- Kontrolę relacji zamówień.
- Kontrolę kontekstu przed zatwierdzeniem transakcji.
- Kontrolowane pobieranie rekordów metodą get().

Metoda get() wykonuje zapytanie uwzględniające
zarówno klucz główny, jak i organization_id.

---

## 14. Ochrona struktury zapytań

Zaimplementowano dodatkowe walidatory struktury SQL.

Najważniejsze funkcje:

- validate_statement_structure()
- protect_statement_structure()
- validate_from_structure()
- validate_from_source()
- protect_from_structure()
- protected_tenant_get()

Blokowane są testowane przypadki:

- Bezpośrednich zapytań tekstowych SQL.
- Zapytania from_statement().
- Niedozwolonych operacji SQLAlchemy Core.
- Mieszania kolumn ORM i Core.
- Literalnych fragmentów SQL.
- Bezpośrednich źródeł FROM Core.
- Zbiorczych operacji DML.

Zablokowano także wybrane metody sesji,
które mogłyby omijać przyjęty model dostępu:

- merge()
- bulk_save_objects()
- bulk_insert_mappings()
- bulk_update_mappings()
- enable_relationship_loading()
- connection()

---

## 15. Wykryte i usunięte problemy

### 15.1. Mieszanie ORM i Core

Pierwsze rozszerzone testy bezpieczeństwa wykazały,
że samo with_loader_criteria() nie obejmuje
wszystkich możliwych konstrukcji SQLAlchemy Core.

Wykryto sześć niezaliczonych kontroli dotyczących
trzech organizacji.

Dodano walidację struktury zapytań oraz blokowanie
niedozwolonych fragmentów SQL.

Po poprawkach rozszerzony zestaw 150 kontroli
zakończył się wynikiem 150/150 PASS.

### 15.2. Agregacja bez jawnych kolumn

Dalsze testy wykazały możliwość uzyskania
globalnej liczby produktów przez podzapytanie Core.

Oczekiwano czterech produktów aktualnej organizacji,
natomiast zapytanie zwracało liczbę dwunastu produktów.

Dodano kontrolę jawnych źródeł FROM.

### 15.3. Regresja Query.count()

Rozszerzony walidator początkowo blokował również
prawidłowe wewnętrzne aliasy ORM.

Diagnostyka wykazała, że Query.count() wykorzystuje
alias podzapytania posiadającego kontekst ORM.

Wprowadzono kontrolowane dopuszczenie tej struktury
wraz z walidacją jej zawartości.

Przywrócono poprawne działanie Query.count(),
zachowując blokowanie wcześniej wykrytego
niedozwolonego podzapytania Core.

### 15.4. Wynik końcowy

Po usunięciu wykrytych problemów wszystkie
165 testów jednostkowych i integracyjnych
zakończyły się sukcesem.

---

## 16. Dane demonstracyjne

Utworzono trzy niezależne organizacje:

| ID | Organizacja |
|---:|---|
| 1 | Alpha |
| 2 | Beta |
| 3 | Gamma |

Każda organizacja posiada:

- 3 użytkowników.
- 4 produkty.
- 5 zamówień.

### 16.1. Podsumowanie danych

| Organizacja | Użytkownicy | Produkty | Zamówienia | Wartość |
|---|---:|---:|---:|---:|
| Alpha | 3 | 4 | 5 | 875,00 |
| Beta | 3 | 4 | 5 | 1750,00 |
| Gamma | 3 | 4 | 5 | 2625,00 |
| Łącznie | 9 | 12 | 15 | 5250,00 |

Łącznie baza demonstracyjna zawiera 39 rekordów,
wliczając trzy rekordy organizacji.

### 16.2. Przykładowe identyfikatory

| Organizacja | Użytkownicy | Produkty | Zamówienia |
|---|---|---|---|
| Alpha | 101–103 | 101–104 | 101–105 |
| Beta | 201–203 | 201–204 | 201–205 |
| Gamma | 301–303 | 301–304 | 301–305 |

Identyfikatory są deterministyczne,
co ułatwia testowanie separacji danych.

### 16.3. Funkcje demonstracyjne

- seed_demo_data()
- get_organization_summary()
- print_organization_summary()
- run_demo()

Funkcja seed_demo_data() odrzuca ponowne
wypełnianie niepustej bazy.

Funkcja run_demo() jest przeznaczona dla zaufanego
operatora demonstracji, ponieważ prezentuje dane
wszystkich trzech organizacji.

---

## 17. Testy jednostkowe i integracyjne

Testy zostały zapisane w pliku zadanie20_test.py.

Każdy test wymagający bazy korzysta z przygotowanej
bazy demonstracyjnej SQLite w pamięci.

### 17.1. Grupy testów

| Klasa | Liczba testów | Wynik |
|---|---:|---|
| TestConfiguration | 13 | PASS |
| TestModels | 20 | PASS |
| TestOrganizationContext | 20 | PASS |
| TestTenantSession | 25 | PASS |
| TestTenantWrites | 25 | PASS |
| TestTenantRelationships | 25 | PASS |
| TestTenantSecurity | 25 | PASS |
| TestDemoData | 12 | PASS |
| Łącznie | 165 | PASS |

### 17.2. Zakres testów bezpieczeństwa

Testy obejmują między innymi:

- Próby odczytu rekordów obcych organizacji.
- Manipulowanie warunkami WHERE.
- Agregacje i podzapytania.
- Aliasy ORM.
- UNION ALL.
- Niedozwolone konstrukcje Core.
- Niedozwolone fragmenty tekstowe SQL.
- Zmianę kontekstu aktywnej sesji.
- Próby zmiany organization_id.
- Niedozwolone powiązania między organizacjami.
- Ochronę Identity Map.
- Integralność kluczy obcych.

### 17.3. Wynik pełnego zestawu

```text
Ran 165 tests in 3.528s

OK
```

### 17.4. Końcowa weryfikacja z istniejącymi plikami

```text
Ran 165 tests in 3.558s

OK

TESTY JEDNOSTKOWE: 165/165
OCHRONA PLIKOW: PASS
STATUS KONCOWY: PASS
```

Wyniki odnoszą się do rzeczywistych uruchomień
testów w środowisku programistycznym.

---

## 18. Ochrona plików

Testy nie powinny modyfikować lokalnej bazy danych
ani raportu technicznego.

Wykorzystano:

- SQLite in-memory.
- TemporaryDirectory.
- unittest.mock.patch.
- Porównanie zawartości plików przed i po testach.

Końcowa weryfikacja:

| Kontrola | Wynik |
|---|---|
| Tymczasowa baza danych | PASS |
| Tymczasowy raport | PASS |
| Wszystkie 165 testów | PASS |
| Tymczasowa baza niezmieniona | PASS |
| Tymczasowy raport niezmieniony | PASS |
| Właściwa baza niezmieniona | PASS |
| Właściwy raport niezmieniony | PASS |
| Usunięcie katalogu tymczasowego | PASS |

Testy mogą być uruchamiane również po utworzeniu
fizycznej bazy danych i raportu.

---

## 19. Instrukcja uruchomienia

### 19.1. Przejście do katalogu projektu

```bash
cd ~/DataScience-Course/lesson14
```

### 19.2. Instalacja wymaganej biblioteki

W aktywnym środowisku wirtualnym:

```bash
python -m pip install SQLAlchemy
```

### 19.3. Kontrola składni

```bash
python -m py_compile zadanie20.py zadanie20_test.py
```

### 19.4. Uruchomienie wszystkich testów

```bash
python -m unittest zadanie20_test -v
```

### 19.5. Uruchomienie testów bezpieczeństwa

```bash
python -m unittest zadanie20_test.TestTenantSecurity -v
```

### 19.6. Uruchomienie demonstracji w pamięci

```python
import zadanie20 as z

engine = z.create_database_engine(
    z.MEMORY_DATABASE_URL
)

try:
    z.initialize_database(engine)
    z.seed_demo_data(engine)
    z.run_demo(engine)
finally:
    engine.dispose()
```

### 19.7. Przykład odczytu danych organizacji

```python
import zadanie20 as z

engine = z.create_database_engine(
    z.MEMORY_DATABASE_URL
)

try:
    z.initialize_database(engine)
    z.seed_demo_data(engine)

    factory = z.create_session_factory(engine)

    with z.tenant_session_scope(factory, 1) as session:
        users = session.query(z.User).all()

        for user in users:
            print(user)

finally:
    engine.dispose()
```

Zapytanie wykonywane w kontekście organizacji Alpha
zwraca użytkowników tej organizacji.

---

## 20. Ograniczenia bezpieczeństwa

Projekt stanowi edukacyjną implementację
architektury Multi-tenant Database.

SQLite nie posiada natywnego mechanizmu
Row-Level Security dostępnego między innymi
w PostgreSQL.

Zabezpieczenia projektu działają przede wszystkim
w ramach kontrolowanej warstwy ORM.

Nie stanowią ochrony przed:

- Bezpośrednim dostępem do pliku SQLite.
- Wykorzystaniem niezabezpieczonego silnika Engine.
- Użyciem zwykłej sesji administracyjnej.
- Dowolnym niezaufanym kodem Python.
- Odczytem danych wcześniej pobranych do pamięci.
- Nieprzetestowanymi konstrukcjami SQLAlchemy.
- Nieautoryzowanym ustawieniem kontekstu organizacji.

Część walidatorów wykorzystuje wewnętrzne atrybuty
SQLAlchemy, których zachowanie może zmieniać się
między wersjami biblioteki.

W środowisku produkcyjnym wymagane byłyby dodatkowo:

- Uwierzytelnianie użytkowników.
- Autoryzacja członkostwa w organizacji.
- Kontrola uprawnień administracyjnych.
- Ograniczenie dostępu do silnika bazy.
- Natywne polityki Row-Level Security.
- Niezależny audyt bezpieczeństwa.
- Testy współbieżności i testy penetracyjne.

Wynik 165/165 potwierdza poprawność sprawdzonych
scenariuszy, ale nie jest dowodem całkowitego
wyeliminowania możliwości wycieku danych.

---

## 21. Możliwości dalszego rozwoju

Projekt może zostać rozszerzony o:

1. Migrację do PostgreSQL.
2. Row-Level Security.
3. Migracje schematu za pomocą Alembic.
4. Integrację z FastAPI lub Django.
5. Uwierzytelnianie użytkowników.
6. Role i uprawnienia RBAC.
7. Zarządzanie członkostwem w organizacjach.
8. Audyt operacji na danych.
9. Rejestrowanie prób niedozwolonego dostępu.
10. Limity zasobów dla poszczególnych organizacji.
11. Testy wydajności i współbieżności.
12. Automatyzację testów w GitHub Actions.
13. Konteneryzację Docker.
14. Monitoring aplikacji.
15. Rozbudowę o API i panel administracyjny.

---

## 22. Podsumowanie

Zaimplementowano wielodostępną bazę danych
dla trzech niezależnych organizacji.

Rozwiązanie obejmuje:

- Cztery powiązane tabele.
- TenantMixin.
- TenantQuery.
- TenantSession.
- ContextVar.
- Automatyczne filtrowanie zapytań.
- Kontrolę operacji zapisu.
- Złożone klucze obce.
- Kontrolę relacji ORM.
- Ochronę Identity Map.
- Walidację struktury zapytań.
- Dane demonstracyjne.
- 165 testów jednostkowych i integracyjnych.
- Ochronę lokalnych plików.

### Końcowy wynik implementacji i testów

| Obszar | Wynik |
|---|---|
| Struktura bazy danych | PASS |
| Modele i relacje | PASS |
| Kontekst organizacji | PASS |
| Automatyczne filtrowanie | PASS |
| Ochrona operacji zapisu | PASS |
| Integralność referencyjna | PASS |
| Testowane scenariusze izolacji | PASS |
| Dane demonstracyjne | PASS |
| Testy jednostkowe | 165/165 |
| Ochrona plików | PASS |

Wymagania funkcjonalne zadania zostały zrealizowane.

Projekt demonstruje wielowarstwową ochronę danych
organizacji oraz praktyczne zastosowanie SQLAlchemy ORM
w architekturze Multi-tenant Database.

---

**LearnIT – Data Scientist**

**Lekcja 14 – Zadanie 20 – Multi-tenant Database**

