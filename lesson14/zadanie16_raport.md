# Lekcja 14 - Zadanie 16

## Image Annotation Database

System oznaczania obrazow wykorzystujacy Python, SQLAlchemy ORM, SQLite i JSON.

## 1. Cel projektu

Przechowywanie obrazow, uzytkownikow, etykiet oraz adnotacji Bounding Box.

Dataset jest syntetyczny. Nie zawiera rzeczywistych plikow graficznych.

## 2. Dataset

| Tabela | Liczba rekordow |
| --- | --- |
| users | 5 |
| images | 100 |
| labels | 10 |
| annotations | 500 |
| RAZEM | 615 |

Random seed: 42

## 3. Schemat ERD

```mermaid
erDiagram
    IMAGES ||--o{ ANNOTATIONS : contains
    USERS ||--o{ ANNOTATIONS : creates
    LABELS ||--o{ ANNOTATIONS : classifies

    IMAGES {
        int id PK
        string filename UK
        int width
        int height
        datetime created_at
    }

    USERS {
        int id PK
        string username UK
        string email UK
        datetime created_at
    }

    LABELS {
        int id PK
        string name UK
        string description
    }

    ANNOTATIONS {
        int id PK
        int image_id FK
        int user_id FK
        int label_id FK
        json bbox
        datetime created_at
    }
```

## 4. Rzeczywista struktura bazy

### Tabela `annotations`

| Kolumna | Typ | Nullable | Klucz |
| --- | --- | --- | --- |
| id | INTEGER | False | PK |
| image_id | INTEGER | False | FK |
| user_id | INTEGER | False | FK |
| label_id | INTEGER | False | FK |
| bbox | JSON | False | - |
| created_at | DATETIME | False | - |

**Klucze obce:**

- image_id -> images(id)
- user_id -> users(id)
- label_id -> labels(id)

**Ograniczenia UNIQUE:**

- Brak

**Ograniczenia CHECK:**

- `ck_annotation_bbox_json`: `json_valid(bbox) = 1`
- `ck_annotation_bbox_object`: `json_type(bbox) = 'object'`

**Indeksy:**

- `ix_annotations_image_id`: image_id
- `ix_annotations_label_id`: label_id
- `ix_annotations_user_id`: user_id

### Tabela `images`

| Kolumna | Typ | Nullable | Klucz |
| --- | --- | --- | --- |
| id | INTEGER | False | PK |
| filename | VARCHAR(255) | False | - |
| width | INTEGER | False | - |
| height | INTEGER | False | - |
| created_at | DATETIME | False | - |

**Klucze obce:**

- Brak

**Ograniczenia UNIQUE:**

- filename

**Ograniczenia CHECK:**

- `ck_image_height_positive`: `typeof(height) = 'integer' AND height > 0`
- `ck_image_width_positive`: `typeof(width) = 'integer' AND width > 0`

**Indeksy:**

- Brak jawnych indeksow

### Tabela `labels`

| Kolumna | Typ | Nullable | Klucz |
| --- | --- | --- | --- |
| id | INTEGER | False | PK |
| name | VARCHAR(50) | False | - |
| description | VARCHAR(255) | True | - |

**Klucze obce:**

- Brak

**Ograniczenia UNIQUE:**

- name

**Ograniczenia CHECK:**

- `ck_label_description_length`: `description IS NULL OR length(description) <= 255`
- `ck_label_name_length`: `length(trim(name)) BETWEEN 1 AND 50`

**Indeksy:**

- Brak jawnych indeksow

### Tabela `users`

| Kolumna | Typ | Nullable | Klucz |
| --- | --- | --- | --- |
| id | INTEGER | False | PK |
| username | VARCHAR(50) | False | - |
| email | VARCHAR(150) | False | - |
| created_at | DATETIME | False | - |

**Klucze obce:**

- Brak

**Ograniczenia UNIQUE:**

- username
- email

**Ograniczenia CHECK:**

- Brak

**Indeksy:**

- Brak jawnych indeksow

## 5. Bounding Box i walidacja

Przykladowa struktura JSON:

```json
{
    "x": 120,
    "y": 80,
    "width": 200,
    "height": 150
}
```

- Wszystkie cztery wartosci sa liczbami calkowitymi.
- x oraz y nie moga byc ujemne.
- width oraz height musza byc dodatnie.
- Bounding Box musi miescic sie w obrazie.
- MutableDict wykrywa zmiany wewnatrz JSON.
- Triggery SQLite chronia integralnosc danych.

### Triggery SQLite

| Trigger | Tabela |
| --- | --- |
| trg_annotations_bbox_insert | annotations |
| trg_annotations_bbox_update | annotations |
| trg_images_resize | images |

## 6. Wymagane zapytania ORM

### Ile adnotacji ma obraz X?

Obraz `image_027.jpg`: **3 adnotacje**.

### Ktore obrazy maja etykiete cat?

- Liczba unikalnych obrazow: **49**
- Liczba adnotacji cat: **58**

| ID | Nazwa pliku | Rozdzielczosc |
| --- | --- | --- |
| 1 | image_001.jpg | 640x480 |
| 2 | image_002.jpg | 640x640 |
| 5 | image_005.jpg | 1024x768 |
| 8 | image_008.jpg | 640x480 |
| 9 | image_009.jpg | 2560x1080 |
| 11 | image_011.jpg | 640x640 |
| 12 | image_012.jpg | 640x480 |
| 17 | image_017.jpg | 2560x1080 |
| 18 | image_018.jpg | 1024x768 |
| 20 | image_020.jpg | 1280x720 |
| 22 | image_022.jpg | 800x600 |
| 27 | image_027.jpg | 1024x768 |
| 28 | image_028.jpg | 1920x1080 |
| 29 | image_029.jpg | 640x480 |
| 30 | image_030.jpg | 640x480 |
| 31 | image_031.jpg | 2560x1080 |
| 34 | image_034.jpg | 1920x1080 |
| 39 | image_039.jpg | 2560x1080 |
| 41 | image_041.jpg | 1280x720 |
| 44 | image_044.jpg | 640x480 |
| 45 | image_045.jpg | 640x640 |
| 47 | image_047.jpg | 1280x720 |
| 48 | image_048.jpg | 640x480 |
| 52 | image_052.jpg | 1280x720 |
| 55 | image_055.jpg | 800x600 |
| 56 | image_056.jpg | 1920x1080 |
| 57 | image_057.jpg | 1920x1080 |
| 58 | image_058.jpg | 1024x768 |
| 59 | image_059.jpg | 1280x720 |
| 60 | image_060.jpg | 640x480 |
| 63 | image_063.jpg | 800x600 |
| 64 | image_064.jpg | 3840x2160 |
| 65 | image_065.jpg | 2560x1080 |
| 71 | image_071.jpg | 640x640 |
| 72 | image_072.jpg | 1920x1080 |
| 74 | image_074.jpg | 1280x720 |
| 75 | image_075.jpg | 640x480 |
| 76 | image_076.jpg | 1024x768 |
| 78 | image_078.jpg | 1024x768 |
| 80 | image_080.jpg | 2560x1080 |
| 83 | image_083.jpg | 1280x720 |
| 88 | image_088.jpg | 2560x1080 |
| 92 | image_092.jpg | 3840x2160 |
| 93 | image_093.jpg | 640x480 |
| 94 | image_094.jpg | 640x640 |
| 97 | image_097.jpg | 800x600 |
| 98 | image_098.jpg | 2560x1080 |
| 99 | image_099.jpg | 640x480 |
| 100 | image_100.jpg | 2560x1080 |

## 7. Ranking uzytkownikow

| Uzytkownik | Adnotacje | Obrazy | Etykiety |
| --- | --- | --- | --- |
| annotator_03 | 110 | 68 | 10 |
| annotator_04 | 107 | 69 | 10 |
| annotator_02 | 99 | 64 | 10 |
| annotator_05 | 94 | 66 | 10 |
| annotator_01 | 90 | 63 | 10 |

## 8. Ranking etykiet

| Etykieta | Adnotacje | Obrazy | Uzytkownicy |
| --- | --- | --- | --- |
| person | 63 | 49 | 5 |
| cat | 58 | 49 | 5 |
| bird | 55 | 48 | 5 |
| truck | 53 | 41 | 5 |
| dog | 48 | 37 | 5 |
| bicycle | 46 | 36 | 5 |
| bus | 46 | 36 | 5 |
| car | 46 | 34 | 5 |
| tree | 43 | 35 | 5 |
| chair | 42 | 34 | 5 |

## 9. TOP 10 obrazow

| Obraz | Adnotacje | Etykiety | Uzytkownicy |
| --- | --- | --- | --- |
| image_008.jpg | 10 | 7 | 4 |
| image_009.jpg | 9 | 6 | 4 |
| image_028.jpg | 9 | 5 | 4 |
| image_032.jpg | 9 | 6 | 5 |
| image_034.jpg | 9 | 6 | 5 |
| image_055.jpg | 9 | 8 | 4 |
| image_021.jpg | 8 | 6 | 5 |
| image_070.jpg | 8 | 6 | 4 |
| image_094.jpg | 8 | 7 | 4 |
| image_011.jpg | 7 | 6 | 4 |

## 10. Rozklad adnotacji

| Adnotacje na obraz | Liczba obrazow |
| --- | --- |
| 1 | 1 |
| 2 | 6 |
| 3 | 19 |
| 4 | 14 |
| 5 | 21 |
| 6 | 20 |
| 7 | 10 |
| 8 | 3 |
| 9 | 5 |
| 10 | 1 |

## 11. Statystyki ogolne

| Parametr | Wartosc |
| --- | --- |
| mean_per_image | 5.0 |
| mean_per_user | 100.0 |
| mean_per_label | 50.0 |
| min_per_image | 1 |
| max_per_image | 10 |
| median_per_image | 5.0 |
| min_per_label | 42 |
| max_per_label | 63 |
| class_imbalance_ratio | 1.5 |

## 12. Statystyki Bounding Box

| Parametr | Wartosc |
| --- | --- |
| count | 500 |
| min_area | 49 |
| max_area | 1741866 |
| mean_area | 85566.1720 |
| total_area | 42783086 |
| min_relative_area | 0.0160% |
| max_relative_area | 23.8724% |
| mean_relative_area | 6.0315% |
| median_area | 30341.5000 |

## 13. Macierz uzytkownik-etykieta

| Uzytkownik | bicycle | bird | bus | car | cat | chair | dog | person | tree | truck | SUMA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| annotator_01 | 11 | 7 | 7 | 10 | 11 | 9 | 9 | 8 | 7 | 11 | 90 |
| annotator_02 | 6 | 14 | 14 | 8 | 12 | 11 | 10 | 9 | 6 | 9 | 99 |
| annotator_03 | 12 | 19 | 3 | 5 | 10 | 11 | 9 | 18 | 10 | 13 | 110 |
| annotator_04 | 8 | 7 | 11 | 12 | 12 | 4 | 13 | 15 | 16 | 9 | 107 |
| annotator_05 | 9 | 8 | 11 | 11 | 13 | 7 | 7 | 13 | 4 | 11 | 94 |
| SUMA | 46 | 55 | 46 | 46 | 58 | 42 | 48 | 63 | 43 | 53 | 500 |

## 14. Balans klas

- Najmniej liczna klasa: 42
- Najliczniejsza klasa: 63
- Imbalance Ratio: 1.5

Wskaznik jest stosunkiem liczebnosci najwiekszej klasy do najmniejszej.

## 15. Integralnosc bazy

- SQLite: 3.45.1
- Foreign keys: 1
- Integrity check: ok
- Naruszenia kluczy obcych: 0
- Liczba tabel: 4
- Liczba triggerow: 3
- Rozmiar bazy: 139264 B

## 16. Ograniczenia projektu

- Dataset syntetyczny, bez rzeczywistych obrazow.
- Triggery i funkcje JSON sa specyficzne dla SQLite.
- Mediana powierzchni jest obliczana w Pythonie.
- Suma powierzchni bbox moze obejmowac nakladanie.
- Balans liczebnosci nie gwarantuje jakosci datasetu.
- Raport zaklada istnienie wygenerowanego datasetu.

## 17. Wnioski

Zrealizowano model relacyjny z polem JSON, generowanie danych, wymagane zapytania ORM, statystyki adnotacji oraz kontrole integralnosci.

Projekt stanowi podstawe systemu zarzadzania adnotacjami dla Computer Vision.
