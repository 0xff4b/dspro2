# Datenqualität der Comparis-Inserate

Stand 04.12.2026. Was der Qualitätsschritt im Cleaning macht, wie gut die einzelnen Quellen sind
und was er den Modellen bringt. Code: `rentml.quality`, `rentml.enrichment` (Beschreibungsadressen),
`rentml.photo_labels`; Cleaning-Notebook Abschnitt 6b; Auswertung
`notebooks/dspro2_data_quality.ipynb` (Builder `tmp/runs/build_quality_nb.py`).

## Ausgangslage (bereinigte DB vom 27.11.2026)

| Lücke | Miete | Kauf |
|---|---:|---:|
| Fläche fehlt → Inserat verworfen (`area_missing`) | 3'740 | 6'243 |
| ohne Hausnummer (Endtabelle) | 4'473 | 17'475 |
| ohne EGID | 15.5 % | 52 % |
| Koordinate = Gemeinde-/PLZ-Zentrum | 2'696 | 12'812 |
| Fläche weicht > 25 % von der GWR-Wohnung ab | 1'730 | 2'351 |

## Was der Qualitätsschritt macht

1. **Adresse aus der Beschreibung** (`quality.description_addresses`, nur Inserate ohne
   Hausnummer). Regex für Strasse + Nummer (DE/FR/IT); übersprungen werden Kontaktblöcke
   (Verwaltung, Telefon, Besichtigung), Parkplätze («Place de parc 3», «Stellplatz 28»),
   vierstellige Nummern (PLZ) und Adressen, die in Inseraten mehrerer PLZ vorkommen
   (Verwaltungs- oder Musterwohnungsadresse). Ein Treffer zählt nur, wenn die geo.admin-Suche
   dieselbe PLZ, Hausnummer und Strasse liefert, die Strasse zur inserierten Strasse passt und das
   Gebäude bei genauer Koordinate höchstens 500 m entfernt ist (`egid_source = description`).
   Sichtprüfung: 18 von 18 Stichproben waren die Adresse der inserierten Wohnung.
2. **Wohnfläche** (`quality.reconcile_area`):
   - Fehlt sie, kommt sie aus der Beschreibung. Ein als Wohnfläche benannter Wert gewinnt
     («Wohnfläche», «surface habitable», «superficie abitabile»); bei Wohnungen genügt auch ein
     einziger eindeutiger m²-Wert. Teile der Wohnung (Balkon, Keller, Schlafzimmer …), Brutto-,
     gewichtete und Nutzflächen sowie Bereiche («56–75 m²») zählen nicht; 10–80 m² pro Zimmer.
     Danach, nur für Wohnungen, der GWR-Median der Wohnungen mit gleicher Zimmerzahl
     (Streuung ≤ 20 %).
   - **Häuser bekommen keine GWR-Fläche mehr.** Versteckt man die inserierte Fläche, lag die
     GWR-Fläche bei Häusern nur in 57 % der Fälle innerhalb von 25 % (Wohnungen 81 %,
     Beschreibung 96 %).
   - Jede inserierte Fläche bekommt `area_check`: `gwr_match` (≤ 10 % von einer GWR-Wohnung mit
     gleicher Zimmerzahl), `gwr_near`, `gwr_conflict` (> 25 % von allen), sonst `desc_match` /
     `desc_conflict` gegen eine benannte Wohnfläche, sonst `unchecked`.
   - Korrigiert (`area_source = corrected`, Portalwert in `area_listed`) wird nur, wenn GWR
     **und** Beschreibung übereinstimmend gegen das Inserat stehen. Das ist bewusst streng.
3. **Geschwister-Inserate** (`quality.fill_from_siblings`): Dieselbe Wohnung auf mehreren
   Portalen. Vor dem Zusammenfassen übernimmt das behaltene Inserat Adresse und Gebäudeblock
   (EGID mit GWR- und Lagewerten, als Ganzes), Stockwerk, Jahre und Feature-Flags.
4. **Text-Widersprüche** (`quality.text_conflicts`): Zimmer, Stockwerk und Lift laut Portal vs.
   Beschreibung werden nur gemeldet, nicht überschrieben. Stockwerk, Renovation und Flags aus dem
   Text sind der Input des Textmodells; S0 muss textfrei bleiben (RQ1).
5. **Foto-Labels** (`rentml.photo_labels`, `uv run python -m rentml.photo_labels`, 1 min):
   CLIP-Zero-Shot auf den vorhandenen Foto-Vektoren, Raumtyp pro Foto, Seesicht/Bergsicht und ein
   Zustandswert «modern vs. veraltet». Sichtprüfung von je 20 Zufallsfotos: Balkon etwa 13/20
   (Fehler: Fassaden, Fenster), Seesicht 17/20. Ein Rendering-Label wurde verworfen (6/20).
   Die Labels bleiben lokal (`data/interim/photo_labels.parquet`), die App nutzt sie nicht.

## Treffsicherheit der Quellen

Wohnfläche mit versteckter inserierter Fläche neu geschätzt (Cleaning-Notebook, Abschnitt 6b):

| Quelle | Kategorie | n | ≤ 5 % | ≤ 10 % | ≤ 25 % |
|---|---|---:|---:|---:|---:|
| Beschreibung | Wohnung | 14'454 | 86 % | 90 % | 96 % |
| Beschreibung | Haus | 3'616 | 87 % | 90 % | 95 % |
| GWR | Wohnung | 12'862 | 42 % | 57 % | 81 % |

Verworfene Quellen: Nutzfläche (Wohnungen 48 % ≤ 10 %), GWR-Stockwerk (63 % gleich),
Stockwerk aus dem Text (71 % gleich, Fehler in beide Richtungen).

## Wirkung im Cleaning

| | Miete vorher | Miete nachher | Kauf vorher | Kauf nachher |
|---|---:|---:|---:|---:|
| Objekte in der Endtabelle | 23'752 | 24'152 | 30'317 | 30'377 |

Weitere Zahlen (EGID-Abdeckung, Flächenquellen, `area_check`) in
`docs/results/quality/coverage.md` und `area_check.md`.

## Ergebnis der Modelle

Voller Lauf von `dspro2_data_quality.ipynb` (5 Folds, Seeds 42/7/2026, 2000 Bootstrap-Ziehungen,
Tabellen in `docs/results/quality/`). Verglichen werden immer dieselben Objekte zu den alten
Preisen; Gewinn > 0 heisst, die neuen Daten sind besser.

- **neue Werte**: dieselben Objekte, Merkmale aus der neuen DB.
- **neu**: zusätzlich die neuen Objekte im Training.
- **ohne Konflikt**: wie «neu», aber ohne `gwr_conflict`-Zeilen im Training.
- **+ Foto-Labels**: wie «neu», plus die CLIP-Labels als Features.

Kreuzvalidierung auf den Trainingsobjekten, die in beiden DBs vorkommen (Miete 13'495,
Kauf 17'441), S0 ohne Text:

| Variante | Miete MAE | Gewinn | p (Holm) | Kauf MAE | Gewinn | p (Holm) |
|---|---:|---:|---:|---:|---:|---:|
| alt | 318.7 | – | – | 255.0k | – | – |
| neue Werte | 318.1 | +0.6 | 0.91 | 254.8k | +0.2k | 1.00 |
| neu | 317.6 | +1.0 | 0.91 | 254.9k | +0.1k | 1.00 |
| ohne Konflikt | 319.2 | −0.6 | 0.91 | 255.4k | −0.4k | 1.00 |
| + Foto-Labels | 305.8 | +12.9 | 0.002 | 249.3k | +5.7k | 0.002 |

Textmodell Miete (mit S0-Fallback): 282.8 → 281.1, +1.7 CHF, p = 0.03.

Hold-out, fester Testsatz (Miete 4'492, Kauf 5'810 gemeinsame Testobjekte; MAE alt 314.0 CHF bzw.
246.2k, Textmodell 278.3 CHF):

| Vergleich | Miete | p | Kauf | p |
|---|---:|---:|---:|---:|
| neue Werte | +0.3 CHF (0.1 %) | 0.81 | +1.2k (0.5 %) | 0.27 |
| neu | +2.2 CHF (0.7 %) | 0.19 | +2.3k (0.9 %) | 0.07 |
| ohne Konflikt | +1.0 CHF (0.3 %) | 0.62 | +1.1k (0.4 %) | 0.44 |
| + Foto-Labels | +14.3 CHF (4.6 %) | < 0.001 | +12.7k (5.2 %) | < 0.001 |
| Textmodell neu vs. alt | +2.0 CHF (0.7 %) | 0.10 | – | – |

### Fazit

- Die Daten werden vollständiger und nachvollziehbarer: 400 Miet- und 60 Kaufobjekte mehr,
  307 Gebäude über die Adresse in der Beschreibung, Herkunft und Prüf-Flag für jede Fläche. Die
  Modelle werden dadurch aber nur um etwa 1 % besser, in keiner Variante signifikant. CV und
  Hold-out zeigen in dieselbe Richtung, mehr nicht.
- `area_check` findet die verrauschten Zeilen (CV-MAPE 16.2 % bei `gwr_conflict`, 12.3 % bei
  `gwr_match`, `cv_rent_by_area_check.md`). Sie aus dem Training zu werfen bringt aber nichts:
  LightGBM kommt mit dem Rauschen zurecht, und die Zeilen tragen weiter Lageinformation.
  `area_check` taugt als Hinweis («Fläche unsicher») und für Auswertungen, nicht als Filter.
- Die Foto-Labels helfen deutlich (rund 5 %). Ob sie zum Bildblock aus `docs/BILDATEN.md`
  (CLIP- und DINOv2-Vektoren) noch etwas beitragen, ist nicht geprüft. Wegen des Urheberrechts der
  Fotos kommen sie nicht in die App.
- Der Hold-out wurde im Kurzlauf (3 Folds, 1 Seed) vor dem vollen Lauf schon einmal angeschaut;
  an den Varianten wurde danach nichts mehr geändert.

## Übernahme in die Pipeline (04.12.2026)

- `data/interim/comparis_cleaned.db` enthält jetzt den Qualitätsschritt. Sie ist Tabelle für
  Tabelle identisch mit der oben ausgewerteten `comparis_cleaned_quality.db` (am 05.12.2026
  gelöscht, weil doppelt). Der alte Stand liegt als `comparis_cleaned_pre_quality.db` daneben,
  die alten Splits als `split_v1_comparis_pre_quality.parquet` und
  `split_buy_v1_pre_quality.parquet`; `dspro2_data_quality.ipynb` vergleicht diese Dateien mit
  `comparis_cleaned.db`.
- Die eingefrorenen Splits wurden mit `folds.extend_frozen_split` übertragen
  (`tmp/runs/extend_splits.py`; im Split-Abschnitt beider Notebooks als Rückfallebene). Kein
  Testobjekt wechselt ins Training, neue Objekte kommen ins Training. Die fehlenden Testobjekte
  wurden mit anderen Inseraten zusammengelegt oder fallen weg.

| | Objekte vorher → nachher | Testobjekte vorher → nachher |
|---|---:|---:|
| Miete | 22'649 → 23'011 | 4'530 → 4'495 |
| Kauf | 29'584 → 29'656 | 5'917 → 5'820 |

- Miet- und Kauf-Notebook sind im vollen Modus neu gelaufen; die Bundles sind neu. Die alten
  liegen als `models/rent_bundle_v2_2026-11-28.joblib` und `models/buy_bundle_v1_2026-12-03.joblib`.

Testset-MAE vorher (Läufe vom 28.11. bzw. 03.12.) und nachher:

| Modell | vorher | nachher |
|---|---:|---:|
| Kauf `lgbm_te` | 248.4k (R² 0.814) | 245.1k (R² 0.823) |
| Kauf + Text | 232.3k | 231.3k |
| Kauf + Portal | 230.1k | 228.3k |
| Miete naiv | 425.1 | 397.9 |
| Miete S0 `lgbm_te` | 319.8 | 290.6 |
| Miete ausgeliefertes Textmodell | 281.9 | 255.6 |

- **Kauf:** gleicher Code, Testset 5'820 statt 5'917 Objekte. Das Modell ohne Text wird 1.3 %
  besser, das Textmodell 0.4 %; das passt zur Auswertung oben.
- **Miete:** nicht direkt vergleichbar. Seit dem 04.12. rechnet die Pipeline nur noch Wohnungen
  (`DSPRO2_POPULATION`, Testset 4'305 Objekte) und tunt auf RMSE; das erklärt den grössten Teil
  des Sprungs, auch beim naiven Modell. Der Beitrag des Qualitätsschritts allein ist der Gewinn
  von etwa 1 % aus der Auswertung oben. Die Aussagen zu RQ1–RQ3 bleiben gleich (S1 signifikant
  besser als S0, S2 und S3 nicht; Mondrian-CQR deckt 79.9 % bei nominal 80 %).
