# DSPRO2 – RentLens: Mietpreise in der Schweiz

> HSLU DSPRO2 HS26 · Team 6 · Elias Martinelli, Timo Schlumpf · Betreuung: Dr. Elena Nazarenko

RentLens schätzt die Angebotsmiete einer Schweizer Mietwohnung mit einem kalibrierten
80 %-Intervall und zeigt, ob eine Miete unter, im oder über dem Markt liegt (Fair-Rent-Check).
Grundlage sind rund 75'000 Comparis-Inserate, angereichert mit GWR-Gebäudedaten sowie swisstopo-
und BFS-Standortdaten. Das Projekt setzt das Project Proposal (`docs/project-proposal/`) um:

| Forschungsfrage | Thema | Notebook |
|---|---|---|
| RQ1 | Mehrwert der Inseratetexte | `dspro2_ml_pipeline_comparis.ipynb` |
| RQ2 | Räumliche Modelle (Target-Encoding, GPBoost, NN) gegen Baselines | `dspro2_ml_pipeline_comparis.ipynb` |
| RQ3 | Kalibrierte Intervalle pro Wohnung (Quantil-LightGBM + Mondrian-CQR) | `dspro2_ml_pipeline_comparis.ipynb` |
| RQ4 | Quality-of-Life-Index pro Gemeinde und Hektare | `dspro2_qoli.ipynb` |

DSPRO1 (Streamlit-Prototyp) ist abgeschlossen und liegt in `docs/archive/dspro1/`, das damalige
Modell als Vergleichs-Baseline in `models/baseline/`.

## Ergebnisse (Stand 7.12.2026)

Mietmodell `rent_bundle_v2`, Lauf `20261207-125027`, eingefrorener Hold-out-Test mit 4'267
Mietwohnungen (Details: `docs/results/comparis/model_card.md`):

| Modell | MAE (CHF) | RMSE | MAPE | R² |
|---|---:|---:|---:|---:|
| Naive Baseline | 392 | 663 | 20.1 % | 0.68 |
| DSPRO1-kNN (out-of-fold) | 298 | – | – | – |
| **LightGBM + Target-Encoding (S0, ohne Text)** | **287** (CI 274–300) | 525 | 14.2 % | **0.80** |
| S0 bzw. Textmodell, wie in der App ausgeliefert | 257 | – | – | – |

- **RQ1:** Der Inseratetext senkt den MAE gegenüber S0 um 10.5 % (CI des Gewinns +23 bis +38 CHF).
- **RQ3:** Testabdeckung 79.6 % bei nominal 80 %, mittlere Breite 966 CHF; mit Text 79.0 % bei
  820 CHF.
- **Kaufmodell (Erweiterung):** `buy_bundle_v1`, 5'820 Testobjekte, MAE 245k CHF, R² 0.82
  (`docs/results/buy/`).
- Weitere Tabellen in `docs/results/comparis/`, Abbildungen in `docs/fig/comparis/`.

## Installation

Voraussetzungen: Python 3.12 und [uv](https://docs.astral.sh/uv/).

```bash
uv sync --all-extras
```

```bash
uv run python -m ipykernel install --sys-prefix --name dspro2 --display-name "DSPRO2 (uv, Python 3.12)"
```

| Extra | Pakete | Gebraucht für |
|---|---|---|
| `app` | Dash, Plotly | RentLens-App |
| `dl` | PyTorch | Bild- und Luftbild-Embeddings, NN, Foto-Upload |
| `text` | sentence-transformers | Text-Embeddings |
| `llm` | Anthropic-SDK | Attributextraktion mit Claude (optional, kostenpflichtig) |

Ohne die Extras werden die betroffenen Notebook-Abschnitte übersprungen. Zugangsdaten
(`DATABASE_URL`, `ANTHROPIC_API_KEY`) gehören in `.env`, nie in den Code.

## App starten

```bash
uv run --extra app python -m rentml.app
```

Danach http://127.0.0.1:8050 öffnen. Optionen: `--host`, `--port`, `--model <bundle.joblib>`,
`--debug`; das Modell lässt sich auch über `$RENTML_MODEL_BUNDLE` setzen.

| Seite | Inhalt |
|---|---|
| `/mietcheck` | Fair-Rent-Check: Adresse suchen, Wohnung aus dem GWR wählen (füllt Fläche und Zimmer), Urteil unter/im/über dem 80 %-Intervall, Marktperzentil, SHAP-Treiber, erkannte Textmerkmale, QoLI der Gemeinde und der Hektare, Links zu BWO und Mieterverband |
| `/vermieter` | Angebotsband (25.–75. Perzentil), kalibriertes Intervall, What-if über die Fläche |
| `/karte` | Median CHF/m² pro Kanton, Bezirk oder Gemeinde (ab 20 Objekten), Seen als eigene Ebene |

- **Modellwahl:** `rentml.text_model.select_bundle` nimmt die stärkste Variante, die die Eingaben
  erlauben; die Antwort nennt sie. Das offizielle `models/rent_bundle_v2.joblib` enthält das
  Adressmodell (S0) und die Textvariante (ab 50 Zeichen Inseratetext, mit eigenen kalibrierten
  Intervallen).
- **Details und Fotos:** Varianten mit Inserat-Details (Etage, Lift, Balkon, …) und Foto-Upload
  (bis 6 Bilder, CLIP + DINOv2 lokal auf der CPU, nur im Arbeitsspeicher) enthält nur das
  Probe-Bundle. Der Mietcheck zeigt diese Formularblöcke nur, wenn das Bundle sie unterstützt:

  ```bash
  uv run --extra app --extra dl --extra text python -m rentml.app --model models/rent_bundle_v2_preview.joblib
  ```

- **Daten der App:** Kartenebenen in `data/app/comparis/` (Mietpipeline), QoLI in
  `data/app/qoli_municipalities.parquet` und `data/app/qoli_hectares.parquet` (QoLI-Notebook).
  Das DSPRO1-Vergleichsmodell `models/rent_bundle_v1.joblib` nutzt die Karten in `data/app/`.
  Fehlt ein Teil, zeigt die App einen Hinweis statt eines Fehlers.
- **Externe Dienste:** Adressen und Gebäude live von api3.geo.admin.ch, Wohnungen vom BFS-Dienst
  MADD (eCH-0206). Eingaben werden nicht gespeichert; die App gibt keine rechtliche Beurteilung
  (Art. 269 ff. OR).

## Pipeline neu rechnen

Die Daten liegen nur lokal (siehe [Daten](#daten)). Reihenfolge für einen vollständigen Lauf:

**1. Daten bereinigen und anreichern**

```bash
uv run python -m rentml.enrichment                         # GWR-/swisstopo-Anreicherung (Cache, ca. 15 min)
uv run jupyter lab notebooks/comparis_cleaning.ipynb        # -> data/interim/comparis_cleaned.db
uv run jupyter lab notebooks/dspro2_data_quality.ipynb      # Qualitätsschritt vorher/nachher
```

**2. Hauptmodelle**

```bash
uv run jupyter lab notebooks/dspro2_ml_pipeline_comparis.ipynb  # Mietmodell (RQ1–RQ3) -> rent_bundle_v2
uv run jupyter lab notebooks/dspro2_qoli.ipynb                  # QoLI (RQ4)
uv run jupyter lab notebooks/dspro2_buy_model.ipynb             # Kaufpreismodell -> buy_bundle_v1
```

**3. Zusätzliche Feature-Blöcke und Vergleiche (Experimente)**

```bash
uv run python -m rentml.image_embed                          # Inseratebilder einbetten (GPU ca. 40 min)
uv run python -m rentml.photo_labels                         # CLIP-Zero-Shot-Labels pro Inserat (ca. 1 min)
uv run jupyter lab notebooks/dspro2_image_features.ipynb     # Bilder als Feature-Block (Train-CV + Hold-out)
uv run python -m rentml.aerial --tables rent                 # SWISSIMAGE-Kacheln (10 Anfragen/s, ca. 70 min)
uv run python -m rentml.aerial_embed --tables rent           # Luftbild-Ausschnitte einbetten (GPU ca. 3 min)
uv run jupyter lab notebooks/dspro2_aerial_features.ipynb    # Luftbilder als Feature-Block
uv run python -m rentml.aerial --tables buy --category house --scales house  # 0.25-m-Kacheln Kaufhäuser (ca. 30 min)
uv run python -m rentml.aerial_house                         # Pool-Fläche und Grünanteil (ca. 3 min)
uv run jupyter lab notebooks/dspro2_aerial_house.ipynb       # Pool/Garten aus Luftbild vs. Inserat
uv run jupyter lab notebooks/dspro2_neighbour_price.ipynb    # Preisniveau der nächsten Inserate
uv run jupyter lab notebooks/dspro2_tax_enrichment.ipynb     # Steuerbelastung als Feature
uv run jupyter lab notebooks/dspro2_rentumo_pooling.ipynb    # DSPRO1-Snapshot mit Comparis poolen (explorativ)
uv run jupyter lab notebooks/dspro2_ml_pipeline.ipynb        # Mietmodell auf dem DSPRO1-Snapshot -> rent_bundle_v1
```

Schneller Probelauf ohne Datenbank auf dem versionierten DSPRO1-Snapshot:

```bash
DSPRO2_RUN_MODE=fast DSPRO2_DATA_SOURCE=csv uv run jupyter nbconvert --to notebook --execute --inplace notebooks/dspro2_ml_pipeline.ipynb
```

### Umgebungsvariablen

| Variable | Werte | Wirkung |
|---|---|---|
| `DSPRO2_RUN_MODE` | `full` (Standard), `fast` | `fast` = kleine Budgets für einen Probelauf |
| `DSPRO2_DATA_SOURCE` | `auto` (Standard), `db`, `csv` | `auto` nutzt die Datenbank, wenn `DATABASE_URL` gesetzt ist, sonst den DSPRO1-Snapshot |
| `DATABASE_URL` | Postgres-URL | nur über `.env` oder Umgebung |
| `DSPRO2_POPULATION` | `apartments` (Standard), `all` | Modellpopulation: nur Mietwohnungen oder alle Mietobjekte inkl. Häuser/Villen |
| `DSPRO2_TUNE_METRIC` | `RMSE` (Standard), `MAE`, `R2` | Optuna-Kriterium auf den gruppierten CV-Folds (CHF-Skala) |
| `DSPRO2_FETCH_GEO` | `1` (Standard), `0` | `0` = Anreicherung nur aus dem Cache (Cleaning, Rentumo-Pooling) |
| `DSPRO2_CLEANED_DB` | Dateiname in `data/interim/` | Cleaning schreibt dorthin statt nach `comparis_cleaned.db` (Vergleich vorher/nachher) |
| `DSPRO2_RUN_LLM` | `0` / `1` | Attributextraktion mit Claude (kostet Geld, braucht `ANTHROPIC_API_KEY`) |
| `DSPRO2_FETCH_OSM` | `0` / `1` | OSM-Amenities über Overpass laden |
| `DSPRO2_QOLI_REFRESH` | `0` / `1` | QoLI-Hektarindikatoren neu berechnen (ca. 8 min) |
| `DSPRO2_QOLI_LISTINGS` | `comparis` (Standard), `snapshot` | Inserate im QoLI-Notebook; Comparis nach `docs/results/comparis/` und `docs/fig/comparis/`, Snapshot nach `docs/results/` |
| `DSPRO2_AERIAL_STORE` | Pfad | anderer Luftbild-Vektor-Store (Probeläufe mit Teil-Cache) |
| `DSPRO2_AERIAL_HOUSE` | Pfad | andere Pool/Garten-Merkmalsdatei (Probeläufe mit Teil-Cache) |
| `RENTML_MODEL_BUNDLE` | Pfad | Modell-Bundle der App (wie `--model`) |

## Daten

Lokale Daten (`data/raw`, `external`, `interim`, `cache`, `app`, `images*`), trainierte Modelle
und `mlruns/` sind in `.gitignore`. Versioniert sind nur der DSPRO1-Snapshot und die Baseline.

- **Inserate (Hauptdaten):** Comparis-Scrape (Apify, 26.10.–25.11.2026; 75'420 Inserate, nach
  Bereinigung 23'752 Miete und 30'317 Kauf) in `data/raw/comparis.db`, bereinigt und angereichert
  in `data/interim/comparis_cleaned.db` (Tabellen `rent`, `buy`, `listings`, …).
  Nutzungsbedingungen: `docs/DATENBESCHAFFUNG.md`.
- **Modellpopulation:** Mietwohnungen zur Marktmiete (`rentml.comparis.rent_population`), ohne
  Häuser/Villen und ohne 214 Kurzzeit-Wohnungen: 21'816 Objekte (13'254 Train / 4'295
  Kalibrierung / 4'267 Test, gruppiert nach Objekt). Häuser und Villen sind 4.8 % der Mietobjekte,
  aber rund ein Drittel des quadratischen Fehlers; `DSPRO2_POPULATION=all` nimmt sie wieder auf.
- **Bilder:** Comparis-CDN (`?width=400`) nach `data/images_400/`, Manifest in
  `data/interim/comparis_images.db` (477k Bilder, ~16 GB). Download mit
  `tools/download_images.py --width 400 --dedupe --ids-from data/interim/comparis_cleaned.db` im
  Schwesterprojekt `comparis-actor/`. Urheberrechtlich geschützt: nur lokal auswerten
  (`docs/BILDATEN.md`). Vektoren pro Datei in `data/interim/image_embeddings/`, Mittelwert pro
  Inserat in `data/interim/image_embeddings.parquet`.
- **Luftbilder:** swisstopo SWISSIMAGE (OGD, «© swisstopo») über den LV95-WMTS von geo.admin.ch,
  Cache in `data/cache/swissimage/<zoom>/<col>/<row>.jpeg` (Miete ca. 42k Kacheln, ~1 GB).
  10 Anfragen/s = halbe Fair-Use-Grenze der FSDI. Pro Inserat ein 224-px-Ausschnitt in `near`
  (1 m/px) und `wide` (2.5 m/px); für Kaufhäuser zusätzlich `house` (0.25 m/px), daraus
  Pool-Fläche und Grünanteil im Umkreis von 25 m (`data/interim/aerial_house.parquet`).
- **Anreicherung:** `rentml.enrichment` (EGID über geo.admin, GWR über BFS MADD, ÖV-Güteklasse,
  Solarkataster, STATPOP, Höhe); Cache `data/cache/geo_enrichment.jsonl`, abgebrochene Läufe
  setzen dort fort.
- **Kartengrundlage:** swissBOUNDARIES3D 2026-01; Seen, Gletscher und Relief aus swissTLMRegio
  und swissALTIRegio (`rentml.basemap`, Cache `data/external/basemap/`).
- **QoLI-Geodaten (~1.8 GB in `data/external/qoli/`):** ARE ÖV-Güteklassen, BAFU sonBASE und
  PolluMap, MeteoSchweiz Sonnenschein, BFS Arealstatistik, STATPOP, Leerwohnungsziffer und City
  Statistics, ESTV Steuerbelastung, OSM (ODbL). Quellen und Lizenzen:
  `docs/results/qoli_sources.md`.
- **Steuern:** ESTV-Steuerbelastung je Gemeinde 2018 und Steuerfüsse der Kantonshauptorte
  1995–2026 (`data/external/tax/`), BFS-Gemeindekorrespondenz 2018 → 2026.
- **Vergleichsdaten:** DSPRO1-Datenbank (Neon) bzw. Snapshot in `data/dspro1_snapshot/`
  (rentumo.ch, 9'405 Inserate ohne Text, Stand 13.04.2026).

## Projektstruktur

```
src/rentml/      Python-Paket, von Notebooks und App importiert
tests/           pytest, ein Testmodul pro Modul, ohne Netz und Datenbank
notebooks/       Cleaning, Mietpipeline (RQ1–RQ3), QoLI (RQ4), Kaufmodell, Feature-Experimente
docs/            Proposal, Report, Präsentationen, Data Sheet, AI Canvas, Evaluationsplan,
                 fig/, results/, archive/dspro1/
docker/          lokaler Dienst für die Inseratetext-Extraktion
pipelines/       DSPRO1-Scraper (Rust) und GWR-/swisstopo-Anreicherung
data/, models/   Snapshot und Baseline versioniert, sonst lokal
```

| Modul | Inhalt |
|---|---|
| `config` | Pfade und Konstanten des Evaluationsplans |
| `data` | Laden (DB/CSV), Schema, Dublettenprüfung, Cleaning, Splits, Feature-Engineering |
| `comparis` | Comparis-Rohdaten normalisieren, Miet-/Kauf-Scope, Modellpopulation, bereinigte DB |
| `enrichment`, `geo_batch` | Batch-Anreicherung (EGID, GWR, Standort-Layer, GWR-Fläche); HTTP-Cache, parallele Abfragen |
| `quality` | Adressen und Wohnfläche aus der Beschreibung, Flächenprüfung gegen GWR, Text-Widersprüche (`docs/DATENQUALITAET.md`) |
| `geo` | Gemeinde/Bezirk/Kanton, geo.admin-Adresssuche, GWR-Wohnungen (MADD) |
| `maps`, `basemap` | Kartenebenen der App (Median CHF/m², Seen); Seen, Gletscher und Relief für Abbildungen |
| `text`, `llm` | Anonymisierung, Sprache, Keywords, Attributregeln, TF-IDF, Embeddings; Claude-Extraktion |
| `text_model` | Textmodell der App (Keyword-Flags, TF-IDF-SVD, Out-of-Fold-Ridge), Bundle-Auswahl nach Eingaben |
| `images`, `image_embed` | Bild-Manifest, Foto-Gruppen und Near-Duplicates (Leakage), Bild-Ridge/PCA; CLIP/DINOv2-Embeddings |
| `photo_labels` | Foto-Labels pro Inserat (Raumtyp, Aussicht, Zustand) per CLIP-Zero-Shot |
| `aerial`, `aerial_embed` | SWISSIMAGE-Kacheln (WMTS, Drossel, Cache), Ausschnitte, Positionsgruppen; Embeddings |
| `aerial_house` | Pools und Gärten von Kaufhäusern aus 0.25-m-Ausschnitten (Pixelregeln) |
| `neighbours` | Lokales Preisniveau der k nächsten Inserate (out-of-fold, grössen- und typbereinigt) |
| `pooling` | DSPRO1-Rentumo-Snapshot mit Comparis poolen (Adress-Parsing, Quellen-Dubletten, Folds) |
| `folds` | Fold-parallele LightGBM-CV und Fortschreiben eingefrorener Splits |
| `models`, `nn` | Naive Baseline, LightGBM mit Target-Encoding, Optuna, GPBoost, SHAP; PyTorch-Netz |
| `intervals` | Monotone Quantil-LightGBM, (Mondrian-)CQR, Coverage, Modell-Bundle, Fair-Rent-Check |
| `evaluation` | Metriken, Bootstrap, Wilcoxon, Holm, MDE, Moran's I, Plot-Stil, MLflow |
| `qoli`, `qoli_data` | Index nach OECD/JRC, Robustheit, Hektar-Lookup; Quellen, Downloads, Indikatoren |
| `tax` | ESTV-Steuerbelastung je Gemeinde, Steuerfüsse, CV-Vergleich von Feature-Varianten |
| `description_api`, `description_fields`, `description_numeric` | Lokaler Extraktionsdienst (siehe unten): API, Attributschema, Zahlen aus dem Text |
| `app`, `app_figures` | Plotly-Dash-App |

Der vorregistrierte Evaluationsplan steht in `docs/EVALUATION_PLAN.md`. Experimente werden in
MLflow protokolliert:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

## Lokale Inseratetext-Extraktion (optional)

Ein Docker-Container bietet `POST /analyze-desc` an: `state` ist der Inseratetext (max. 2'000
Zeichen), `features` die Liste der fehlenden Feldnamen aus dem
[Attributschema](src/rentml/description_fields.py). Zimmerzahl und ausdrücklich genannte
Wohnfläche liest der Dienst regelbasiert, die übrigen Attribute ein lokales LLM (Qwen2.5-1.5B
über llama.cpp). Nicht belegte Attribute bleiben `null`, `false` steht für eine ausdrückliche
Verneinung. Unbekannte oder doppelte Feldnamen ergeben `400`, ein fehlendes Modell oder eine
abgebrochene Antwort `503`. Der Dienst schreibt nicht in die DB, speichert keine Beschreibungen
und sendet nichts an externe LLM-Dienste; der Aufrufer übernimmt nur Nicht-`null`-Werte in noch
leere Felder.

Ein Build startet kein Modell und lädt keine Gewichte:

```bash
docker compose -f docker/description/compose.yaml build
```

Für einen Live-Test `qwen2.5-1.5b-instruct-q4_k_m.gguf` aus dem
[GGUF-Repository](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) nach `models/` legen
(oder `RENTLENS_GGUF_FILE` setzen) und mit NVIDIA-GPU und CUDA-fähigem Docker starten; nur die
API ist auf `127.0.0.1:8000` erreichbar. Ausgelegt auf 8 GB VRAM (4-Bit, 4'096 Token Kontext,
ein Slot); der tatsächliche Verbrauch ist noch nicht gemessen.

```bash
docker compose -f docker/description/compose.yaml up
```

```bash
curl -s http://127.0.0.1:8000/analyze-desc -H 'Content-Type: application/json' -d '{"state": "3.5 Zimmer ohne Lift", "features": ["rooms", "has_lift", "area_sqm"]}'
```

Erwartet: `{"rooms": 3.5, "has_lift": false, "area_sqm": null}`.

## Tests und Linting

```bash
uv run --extra app pytest
```

```bash
ruff check src tests && ruff format --check src tests
```

## Abgaben

| Termin | Abgabe | Ablage |
|---|---|---|
| 11.12.2026 | App & Deployment | `src/rentml/app.py` |
| 17.12.2026 | Schlusspräsentation | `docs/presentation-final/` |
| 31.12.2026 | Schlussabgabe (Report) | `docs/project-report/` (Build mit `latexmk -pdf`) |
