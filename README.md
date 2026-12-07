# DSPRO2 – RentLens: Mietpreise in der Schweiz

> HSLU DSPRO2 HS26 · Team 6 · Elias Martinelli, Timo Schlumpf
> Umsetzung des Project Proposals (`docs/project-proposal/`): räumliches Mixed-Effects-Boosting,
> Textmerkmale, kalibrierte Intervalle pro Wohnung, Quality-of-Life-Index und Fair-Rent-Check.

DSPRO1 (Streamlit-Prototyp) ist abgeschlossen und liegt in `docs/archive/dspro1/`, das damals
gewählte Modell als Vergleichs-Baseline in `models/baseline/`.

## Schnellstart

```bash
uv sync --all-extras
uv run python -m ipykernel install --sys-prefix --name dspro2 --display-name "DSPRO2 (uv, Python 3.12)"
uv run python -m rentml.enrichment                      # GWR-/swisstopo-Anreicherung der Comparis-Inserate (Cache, ca. 15 min)
uv run jupyter lab notebooks/comparis_cleaning.ipynb     # Comparis bereinigen + anreichern -> data/interim/comparis_cleaned.db
uv run jupyter lab notebooks/dspro2_ml_pipeline_comparis.ipynb  # Mietmodell auf Comparis (RQ1–RQ3), rent_bundle_v2
uv run jupyter lab notebooks/dspro2_buy_model.ipynb      # Kaufpreismodell (Erweiterung), buy_bundle_v1
uv run jupyter lab notebooks/dspro2_ml_pipeline.ipynb   # Mietmodell auf dem DSPRO1-Snapshot (Vergleich), rent_bundle_v1
uv run jupyter lab notebooks/dspro2_qoli.ipynb          # Quality-of-Life-Index (RQ4), Comparis vs DSPRO1-Snapshot
uv run jupyter lab notebooks/dspro2_tax_enrichment.ipynb  # Steuerbelastung als Feature (Miete/Kauf, nur Train-CV)
uv run python -m rentml.image_embed                      # Inseratebilder einbetten (CLIP ViT-B/32 + DINOv2-S, GPU ca. 40 min)
uv run jupyter lab notebooks/dspro2_image_features.ipynb  # Bilder als Feature-Block (Miete/Kauf, Train-CV + Hold-out)
uv run python -m rentml.photo_labels                     # CLIP-Zero-Shot-Labels der Fotos pro Inserat (ca. 1 min)
uv run jupyter lab notebooks/dspro2_data_quality.ipynb   # Qualitätsschritt vorher/nachher (Adressen, Fläche, GWR-Check)
uv run python -m rentml.aerial --tables rent              # SWISSIMAGE-Kacheln laden (WMTS, 10 Anfragen/s, ca. 70 min)
uv run python -m rentml.aerial_embed --tables rent        # Luftbild-Ausschnitte einbetten (CLIP + DINOv2, GPU ca. 3 min)
uv run jupyter lab notebooks/dspro2_aerial_features.ipynb  # Luftbilder als Feature-Block (Miete, Train-CV; Hold-out nur full)
uv run python -m rentml.aerial --tables buy --category house --scales house  # 0.25-m-Kacheln der Kaufhäuser (ca. 19k, 30 min)
uv run python -m rentml.aerial_house                       # Pool-Fläche und Grünanteil je Hausposition (ca. 3 min)
uv run jupyter lab notebooks/dspro2_aerial_house.ipynb     # Pool/Garten aus Luftbild vs. Inserat, Kauf-CV (Hold-out nur full)
uv run jupyter lab notebooks/dspro2_neighbour_price.ipynb  # Preisniveau der nächsten Inserate (Miete/Kauf, nur Train-CV)
uv run --extra app python -m rentml.app                 # App auf http://127.0.0.1:8050
```

Ohne `--all-extras` fehlen PyTorch, sentence-transformers und das Anthropic-SDK; die betroffenen
Notebook-Abschnitte werden übersprungen.

## Laufmodi (Umgebungsvariablen)

| Variable | Werte | Wirkung |
|---|---|---|
| `DSPRO2_RUN_MODE` | `full` (Standard), `fast` | `fast` = kleine Budgets für einen Probelauf |
| `DSPRO2_DATA_SOURCE` | `auto` (Standard), `db`, `csv` | `auto` nutzt die Datenbank, wenn `DATABASE_URL` gesetzt ist, sonst den DSPRO1-Snapshot |
| `DATABASE_URL` | Postgres-URL | nur über `.env` oder Umgebung, nie im Code |
| `DSPRO2_RUN_LLM` | `0` / `1` | Attributextraktion mit Claude (kostet Geld, braucht `ANTHROPIC_API_KEY`) |
| `DSPRO2_FETCH_OSM` | `0` / `1` | OSM-Amenities über Overpass laden |
| `DSPRO2_QOLI_REFRESH` | `0` / `1` | QoLI-Hektarindikatoren neu berechnen (ca. 8 min) |
| `DSPRO2_AERIAL_STORE` | Pfad | anderer Luftbild-Vektor-Store für das Luftbild-Notebook (Probeläufe mit Teil-Cache) |
| `DSPRO2_AERIAL_HOUSE` | Pfad | andere Pool/Garten-Merkmalsdatei für das Pool/Garten-Notebook (Probeläufe mit Teil-Cache) |
| `DSPRO2_QOLI_LISTINGS` | `comparis` (Standard), `snapshot` | Inserate im QoLI-Notebook; Comparis-Ergebnisse nach `docs/results/comparis/` und `docs/fig/comparis/`, Snapshot-Ergebnisse wie bisher direkt in `docs/results/` |
| `DSPRO2_CLEANED_DB` | Dateiname in `data/interim/` | Cleaning-Notebook schreibt die bereinigte DB dorthin statt nach `comparis_cleaned.db` (Vergleich vorher/nachher) |
| `DSPRO2_POPULATION` | `apartments` (Standard), `all` | Modellpopulation: nur Mietwohnungen (Villen/Häuser sind ein anderes Produkt) oder alle Mietobjekte |
| `DSPRO2_TUNE_METRIC` | `RMSE` (Standard), `MAE`, `R2` | Optuna-Kriterium auf den gruppierten CV-Folds (CHF-Skala) |

```bash
DSPRO2_RUN_MODE=fast DSPRO2_DATA_SOURCE=csv uv run jupyter nbconvert --to notebook --execute --inplace notebooks/dspro2_ml_pipeline.ipynb
```

## Daten

- **Inserate (Hauptdaten):** Comparis-Scrape (Apify, Stand 25.11.2026; 75'420 Inserate,
  nach Bereinigung 23'752 Miete und 30'317 Kauf) in `data/raw/comparis.db`,
  bereinigt und angereichert in `data/interim/comparis_cleaned.db` (Tabellen `rent`, `buy`,
  `listings`, …; lokal, nicht versioniert, Nutzungsbedingungen siehe `docs/DATENBESCHAFFUNG.md`).
- **Bilder:** Comparis-CDN mit `?width=400` nach `data/images_400/`, Manifest in
  `data/interim/comparis_images.db` (Tabelle `listing_images`; 477k Bilder, ~16 GB,
  ~2 h). Download: `tools/download_images.py --width 400 --dedupe --ids-from
  data/interim/comparis_cleaned.db` im Schwesterprojekt `comparis-actor/`. Urheberrechtlich
  geschützt: nur lokal auswerten, nicht veröffentlichen (`docs/BILDATEN.md`).
  `rentml.image_embed` schreibt einen Vektor pro Datei nach `data/interim/image_embeddings/`
  und den Mittelwert pro Inserat nach `data/interim/image_embeddings.parquet`.
- **Luftbilder:** swisstopo SWISSIMAGE (Orthofoto, OGD, Quellenangabe «© swisstopo») über den
  LV95-WMTS von geo.admin.ch; Kachel-Cache in `data/cache/swissimage/<zoom>/<col>/<row>.jpeg`
  (Miete: ca. 42k Kacheln, ~1 GB). Der Downloader bleibt mit 10 Anfragen/s bei der Hälfte der
  Fair-Use-Grenze der FSDI-Nutzungsbedingungen (1'200/min für WMTS). Pro Inserat mit genauer
  Position ein 224-px-Ausschnitt in zwei Massstäben (`near` 1 m/px, `wide` 2.5 m/px);
  `rentml.aerial_embed` schreibt die Vektoren nach `data/interim/aerial_embeddings/`.
  Für Kaufhäuser zusätzlich 0.25 m/px (`house`, ca. 19k Kacheln): `rentml.aerial_house` misst
  Pool-Fläche und Grünanteil im Umkreis von 25 m (`data/interim/aerial_house.parquet`).
- **Anreicherung:** `rentml.enrichment` wiederholt die DSPRO1-Anreicherung (EGID über geo.admin,
  GWR über BFS MADD, ÖV-Güteklasse, Solarkataster, STATPOP, Höhe); Antworten im Cache
  `data/cache/geo_enrichment.jsonl`, abgebrochene Läufe setzen dort fort.
- **Modellpopulation:** Mietwohnungen (`rentml.comparis.rent_population`); Häuser und Villen sind
  4.8 % der Mietobjekte, aber rund einen Drittel des quadratischen Fehlers eines Wohnungsmodells
  (R² 0.55 statt 0.80) und kommen mit `DSPRO2_POPULATION=all` wieder dazu.
- **Vergleichsdaten:** DSPRO1-Datenbank (Neon) bzw. der versionierte Snapshot in
  `data/dspro1_snapshot/` (9'405 Inserate ohne Text, Stand 13.04.2026, kein RQ1).
- **Geografie:** swissBOUNDARIES3D 2026-01 (swisstopo, OGD), beim ersten Lauf nach `data/external/`.
- **QoLI-Geodaten (~1.8 GB nach `data/external/qoli/`):** ARE ÖV-Güteklassen, BAFU sonBASE Lärm,
  BAFU PolluMap, MeteoSchweiz Sonnenschein, BFS Arealstatistik und STATPOP, ESTV Steuerbelastung,
  BFS Leerwohnungsziffer und City Statistics, OSM (ODbL). Quellen und Lizenzen:
  `rentml.qoli_data.SOURCES` bzw. `docs/results/qoli_sources.md`.
- **Steuern:** ESTV-Steuerbelastung je Gemeinde 2018 (letzte Gemeindedatei, aus dem QoLI-Ordner)
  und ESTV-Steuerfüsse der Kantonshauptorte 1995–2026 (nach `data/external/tax/`), BFS-Gemeinde-
  korrespondenz 2018 → 2026; siehe `notebooks/dspro2_tax_enrichment.ipynb`.

Lokale Daten (`data/raw`, `external`, `interim`, `cache`, `app`, `images*`), trainierte Modelle und `mlruns/`
sind in `.gitignore`.

## Aufbau

```
src/rentml/      Python-Paket, von Notebooks und App importiert
tests/           pytest, ein Testmodul pro Modul, ohne Netz und Datenbank
notebooks/       ML-Pipeline (RQ1–RQ3) und QoLI (RQ4)
docs/            Proposal, Evaluationsplan, fig/, results/, archive/dspro1/
pipelines/       Rust-Scraper und GWR-/swisstopo-Anreicherung
data/, models/   Snapshot und Baseline versioniert, sonst lokal
```

| Modul | Inhalt |
|---|---|
| `config` | Pfade und Konstanten des Evaluationsplans |
| `data` | Laden (DB/CSV), Schema, Dublettenprüfung, Cleaning, Splits, Feature-Engineering |
| `comparis` | Comparis-Rohdaten normalisieren, Miet-/Kauf-Scope, Kauf-Domainregeln, bereinigte DB lesen/schreiben |
| `enrichment`, `geo_batch` | Batch-Anreicherung (EGID über Inserat- oder Beschreibungsadresse, GWR, Standort-Layer, GWR-Fläche); HTTP-Cache und parallele Abfragen |
| `quality` | Datenqualität: Adressen und Wohnfläche aus der Beschreibung, Flächenprüfung gegen GWR-Wohnungen, Lücken aus Geschwister-Inseraten, Text-Widersprüche (`docs/DATENQUALITAET.md`) |
| `geo` | Gemeinde/Bezirk/Kanton, geo.admin-Adresssuche, GWR-Wohnungen (MADD) |
| `maps` | Kartenebenen der App (Median CHF/m² je Einheit) und Seen-Ebene (BFS, generalisierte Grenzen) |
| `text`, `llm` | Anonymisierung, Sprache, Keywords, Attributregeln, TF-IDF, Embeddings; Claude-Extraktion |
| `text_model` | Textmodell für die App: Keyword-Flags, TF-IDF-SVD und Out-of-Fold-Ridge als sklearn-Transformer, Tuning auf festen Fold-Matrizen, Bundle-Auswahl mit/ohne Inseratetext |
| `images`, `image_embed` | Bild-Manifest, Mittelwert-Vektoren pro Inserat, Foto-Gruppen und Near-Duplicates (Leakage), Out-of-Fold-Bild-Ridge und PCA als sklearn-Transformer; Embeddings mit CLIP/DINOv2 (PyTorch) |
| `photo_labels` | Lesbare Foto-Labels pro Inserat (Raumtyp, Aussicht, Zustand) per CLIP-Zero-Shot aus den gespeicherten Vektoren |
| `aerial`, `aerial_embed` | SWISSIMAGE-Kacheln (WMTS, Fair-Use-Drossel, Cache), Ausschnitte um genaue Inseratepositionen, Positionsgruppen; Embeddings der Ausschnitte mit denselben Backbones |
| `aerial_house` | Pools und Gärten von Kaufhäusern aus 0.25-m-Ausschnitten (Pixelregeln: türkise Wasserflächen mit Garten ringsum, Vegetationsanteil) |
| `neighbours` | Lokales Preisniveau: Median log CHF/m² der k nächsten Miet- oder Kaufinserate (out-of-fold, ohne Inserate derselben Foto-Gruppe, grössen- und typbereinigt) als sklearn-Transformer |
| `models`, `nn` | Naive Baseline, LightGBM mit Target-Encoding (Tuning wahlweise auf MAE, RMSE oder R², Preisschichtung über `price_weights`), Optuna, GPBoost, SHAP; PyTorch-Netz |
| `intervals` | Monotone Quantil-LightGBM, (Mondrian-)CQR, Coverage, Modell-Bundle, Fair-Rent-Check |
| `evaluation` | Metriken, Bootstrap, Wilcoxon, Holm, MDE, Moran's I, Plot-Stil, MLflow |
| `qoli`, `qoli_data` | Index nach OECD/JRC und Robustheit; Quellen, Downloads, Indikatoren |
| `tax` | ESTV-Steuerbelastung je Gemeinde (Kanton/Gemeinde getrennt), Steuerfüsse der Kantonshauptorte, CV-Vergleich von Feature-Varianten |
| `app`, `app_figures` | Plotly-Dash-App |

Abbildungen landen in `docs/fig/`, Tabellen in `docs/results/`, der vorregistrierte
Evaluationsplan steht in `docs/EVALUATION_PLAN.md`.

## RentLens (Dash-App)

| Seite | Inhalt |
|---|---|
| `/mietcheck` | Fair-Rent-Check: Adresse suchen, Wohnung aus dem GWR wählen (füllt Fläche und Zimmer), Urteil unter/im/über dem 80 %-Intervall, Marktperzentil, SHAP-Treiber, erkannte Textmerkmale, QoLI der Gemeinde, Links zu BWO und Mieterverband. Mit einem Inseratetext (ab 50 Zeichen) rechnet das Textmodell mit eigenen kalibrierten Intervallen, sonst das Modell ohne Text |
| `/vermieter` | Angebotsband (25.–75. Perzentil), kalibriertes Intervall, What-if über die Fläche |
| `/karte` | Median CHF/m² pro Kanton, Bezirk oder Gemeinde (ab 20 Objekten) |

- Die Karte legt die Seen (BFS, ab ca. 5 km²) als eigene Ebene über die Gemeinden, weil
  swissBOUNDARIES3D die meisten Seen den Anstössergemeinden zuschlägt.
- Die App nutzt das Comparis-Modell: `dspro2_ml_pipeline_comparis.ipynb` schreibt
  `models/rent_bundle_v2.joblib` (mit Text-Variante) und die Kartenebenen nach
  `data/app/comparis/`. Ein anderes Modell lässt sich mit `--model` oder `$RENTML_MODEL_BUNDLE`
  laden, z. B. das DSPRO1-Vergleichsmodell `models/rent_bundle_v1.joblib`; dessen Karten liegen
  in `data/app/`. Das QoLI-Notebook schreibt `data/app/qoli_municipalities.parquet`. Fehlt das
  Modell, zeigen die Werkzeuge einen Hinweis.
- **Varianten im Bundle:** `rent_bundle_v2.joblib` enthält neben dem Adressmodell (S0) das
  Textmodell, ein Modell mit den Inserat-Details (Etage, Lift, Balkon, Parkplatz, …), eines mit
  Text und Details sowie eines mit Text, Details und Fotos. Der Mietcheck bietet dafür ein
  optionales Detail-Formular und einen Foto-Upload (bis 6 Bilder, CLIP + DINOv2, lokal auf der
  CPU eingebettet, nur im Arbeitsspeicher; dafür `uv sync --extra dl --extra text`).
  Solange der Notebook-Lauf das offizielle Bundle noch nicht geschrieben hat, lässt sich die
  App mit dem vorbereiteten Varianten-Bundle starten:
  `uv run --extra app --extra dl --extra text python -m rentml.app --model models/rent_bundle_v2_preview.joblib`. `rentml.text_model.select_bundle` wählt die stärkste
  Variante, die die Eingaben erlauben; die Antwort nennt sie.
- Adress- und Gebäudedaten kommen live von api3.geo.admin.ch, die Wohnungen eines Gebäudes vom
  BFS-Dienst MADD (eCH-0206). Eingaben werden nicht gespeichert; die App gibt keine rechtliche
  Beurteilung (Art. 269 ff. OR).

## Lokale Inseratetext-Extraktion (optional)

Ein separater Docker-Container bietet `POST /analyze-desc` an. Der Aufrufer übergibt den
Inseratetext in `state` (max. 2'000 Zeichen) und nur die fehlenden Feature-Namen in `features`.
Die API verwendet das [RentLens-Attributschema](src/rentml/description_fields.py), kann aber mit
anderen Schemata konfiguriert werden. Zimmerzahl und explizit als Wohnfläche bezeichnete
Messwerte werden direkt aus dem Text gelesen; mehrdeutige Angaben bleiben `null` und werden
nicht vom LLM geschätzt. Die übrigen Attribute wertet das lokale LLM aus.
Ein nicht belegtes Attribut bleibt `null`; `false` steht
für eine explizite Verneinung. Unbekannte oder doppelte Feldnamen ergeben `400`, ein nicht
verfügbares Modell oder eine abgebrochene Antwort `503`. Der Dienst schreibt nicht in die DB;
der Aufrufer übernimmt nur Nicht-`null`-Werte in noch leere Felder (z. B. `area_sqm` → `area`).

Ein Image-Build startet kein Modell und lädt keine Modellgewichte herunter:

```powershell
docker compose -f docker/description/compose.yaml config --quiet
docker compose -f docker/description/compose.yaml build
```

**Erst für einen späteren Live-Test:** Die Datei `qwen2.5-1.5b-instruct-q4_k_m.gguf` aus dem
[GGUF-Repository](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) unter `models/`
ablegen oder `RENTLENS_GGUF_FILE` auf ihren Pfad setzen. Mit NVIDIA-GPU und CUDA-fähigem Docker
startet `docker compose -f docker/description/compose.yaml up` API und llama.cpp im selben
Container. Nur die API ist auf Host-Port `127.0.0.1:8000` erreichbar. Die 4-Bit-Quantisierung,
4'096 Kontext-Token und ein einzelner Inferenz-Slot sind für ein 8-GB-VRAM-Budget vorgesehen;
der tatsächliche Verbrauch ist noch nicht gemessen. Beschreibungen werden nicht an einen
externen LLM-Dienst gesendet oder vom Dienst gespeichert.

```powershell
$body = @{ state = '3.5 Zimmer ohne Lift'; features = @('rooms', 'has_lift', 'area_sqm') }
Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/analyze-desc' -ContentType 'application/json' -Body ($body | ConvertTo-Json)
```

Erwartet: `{"rooms": 3.5, "has_lift": false, "area_sqm": null}`.

## Tests und Linting

```bash
uv run --extra app pytest
ruff check src tests && ruff format --check src tests
```

MLflow-UI: `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.
