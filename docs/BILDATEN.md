# Bilddaten der Comparis-Inserate

Stand 03.12.2026. Kurzkontext für die Integration von Inseratebildern in die bestehende
Pipeline (RentLens, `rent_bundle_v2`). Alles lokal, nichts davon ist versioniert.

## Wo was liegt

| Was | Pfad |
|---|---|
| Bilder | `data/images_400/<listing_id>/<position>.<ext>` (`jpg`, `avif`, `png`, `webp`) |
| Manifest | `data/interim/comparis_images.db`, Tabelle `listing_images` |
| Download-Tool | `../comparis-actor/tools/download_images.py` (nicht Teil dieses Repos) |

Die Bilder sind CDN-Resizes mit `?width=400` (Bunny-CDN von Comparis), keine Originale.
`data/images_400/` und `data/interim/` stehen in `.gitignore`.

## Schema `listing_images`

```sql
CREATE TABLE listing_images (
    listing_id   TEXT NOT NULL,   -- Comparis-Inserate-ID, als TEXT
    position     INTEGER NOT NULL,-- 1..n, Reihenfolge im Inserat
    url          TEXT NOT NULL,   -- Original-CDN-URL (für Re-Download in anderer Auflösung)
    path         TEXT,            -- relativ zum Projekt-Root, z. B. data/images_400/1234/01.jpg
    content_type TEXT,            -- image/jpeg | image/avif | image/png | image/webp | image/gif
    bytes        INTEGER,
    sha256       TEXT,            -- Inhalts-Hash, für Dedupe und Leakage-Checks
    downloaded_at TEXT,
    width        INTEGER,         -- 400
    PRIMARY KEY (listing_id, position)
);
```

`sha256` ist über mehrere `listing_id`s nicht eindeutig: 9.8 % der Zeilen zeigen auf dieselbe
Datei (dieselbe Wohnung, mehrfach inseriert). `path` ist dann identisch.

## Join mit den bereinigten Daten

**Typ-Falle:** `rent.listing_id` / `buy.listing_id` sind INTEGER, `listing_images.listing_id`
ist TEXT. Ohne Cast joint nichts (stiller Leerjoin).

```sql
select l.listing_id, i.position, i.path
from (select listing_id from rent union all select listing_id from buy) l
join listing_images i on i.listing_id = cast(l.listing_id as text)
```

```python
imgs = pd.read_sql("select * from listing_images", con)
rent = pd.read_sql("select * from rent", con)
rent["listing_id"] = rent["listing_id"].astype(str)
cover = imgs[imgs.position == 1]  # ein Bild pro Inserat
df = rent.merge(cover, on="listing_id", how="left")
```

Ein Merge auf alle Bilder explodiert die Zeilenzahl (Ø 9.3 pro Inserat). Für ein
Tabellenmodell erst aggregieren: Cover, oder ein Embedding pro Inserat.

## Stand und Abdeckung

- 51'429 von 54'069 bereinigten Inseraten (95.1 %) haben Bilder, 476'514 Dateien, 14.18 GB.
- Ø 9.3 Bilder pro Inserat, max. 18, Ø 29 KB pro Datei.
- 2'640 Inserate ohne Bilder: die hatten schon im Rohbestand kein `images_json`.
- 19 Inserate ohne `position = 1` (erstes Bild war 404) → Cover ist `min(position)`.
- 205 Dateien sind < 2 KB (Platzhalter/Icons) → vor dem Training filtern.
- Content-Types: 74 % JPEG, **21 % AVIF**, 3 % PNG, 2.3 % WebP, 10 GIF.

## Fallstricke

1. **AVIF (21 %)**: ohne `pillow-avif-plugin` (oder libavif) bricht der DataLoader bei jedem
   fünften Bild. Entweder Plugin installieren oder die 98k Dateien einmalig nach JPEG wandeln.
2. **Kein festes Seitenverhältnis**: `width` ist fixiert, die Höhe nicht. Im Loader
   `Resize` + `CenterCrop` auf die Modellgrösse (224/384), `convert("RGB")`, EXIF-Orientierung
   beachten.
3. **Leakage**: identische `sha256` können in Train und Test landen, wenn dieselbe Wohnung
   mehrfach inseriert ist. Beim Split über `sha256` (oder Objekt-ID) gruppieren, nicht nur
   über `listing_id`.
4. **Recht**: Die Fotos sind urheberrechtlich geschützt. Nur lokal für die Analyse verwenden,
   nicht veröffentlichen, nicht in die App oder ins Repo einbinden.

## Sinnvolle Integration

End-to-end-CNN für ein Tabellenmodell ist Overkill. Üblich ist ein Embedding pro Bild:

1. Vortrainiertes Backbone (CLIP ViT-B/32, DINOv2-S) auf 400 px, `eval()` + `no_grad`.
2. Pro Inserat aggregieren (Mittelwert oder Median der Bildvektoren, plus `n_images`).
3. Als Feature-Block an `rent_bundle_v2` übergeben; fehlende Bilder bleiben `NaN`
   (LightGBM kann das).
4. Nur auf den Train-Folds fitten, alles andere ist Leakage.

Die Bilder zeigen den Zustand zum Inserate-Zeitpunkt, nicht den des Gebäudes – das ist bei
der Interpretation der SHAP-Werte zu erwähnen.

## Stand der Auswertung (03.12.2026)

Umgesetzt, nicht versioniert sind nur die Daten (alles unter `data/interim/`):

| Was | Wo |
|---|---|
| Embeddings pro Datei (CLIP ViT-B/32, 512-d; DINOv2-S, 384-d; 224 px Center-Crop, fp16) | `python -m rentml.image_embed` → `data/interim/image_embeddings/` (`files.parquet`, `<backbone>.npy`, `meta.json` mit Hub-Revision); 429'389 Dateien in 40 min auf der RTX 2000, 1 Datei nicht lesbar |
| Mittelwert pro Inserat | `data/interim/image_embeddings.parquet` (`listing_id`, `model`, `dim`, `n_images`, `vector`) |
| Bild-Block für LightGBM | `rentml.images.ImageFeatures`: Out-of-Fold-Ridge auf log CHF/m² (`img_rate`) + 16 PCA-Komponenten + `n_images`; Inserate ohne Bild bekommen das Modell ohne Bilder |
| Ablation | `notebooks/dspro2_image_features.ipynb`, Tabellen in `docs/results/images/`, Grafiken in `docs/fig/images/` |

`images_cover.parquet` (Nachtrag unten) enthält ein Coverbild pro Inserat; der Mittelwert über
alle Bilder bleibt der vorgesehene Block (`images.listing_vectors(..., how="cover")` nutzt es).

**Duplikate:** CLIP eignet sich nicht, um gleiche Fotos zu erkennen – Wohnungsfotos liegen in
CLIP alle nah beieinander (169 Mio. Dateipaare der Mietobjekte mit Kosinus ≥ 0.90). DINOv2 trennt
sauber: ab Kosinus 0.97 zeigen zwei Dateien dasselbe Foto (anders zugeschnitten oder kodiert),
darunter verschiedene, ähnliche Räume (Sichtprüfung lokaler Stichproben). Foto-Gruppen =
gemeinsame Datei oder DINOv2 ≥ 0.97; 17.9 % der Miet-Testobjekte sind so mit Trainingsobjekten
verbunden, nur 6.3 % sehen nach derselben Wohnung aus.

**Ergebnis** (gruppierte 5-fach-CV mit den Folds und Parametern der ausgelieferten Modelle,
3 Seeds; Hold-out einmal gelesen; MAE in CHF):

| Modell | ohne Bilder | mit Bildern | Gewinn | 95 %-KI |
|---|---:|---:|---:|---:|
| Miete S0, Hold-out | 318.8 | 289.6 | +29.2 (9.2 %) | +21.5 bis +36.8 |
| Miete Textmodell, Hold-out | 281.3 | 269.8 | +11.5 (4.1 %) | +6.4 bis +16.5 |
| Kauf S0, Hold-out | 247'161 | 218'237 | +28'924 (11.7 %) | +22'487 bis +35'175 |
| Kauf mit Text, Hold-out | 231'832 | 216'128 | +15'704 (6.8 %) | +11'472 bis +20'122 |

Auf Objekten ohne Bildverbindung zum Training ist der Gewinn gleich gross oder grösser, also kein
Leakage-Effekt. Die Bilder liefern vor allem **Zustand und Ausbau**: S0 überschätzt Wohnungen mit
veralteten Innenbildern und unterschätzt moderne; der Gewinn ist 11 % in älteren Gebäuden und null
in Neubauten ab 2020.

**Offen:** Kein Bildmodell wird ausgeliefert (App, Bundles, Intervalle unverändert). Für die App
bräuchte es einen Foto-Upload (eigene Handyfotos statt Profi-Inseratebilder) und eine Klärung, ob
ein auf diesen Fotos trainiertes Modell überhaupt eingesetzt werden darf.

## Nachtrag 04.12.2026

- AVIF wurde nach JPEG (Qualität 90) konvertiert: 90'906 Dateien, 98'715 Manifest-Zeilen. Die
  `.avif`-Dateien sind gelöscht, das Manifest zeigt auf `.jpg` (Ø 33 KB, total 15.66 GB).
- `files.parquet` und `photo_labels_files.parquet` wurden auf die neuen `sha256` umgeschrieben
  (Pfad `.avif` → `.jpg`, Hash aus dem Manifest); Vektorreihenfolge und `.npy`-Dateien sind
  unverändert. Die Vektoren stammen aber aus den AVIF-Pixeln: ein erneuter Lauf von
  `python -m rentml.image_embed` würde JPEG-Pixel einbetten und minimal andere Vektoren liefern.
  Danach müssten `image_embeddings.parquet` und die Ablation neu erzeugt werden.
- `data/interim/images_cover.parquet` gebaut: 51'428 Inserate, ein Bild pro Inserat (Ø 38 KB,
  `bytes > 2000`), `n_images` als Spalte.
