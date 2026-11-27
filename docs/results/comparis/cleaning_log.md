| analysis | step | n_rows | removed | retained_pct |
|:---------|:-----|-------:|--------:|-------------:|
| all | raw listings | 75420 | 0 | 100.0 |
| rent | rentals with monthly price and coordinates | 31669 | 0 | 42.0 |
| rent | one row per object (dedup) | 27760 | 3909 | 36.8 |
| rent | admin match in Switzerland | 27760 | 0 | 36.8 |
| rent | domain rules (area, rent, rooms) | 23752 | 4008 | 31.5 |
| rent | of which market apartments without CHF/m² outlier | 21569 | 2183 | 28.6 |
| buy | flats and houses for sale with total price and coordinates | 43505 | 0 | 57.7 |
| buy | one row per object (dedup) | 37867 | 5638 | 50.2 |
| buy | admin match in Switzerland | 37867 | 0 | 50.2 |
| buy | domain rules (price >= 50k, area, rooms) | 30317 | 7550 | 40.2 |
| buy | of which without CHF/m² outlier | 29584 | 733 | 39.2 |
