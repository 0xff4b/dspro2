| step                                       |   n_rows |   removed |   removed_pct |   retained_pct |
|:-------------------------------------------|---------:|----------:|--------------:|---------------:|
| raw listings                               |    75420 |         0 |          0    |          100.0 |
| rentals with monthly price and coordinates |    31669 |     43751 |         58    |           42.0 |
| one row per object (dedup)                 |    27707 |      3962 |         12.5  |           36.7 |
| admin match in Switzerland                 |    27707 |         0 |          0    |           36.7 |
| domain rules (area, rent, rooms)           |    24152 |      3555 |         12.8  |           32.0 |
| price-per-m² outliers                      |    23515 |       637 |          2.64 |           31.2 |
