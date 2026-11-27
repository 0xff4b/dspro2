| step                                       |   n_rows |   removed |   removed_pct |   retained_pct |
|:-------------------------------------------|---------:|----------:|--------------:|---------------:|
| raw listings                               |    75420 |         0 |          0    |          100.0 |
| rentals with monthly price and coordinates |    31669 |     43751 |         58    |           42.0 |
| one row per object (dedup)                 |    27760 |      3909 |         12.3  |           36.8 |
| admin match in Switzerland                 |    27760 |         0 |          0    |           36.8 |
| domain rules (area, rent, rooms)           |    23752 |      4008 |         14.4  |           31.5 |
| price-per-m² outliers                      |    23131 |       621 |          2.61 |           30.7 |
