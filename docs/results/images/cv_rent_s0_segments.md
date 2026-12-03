<!-- CV MAE s0 vs s0+both; gain_pct > 0 = photos help -->
| dimension        | segment          |     n |   MAE_ref |   MAE_new |   gain_pct |
|:-----------------|:-----------------|------:|----------:|----------:|-----------:|
| photos           | 0                |  1079 |   344.576 |   344.576 |     0      |
| photos           | 1-4              |  1447 |   304.67  |   285.21  |     6.3872 |
| photos           | 10+              |  4403 |   417.925 |   366.023 |    12.419  |
| photos           | 5-9              |  6660 |   256.951 |   230.256 |    10.389  |
| language region  | de               |  7957 |   284.305 |   253.567 |    10.8115 |
| language region  | fr               |  4366 |   360.435 |   331.767 |     7.9537 |
| language region  | it               |  1266 |   417.217 |   366.09  |    12.2542 |
| price quartile   | Q1               |  3471 |   168.299 |   149.287 |    11.2965 |
| price quartile   | Q2               |  3368 |   188.34  |   171.249 |     9.0745 |
| price quartile   | Q3               |  3356 |   246.98  |   220.465 |    10.7357 |
| price quartile   | Q4               |  3394 |   682.59  |   617.2   |     9.5797 |
| building         | new (>= 2020)    |  1648 |   288.212 |   287.682 |     0.184  |
| building         | older or unknown | 11941 |   325.693 |   289.381 |    11.149  |
| photo link in CV | clean            | 11549 |   331.375 |   299.121 |     9.7333 |
| photo link in CV | linked           |  2040 |   263.246 |   232.867 |    11.5401 |
