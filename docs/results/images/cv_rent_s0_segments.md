<!-- CV MAE s0 vs s0+both; gain_pct > 0 = photos help -->
| dimension        | segment          |     n |   MAE_ref |   MAE_new |   gain_pct |
|:-----------------|:-----------------|------:|----------:|----------:|-----------:|
| photos           | 0                |  1566 |   378.595 |   378.595 |     0      |
| photos           | 1-4              |  1440 |   309.808 |   283.329 |     8.5468 |
| photos           | 10+              |  4365 |   414.709 |   366.409 |    11.6467 |
| photos           | 5-9              |  6635 |   258.489 |   230.756 |    10.7286 |
| language region  | de               |  8134 |   286.591 |   254.086 |    11.3421 |
| language region  | fr               |  4570 |   370.129 |   344.461 |     6.9348 |
| language region  | it               |  1302 |   416.018 |   376.648 |     9.4634 |
| price quartile   | Q1               |  3626 |   170.196 |   151.678 |    10.8806 |
| price quartile   | Q2               |  3380 |   191.809 |   172.605 |    10.0121 |
| price quartile   | Q3               |  3504 |   248.658 |   220.183 |    11.4514 |
| price quartile   | Q4               |  3496 |   694.376 |   636.845 |     8.2853 |
| building         | new (>= 2020)    |  1687 |   283.317 |   277.989 |     1.8803 |
| building         | older or unknown | 12319 |   331.709 |   297.293 |    10.3754 |
| photo link in CV | clean            | 11976 |   336.771 |   304.607 |     9.5507 |
| photo link in CV | linked           |  2030 |   261.628 |   238.099 |     8.9933 |
