<!-- buy, training split, grouped 5-fold CV, seeds (42, 7, 2026), run full -->
| variant                | segment   | value     |     n |   MAE_ref |   MAE_new |   gain_pct |
|:-----------------------|:----------|:----------|------:|----------:|----------:|-----------:|
| +municipal 2018        | category  | apartment | 12040 |    186880 |    185774 |     0.5916 |
| +municipal 2018        | category  | house     |  5968 |    403086 |    401901 |     0.2941 |
| +municipal 2018        | bucket    | 5-20      |  6941 |    227820 |    225667 |     0.9448 |
| +municipal 2018        | bucket    | <5        |  1868 |    260420 |    257789 |     1.0103 |
| +municipal 2018        | bucket    | >20       |  9199 |    281323 |    281266 |     0.0205 |
| +canton 2026           | category  | apartment | 12040 |    186880 |    186374 |     0.2711 |
| +canton 2026           | category  | house     |  5968 |    403086 |    401879 |     0.2994 |
| +canton 2026           | bucket    | 5-20      |  6941 |    227820 |    226812 |     0.4422 |
| +canton 2026           | bucket    | <5        |  1868 |    260420 |    259624 |     0.3056 |
| +canton 2026           | bucket    | >20       |  9199 |    281323 |    280799 |     0.1863 |
| +municipal 2026        | category  | apartment | 12040 |    186880 |    185261 |     0.8666 |
| +municipal 2026        | category  | house     |  5968 |    403086 |    402025 |     0.2633 |
| +municipal 2026        | bucket    | 5-20      |  6941 |    227820 |    224896 |     1.2832 |
| +municipal 2026        | bucket    | <5        |  1868 |    260420 |    257645 |     1.0653 |
| +municipal 2026        | bucket    | >20       |  9199 |    281323 |    281285 |     0.0138 |
| +canton+municipal 2026 | category  | apartment | 12040 |    186880 |    185781 |     0.5882 |
| +canton+municipal 2026 | category  | house     |  5968 |    403086 |    402011 |     0.2667 |
| +canton+municipal 2026 | bucket    | 5-20      |  6941 |    227820 |    225569 |     0.9877 |
| +canton+municipal 2026 | bucket    | <5        |  1868 |    260420 |    257343 |     1.1816 |
| +canton+municipal 2026 | bucket    | >20       |  9199 |    281323 |    281510 |    -0.0663 |
