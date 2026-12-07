<!-- CV MAE s0 vs s0+knn_buy; gain_pct > 0 = the neighbour level helps -->
| dimension            | segment           |     n |   MAE_ref |   MAE_new |   gain_pct |
|:---------------------|:------------------|------:|----------:|----------:|-----------:|
| price quartile       | Q1                |  3387 |   168.316 |   165.141 |     1.8866 |
| price quartile       | Q2                |  3366 |   187.214 |   182.444 |     2.5478 |
| price quartile       | Q3                |  3301 |   234.248 |   229.077 |     2.2075 |
| price quartile       | Q4                |  3334 |   636.019 |   627.907 |     1.2753 |
| language region      | de                |  7821 |   273.002 |   267.152 |     2.1431 |
| language region      | fr                |  4362 |   341.221 |   336.957 |     1.2497 |
| language region      | it                |  1205 |   390.397 |   384.951 |     1.3952 |
| municipality density | high              |  4457 |   348.291 |   343.604 |     1.3457 |
| municipality density | low               |  4480 |   295.142 |   287.144 |     2.7099 |
| municipality density | middle            |  4451 |   273.966 |   270.775 |     1.1646 |
| 10th rent neighbour  | 1 - 4 km          |  4812 |   282.004 |   274.797 |     2.5556 |
| 10th rent neighbour  | 250 m - 1 km      |  6155 |   308.959 |   307.043 |     0.62   |
| 10th rent neighbour  | < 250 m           |  1027 |   405.968 |   407.283 |    -0.3239 |
| 10th rent neighbour  | > 4 km            |  1394 |   300.157 |   281.646 |     6.1672 |
| photo link in CV     | clean             | 11395 |   315.299 |   309.523 |     1.8318 |
| photo link in CV     | linked            |  1993 |   251.459 |   248.895 |     1.0199 |
| coordinate           | postcode centroid |  1313 |   478.583 |   484.644 |    -1.2664 |
| coordinate           | precise           | 12075 |   287.007 |   280.474 |     2.2761 |
