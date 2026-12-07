<!-- purchase prices, grouped 5-fold CV on 18,008 objects, seeds [42, 7, 2026], blocks of s0+knn_buy; gain vs te (first block) and vs te+t (second block), CHF -->
|          |    MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |   gain_clean |   clean_ci_low |   clean_ci_high |
|:---------|-------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|-------------:|---------------:|----------------:|
| te       | 258533 | 18.0646 | 12.7405 |     nan    |   nan    |    nan    |      nan      | nan      |       nan    |        nan     |          nan    |
| te+knn   | 255980 | 17.8589 | 12.6522 |    2552.51 |  1048.99 |   3908.73 |        0.001  |   0.001  |      2528.63 |        354.504 |         4703.8  |
| te+t     | 250504 | 16.9793 | 11.9455 |     nan    |   nan    |    nan    |      nan      | nan      |       nan    |        nan     |          nan    |
| te+t+knn | 245547 | 16.6982 | 11.8228 |    4956.94 |  3385.71 |   6519.27 |        0.0005 |   0.0005 |      6253.84 |       3963.26  |         8580.67 |
