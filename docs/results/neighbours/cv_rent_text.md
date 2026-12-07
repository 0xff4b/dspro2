<!-- text model with S0 fallback, + s0+knn_buy blocks; grouped 5-fold CV, seeds [42, 7, 2026]; gain = MAE(text) - MAE(variant), CHF -->
|          |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |   gain_clean |   clean_ci_low |   clean_ci_high |
|:---------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|-------------:|---------------:|----------------:|
| text     | 266.782 | 12.6711 |  9.5548 |     nan    | nan      |  nan      |      nan      | nan      |     nan      |       nan      |        nan      |
| text+knn | 261.262 | 12.3976 |  9.2197 |       5.52 |   3.8151 |    7.2271 |        0.0005 |   0.0005 |       6.2999 |         4.3719 |          8.2222 |
