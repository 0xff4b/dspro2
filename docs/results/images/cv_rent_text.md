<!-- text model with S0 fallback, + s0+both block; grouped 5-fold CV, seeds [42, 7, 2026]; gain = MAE(text) - MAE(variant), CHF -->
|             |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |   gain_clean |   clean_ci_low |   clean_ci_high |
|:------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|-------------:|---------------:|----------------:|
| text        | 285.187 | 12.7956 |  9.5116 |   nan      | nan      |  nan      |      nan      | nan      |     nan      |       nan      |        nan      |
| text+photos | 272.282 | 12.231  |  9.1625 |    12.9046 |  10.2142 |   15.6856 |        0.0005 |   0.0005 |      13.4387 |        10.3481 |         16.5285 |
