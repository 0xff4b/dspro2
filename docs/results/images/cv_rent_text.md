<!-- text model with S0 fallback, + s0+both block; grouped 5-fold CV, seeds [42, 7, 2026]; gain = MAE(text) - MAE(variant), CHF -->
|             |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |   gain_clean |   clean_ci_low |   clean_ci_high |
|:------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|-------------:|---------------:|----------------:|
| text        | 285.679 | 12.8366 |  9.5415 |   nan      | nan      |  nan      |      nan      | nan      |     nan      |       nan      |        nan      |
| text+photos | 273.978 | 12.3286 |  9.3    |    11.7013 |   9.2394 |   14.2459 |        0.0005 |   0.0005 |      12.5785 |         9.9802 |         15.4424 |
