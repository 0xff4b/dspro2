<!-- grouped 3-fold CV, seeds [42]; gain = MAE(s0+photos) - MAE(s0+photos+aerial), CHF; clean as in cv_rent_s0 -->
|                  |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |   gain_clean |   clean_ci_low |   clean_ci_high |
|:-----------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|-------------:|---------------:|----------------:|
| s0+photos        | 294.081 | 13.2608 |  9.97   |   nan      | nan      |  nan      |      nan      | nan      |      nan     |       nan      |        nan      |
| s0+photos+aerial | 293.832 | 13.2725 |  9.8837 |     0.2496 |  -1.3162 |    1.8912 |        0.7409 |   0.7409 |       -0.477 |        -2.0465 |          1.1537 |
