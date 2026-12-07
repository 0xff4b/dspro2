<!-- grouped 5-fold CV on 13,388 rent training objects (apartments), seed ensemble [42, 7, 2026]; gain = MAE(s0) - MAE(variant), CHF; clean: 11,395 validation rows without a photo link to their training rows -->
|                 |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |   gain_clean |   clean_ci_low |   clean_ci_high |
|:----------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|-------------:|---------------:|----------------:|
| s0              | 305.795 | 14.6248 | 10.8208 |   nan      | nan      |  nan      |      nan      | nan      |     nan      |       nan      |        nan      |
| s0+knn_rent     | 305.24  | 14.5417 | 10.7569 |     0.5556 |  -1.365  |    2.5068 |        0.5667 |   0.5667 |       1.4492 |        -0.6928 |          3.6939 |
| s0+knn_buy      | 300.498 | 14.3335 | 10.6142 |     5.2975 |   3.3503 |    7.3207 |        0.0005 |   0.002  |       5.7755 |         3.5521 |          8.1023 |
| s0+knn_both     | 301.191 | 14.3446 | 10.6508 |     4.6045 |   2.4339 |    6.9291 |        0.0005 |   0.002  |       5.2583 |         2.7278 |          7.8641 |
| s0+knn_both_raw | 301.259 | 14.3507 | 10.6471 |     4.5361 |   2.3442 |    6.8156 |        0.0005 |   0.002  |       5.191  |         2.5905 |          7.8723 |
