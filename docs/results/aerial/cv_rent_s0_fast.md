<!-- grouped 3-fold CV on 13,589 rent training objects, seeds [42]; gain = MAE(s0) - MAE(variant), CHF; clean: validation rows without a training row at the same position -->
|           |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |   gain_clean |   clean_ci_low |   clean_ci_high |
|:----------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|-------------:|---------------:|----------------:|
| s0        | 325.006 | 14.8113 | 10.9713 |   nan      | nan      |  nan      |      nan      | nan      |     nan      |       nan      |        nan      |
| s0+near   | 323.108 | 14.7086 | 10.8315 |     1.8986 |  -0.0749 |    3.9226 |        0.0631 |   0.1262 |       1.4599 |        -0.6062 |          3.5724 |
| s0+wide   | 323.991 | 14.7416 | 10.9386 |     1.0156 |  -0.8498 |    2.8384 |        0.3621 |   0.3621 |       0.0251 |        -2.2466 |          1.8128 |
| s0+aerial | 322.502 | 14.6924 | 10.9738 |     2.5039 |   0.5382 |    4.6987 |        0.0266 |   0.0797 |       1.7736 |        -0.5344 |          3.6396 |
