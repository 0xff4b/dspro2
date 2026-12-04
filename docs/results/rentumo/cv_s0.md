<!-- grouped 5-fold CV on 13,589 Comparis training objects, seed ensemble [42, 7, 2026]; gain = MAE(comparis) - MAE(variant), CHF -->
|             |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |
|:------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|
| comparis    | 321.147 | 14.5561 | 10.7843 |   nan      | nan      |  nan      |      nan      |      nan |
| pooled      | 320.719 | 14.4933 | 10.7969 |     0.428  |  -1.6394 |    2.4026 |        0.6602 |        1 |
| pooled+flag | 320.614 | 14.4861 | 10.7677 |     0.5334 |  -1.5115 |    2.5149 |        0.5857 |        1 |
