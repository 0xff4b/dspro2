<!-- grouped 5-fold CV on 14,006 Comparis training objects, seed ensemble [42, 7, 2026]; gain = MAE(comparis) - MAE(variant), CHF -->
|             |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |
|:------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|
| comparis    | 325.88  | 14.8101 | 11.0102 |   nan      | nan      |  nan      |      nan      |  nan     |
| pooled      | 322.214 | 14.5832 | 10.8359 |     3.6659 |   1.5239 |    5.6836 |        0.001  |    0.001 |
| pooled+flag | 321.617 | 14.5524 | 10.8781 |     4.2629 |   2.2    |    6.3294 |        0.0005 |    0.001 |
