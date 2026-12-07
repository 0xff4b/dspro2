<!-- text model with S0 fallback; grouped 5-fold CV, seed ensemble [42, 7, 2026]; gain = MAE(comparis) - MAE(variant), CHF -->
|             |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |
|:------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|
| comparis    | 285.679 | 12.8366 |  9.5415 |   nan      | nan      |   nan     |       nan     |  nan     |
| pooled+flag | 282.185 | 12.6866 |  9.4596 |     3.4937 |   1.9315 |     5.141 |         0.001 |    0.001 |
