<!-- text model with S0 fallback; grouped 5-fold CV, seed ensemble [42, 7, 2026]; gain = MAE(comparis) - MAE(variant), CHF -->
|             |     MAE |    MAPE |   MdAPE |   gain_chf |   ci_low |   ci_high |   p_bootstrap |   p_holm |
|:------------|--------:|--------:|--------:|-----------:|---------:|----------:|--------------:|---------:|
| comparis    | 285.187 | 12.7956 |  9.5116 |     nan    | nan      |  nan      |       nan     |  nan     |
| pooled+flag | 283.177 | 12.7422 |  9.4788 |       2.01 |   0.4155 |    3.6435 |         0.015 |    0.015 |
