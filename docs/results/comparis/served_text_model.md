<!-- session 20261207-125027, data comparis, run full; gain = MAE(reference) - MAE(text model), paired bootstrap on the test set -->
| reference      |   mae_reference |   mae_text_model |   gain |   ci_low |   ci_high |   rel_gain_pct |   p_bootstrap |   p_wilcoxon |
|:---------------|----------------:|-----------------:|-------:|---------:|----------:|---------------:|--------------:|-------------:|
| naive          |           391.6 |            256.8 | +134.8 |   +124.0 |    +146.2 |          +34.4 |        0.0005 |    6.12e-153 |
| dspro1_knn_oof |           298.2 |            256.8 |  +41.4 |    +33.3 |     +49.7 |          +13.9 |        0.0005 |    7.33e-34  |
| lgbm_te        |           287.0 |            256.8 |  +30.2 |    +22.9 |     +37.7 |          +10.5 |        0.0005 |    1.14e-24  |
| lgbm_te+s1     |           256.9 |            256.8 |   +0.1 |     -4.8 |      +4.8 |           +0.1 |        0.956  |    0.0853    |
