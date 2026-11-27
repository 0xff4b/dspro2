<!-- session 20261127-224500, data comparis, run full; one run per stage chosen by cv_mae; CI: bootstrap (2000 draws); p_vs_prev unadjusted (Holm-adjusted RQ1 tests: section 17) -->
| stage       | run_name       |   cv_mae |   test_mae |   test_rmse |   test_mape |   test_r2 |   test_mae_lt5 |   runs_in_stage |   mae_ci_low |   mae_ci_high |   gain_vs_prev |   p_vs_prev |
|:------------|:---------------|---------:|-----------:|------------:|------------:|----------:|---------------:|----------------:|-------------:|--------------:|---------------:|------------:|
| baseline    | naive          |      442 |        425 |         755 |        20.5 |     0.690 |            502 |               1 |          407 |           443 |            –   |      –      |
| dspro1      | dspro1_knn_oof |      337 |        336 |         678 |        15.2 |     0.750 |            356 |               1 |          318 |           354 |          +89.5 |      0.0005 |
| tabular     | lgbm_tab       |      367 |        359 |         696 |        16.3 |     0.736 |            445 |               1 |          342 |           376 |          -23.2 |      0.0005 |
| tabular+geo | lgbm_te        |      321 |        320 |         647 |        14.5 |     0.772 |            348 |               1 |          304 |           337 |          +39.0 |      0.0005 |
| text        | lgbm_te+s1     |      290 |        282 |         590 |        12.8 |     0.811 |            319 |               2 |          267 |           298 |          +37.8 |      0.0005 |
| attributes  | lgbm_te+s3     |      290 |        283 |         581 |        12.9 |     0.817 |            326 |               1 |          269 |           298 |           -0.9 |      0.575  |
| fused       | fused_nn       |      336 |        338 |         662 |        15.0 |     0.762 |            370 |               1 |          322 |           355 |          -55.4 |      0.0005 |
| portal      | lgbm_te+portal |      287 |        280 |         581 |        12.7 |     0.816 |            315 |               1 |          266 |           296 |          +58.4 |      0.0005 |
