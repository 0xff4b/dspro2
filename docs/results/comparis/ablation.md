<!-- session 20261207-125027, data comparis, run full; one run per stage chosen by cv_mae; CI: bootstrap (2000 draws); p_vs_prev unadjusted (Holm-adjusted RQ1 tests: section 17) -->
| stage              | run_name       |   cv_mae |   test_mae |   test_rmse |   test_mape |   test_r2 |   test_mae_lt5 |   runs_in_stage |   mae_ci_low |   mae_ci_high |   gain_vs_prev |   p_vs_prev |
|:-------------------|:---------------|---------:|-----------:|------------:|------------:|----------:|---------------:|----------------:|-------------:|--------------:|---------------:|------------:|
| baseline           | naive          |      416 |        392 |         663 |        20.1 |     0.679 |            418 |               1 |          376 |           407 |            –   |      –      |
| dspro1             | dspro1_knn_oof |      314 |        298 |         543 |        14.6 |     0.785 |            268 |               1 |          284 |           312 |          +93.4 |      0.0005 |
| tabular            | lgbm_tab       |      344 |        326 |         586 |        16.0 |     0.749 |            341 |               1 |          311 |           341 |          -28.1 |      0.0005 |
| tabular+geo        | lgbm_te        |      302 |        287 |         525 |        14.2 |     0.799 |            267 |               1 |          274 |           300 |          +39.2 |      0.0005 |
| tabular+geo+portal | lgbm_te+portal |      291 |        275 |         508 |        13.6 |     0.812 |            262 |               1 |          244 |           268 |          +31.4 |      0.0005 |
| text               | lgbm_te+s1     |      270 |        257 |         475 |        12.7 |     0.835 |            247 |               2 |          245 |           269 |           -1.3 |      0.389  |
| attributes         | lgbm_te+s3     |      271 |        258 |         476 |        12.7 |     0.834 |            244 |               1 |          246 |           270 |           -0.9 |      0.514  |
| fused              | fused_nn       |      314 |        297 |         548 |        14.5 |     0.781 |            298 |               1 |          283 |           311 |          -39.6 |      0.0005 |
| portal             | lgbm_te+portal |      269 |        256 |         473 |        12.6 |     0.837 |            247 |               1 |          244 |           268 |          +41.8 |      0.0005 |
| served             | lgbm_te+text   |      269 |        257 |         479 |        12.5 |     0.833 |            244 |               1 |          244 |           269 |           -1.2 |      0.653  |
