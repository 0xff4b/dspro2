<!-- session 20261207-125027, data comparis, run full, population apartments; R2 CI: bootstrap (2000 draws) of the test R2, delta: paired bootstrap vs the RQ2 winner -->
| model               | label                                   |   cv_mae |   test_mae |   test_rmse |   test_r2 |   r2_ci_low |   r2_ci_high |   d_r2_vs_s0 |   d_r2_ci_low |   d_r2_ci_high |   p_r2 |
|:--------------------|:----------------------------------------|---------:|-----------:|------------:|----------:|------------:|-------------:|-------------:|--------------:|---------------:|-------:|
| lgbm_te             | S0: tabular + geo (RQ2 winner)          |    302.4 |      287.0 |       525.0 |     0.799 |       0.763 |        0.830 |       +0.000 |        +0.000 |         +0.000 | 1      |
| lgbm_te+portal      | S0 + portal fields                      |    290.7 |      255.6 |       472.5 |     0.837 |       0.790 |        0.874 |       +0.038 |        +0.008 |         +0.066 | 0.0065 |
| lgbm_te+w2          | S0 + level weights (rent^2)             |    320.2 |      302.5 |       527.0 |     0.797 |       0.761 |        0.829 |       -0.002 |        -0.019 |         +0.014 | 0.557  |
| lgbm_te+blend       | geometric blend of S0, portal, weighted |    297.5 |      268.2 |       481.1 |     0.831 |       0.793 |        0.860 |       +0.032 |        +0.021 |         +0.043 | 0.0005 |
| lgbm_te+mean        | S0 × log-normal mean factor             |    304.4 |      289.8 |       523.7 |     0.800 |       0.764 |        0.831 |       +0.001 |        -0.001 |         +0.003 | 0.148  |
| lgbm_te+text        | text model (served rule)                |    269.2 |      256.8 |       478.8 |     0.833 |       0.788 |        0.866 |       +0.034 |        +0.016 |         +0.053 | 0.001  |
| lgbm_te+text+photos | text model + photos                     |    257.0 |      246.5 |       462.3 |     0.844 |       0.788 |        0.885 |       +0.045 |        +0.003 |         +0.079 | 0.017  |
