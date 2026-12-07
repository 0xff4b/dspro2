| key   | protocol                                |   training rows |   cv_mae |   test_mae |   test_minus_cv |   optimism_vs_D |
|:------|:----------------------------------------|----------------:|---------:|-----------:|----------------:|----------------:|
| A     | DSPRO1: listings, LOO kNN, random folds |           15323 |    285.7 |      300.0 |            14.3 |            30.2 |
| B     | listings, LOO kNN, grouped folds        |           15323 |    310.8 |      300.0 |           -10.8 |             5.1 |
| C     | objects, LOO kNN, grouped folds         |           13254 |    310.3 |      294.5 |           -15.9 |             0.1 |
| D     | objects, OOF kNN, grouped folds         |           13254 |    314.1 |      298.2 |           -15.9 |             0.0 |
