| key   | protocol                                |   training rows |   cv_mae |   test_mae |   test_minus_cv |   optimism_vs_D |
|:------|:----------------------------------------|----------------:|---------:|-----------:|----------------:|----------------:|
| A     | DSPRO1: listings, LOO kNN, random folds |           15663 |    309.4 |      331.7 |            22.2 |            23.2 |
| B     | listings, LOO kNN, grouped folds        |           15663 |    335.3 |      331.7 |            -3.7 |            -2.7 |
| C     | objects, LOO kNN, grouped folds         |           13589 |    333.4 |      330.4 |            -3.0 |            -2.1 |
| D     | objects, OOF kNN, grouped folds         |           13589 |    336.6 |      335.6 |            -1.0 |             0.0 |
