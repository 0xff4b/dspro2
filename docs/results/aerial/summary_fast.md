<!-- fast run: CV MAE (CHF) and gain over the reference; positive = aerial images help -->
|                                   |     MAE |   gain_chf |   ci_low |   ci_high |   gain_clean | reference   |
|:----------------------------------|--------:|-----------:|---------:|----------:|-------------:|:------------|
| s0+near                           | 323.108 |     1.8986 |  -0.0749 |    3.9226 |       1.4599 | s0          |
| s0+wide                           | 323.991 |     1.0156 |  -0.8498 |    2.8384 |       0.0251 | s0          |
| s0+aerial                         | 322.502 |     2.5039 |   0.5382 |    4.6987 |       1.7736 | s0          |
| s0+photos+aerial                  | 293.832 |     0.2496 |  -1.3162 |    1.8912 |      -0.477  | s0+photos   |
| s0+aerial (unseen municipalities) | 402.615 |    -0.4698 |  -2.0343 |    1.114  |     nan      | s0          |
