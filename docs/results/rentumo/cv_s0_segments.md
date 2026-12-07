<!-- CV MAE per segment; gain_pct > 0 = pooled is better -->
| variant     | dimension       | segment   |    n |   MAE_ref |   MAE_new |   gain_pct |
|:------------|:----------------|:----------|-----:|----------:|----------:|-----------:|
| pooled      | muni bucket     | 5-20      | 4538 |   306.461 |   303.281 |     1.0376 |
| pooled      | muni bucket     | <5        | 1857 |   325.609 |   318.078 |     2.3131 |
| pooled      | muni bucket     | >20       | 7611 |   337.525 |   334.512 |     0.8926 |
| pooled      | language region | de        | 8134 |   286.591 |   283.243 |     1.1685 |
| pooled      | language region | fr        | 4570 |   370.129 |   367.005 |     0.8438 |
| pooled      | language region | it        | 1302 |   416.018 |   408.465 |     1.8154 |
| pooled+flag | muni bucket     | 5-20      | 4538 |   306.461 |   302.373 |     1.3341 |
| pooled+flag | muni bucket     | <5        | 1857 |   325.609 |   317.022 |     2.6373 |
| pooled+flag | muni bucket     | >20       | 7611 |   337.525 |   334.213 |     0.9812 |
| pooled+flag | language region | de        | 8134 |   286.591 |   282.843 |     1.308  |
| pooled+flag | language region | fr        | 4570 |   370.129 |   365.99  |     1.1183 |
| pooled+flag | language region | it        | 1302 |   416.018 |   408.108 |     1.9014 |
