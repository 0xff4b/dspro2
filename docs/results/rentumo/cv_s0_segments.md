<!-- CV MAE per segment; gain_pct > 0 = pooled is better -->
| variant     | dimension       | segment   |    n |   MAE_ref |   MAE_new |   gain_pct |
|:------------|:----------------|:----------|-----:|----------:|----------:|-----------:|
| pooled      | muni bucket     | 5-20      | 4469 |   298.456 |   297.762 |     0.2324 |
| pooled      | muni bucket     | <5        | 1837 |   316.546 |   317.836 |    -0.4076 |
| pooled      | muni bucket     | >20       | 7283 |   336.232 |   335.534 |     0.2077 |
| pooled      | language region | de        | 7957 |   284.305 |   285.537 |    -0.4332 |
| pooled      | language region | fr        | 4366 |   360.435 |   358.567 |     0.5185 |
| pooled      | language region | it        | 1266 |   417.217 |   411.326 |     1.4119 |
| pooled+flag | muni bucket     | 5-20      | 4469 |   298.456 |   297.435 |     0.342  |
| pooled+flag | muni bucket     | <5        | 1837 |   316.546 |   317.078 |    -0.1682 |
| pooled+flag | muni bucket     | >20       | 7283 |   336.232 |   335.729 |     0.1497 |
| pooled+flag | language region | de        | 7957 |   284.305 |   285.638 |    -0.4687 |
| pooled+flag | language region | fr        | 4366 |   360.435 |   358.37  |     0.5729 |
| pooled+flag | language region | it        | 1266 |   417.217 |   410.237 |     1.673  |
