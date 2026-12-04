<!-- CV MAE te+p vs te+p+aer; gain_pct > 0 = aerial measurements help -->
| dimension               | segment   |     n |   MAE_ref |   MAE_new |   gain_pct |
|:------------------------|:----------|------:|----------:|----------:|-----------:|
| category                | apartment | 12040 |  187250   |  187250   |     0      |
| category                | house     |  5968 |  393677   |  394231   |    -0.1406 |
| aerial measurement      | no        | 14555 |  245032   |  245032   |     0      |
| aerial measurement      | yes       |  3453 |  300466   |  301423   |    -0.3184 |
| pool (houses with crop) | no crop   | 14555 |  245032   |  245032   |     0      |
| pool (houses with crop) | not seen  |  3320 |  300937   |  302112   |    -0.3906 |
| pool (houses with crop) | seen      |   133 |  288716   |  284214   |     1.5594 |
| price quartile          | Q1        |  4502 |   95767.2 |   95957.8 |    -0.199  |
| price quartile          | Q2        |  4519 |  122537   |  123158   |    -0.5067 |
| price quartile          | Q3        |  4502 |  185102   |  184101   |     0.5406 |
| price quartile          | Q4        |  4485 |  621122   |  622046   |    -0.1488 |
