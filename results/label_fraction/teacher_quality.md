# Teacher and weighting diagnostics by label fraction (severe MNAR, masks 180-199, means)

| Labels | Train labels | Train labels on 0-4 | Teacher accuracy | Teacher 0-4 recall | BBSE share of 0-4 | Weight ESS | Masks missing a train class |
|---|---|---|---|---|---|---|---|
| 1% | 482 | 25 | 73.0% | 51.6% | 0.484 | 91 | 0 |
| 5% | 2395 | 125 | 90.1% | 82.4% | 0.517 | 428 | 0 |
| 10% | 4806 | 242 | 93.5% | 88.5% | 0.508 | 873 | 0 |
| 20% | 9593 | 477 | 95.1% | 91.6% | 0.511 | 1730 | 0 |

True share of digits 0-4 in the MNIST training pool is about 0.51. ESS = (sum w)^2 / sum w^2 over training labels.
