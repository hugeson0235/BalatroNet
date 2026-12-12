# How the agent improved

Each release played the same 4,096 development deals in Jackdaw v1.3.0, starting at seed 21,000,000. The goal was to beat Ante 8 on Red Deck at White Stake. The links in the first column point to the exact code and weights used at each milestone.

| Release | Training decisions | Rules wins | Agent wins | Agent win rate | Blinds per game | Change in points (95% interval) |
|---|---:|---:|---:|---:|---:|---:|
| [A](https://github.com/hugeson0235/baRLatro/tree/29fb3718b2ac11a4d7acc2964615cef6090d0c64) | 7,340,032 | 5 | 883 | 21.56% | 19.36 | — |
| [B](https://github.com/hugeson0235/baRLatro/tree/73b85b05e506e61466005dff4a6653b42697d94f) | 53,477,376 | 9 | 2,122 | 51.81% | 22.57 | +30.25 (+28.62 to +31.87) |
| [C](https://github.com/hugeson0235/baRLatro/tree/241a5d3bf3c9bc446c04e22b3325249bf3f72462) | 147,849,216 | 45 | 3,170 | 77.39% | 23.74 | +25.59 (+23.99 to +27.18) |
| [D](https://github.com/hugeson0235/baRLatro/tree/6fcf029e23afe389e52fbeb76f2b21a0fb1f9041) | 196,083,712 | 101 | 3,474 | 84.81% | 23.91 | +7.42 (+6.06 to +8.78) |
| [E](https://github.com/hugeson0235/baRLatro/tree/0e1583ff354f4538b8ae9ea23db62704635f6e65) | 225,443,840 | 101 | 3,609 | 88.11% | 24.31 | +3.30 (+2.18 to +4.41) |

The [matched results](wins.csv) record wins as 1 and losses as 0 for each policy and its rules baseline. [Checksums](models.json) identify the released weights. Every game finished within the 2,000-decision limit.

For each deal, subtract the previous agent's result from the new agent's result. The change is the mean of these differences, expressed in percentage points. The interval extends 1.96 standard errors on each side. It measures uncertainty across the deals. We used these deals during development, so the rates can be optimistic.

A release can change the move generator, state features, optimization or training budget. Its rules baseline uses that same release's move generator. The changes between rows reflect all these differences. For controlled tests of individual training choices, see the [win objective](../objective) and [paired actions](../paired).

## Reproduce a row

Open the linked revision, install it in a fresh environment and run the following command from its project root. The first release originally evaluated 2,048 deals. We reran it on the full set and matched the original result of 424 wins on those deals.

```sh
python -m barlatro.evaluate --model models/best.npz --start 21000000 \
    --episodes 4096 --device cpu --threads 1 --out runs/comparison
```
