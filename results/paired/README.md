# Does a second action help PPO?

Each training run starts with the [same stage C checkpoint](initial.npz), after 160,432,128 decisions. The agent chooses a legal move by sampling from its policy. With a positive `paired_mix`, it independently draws a second move from that same distribution. It commits to the first move before observing either outcome. Only the first move changes the game.

When the samples differ, a temporary copy of Jackdaw takes the second move. The critic estimates the probability of winning after each move. For a finished game we use the actual outcome. Subtracting the second estimate from the first gives an extra training signal. Repeated samples give zero. The actor blends this normalized difference into the win advantage. A mix of 0.18 gives the difference an 18% weight. All three runs use `win_mix=0.9` and keep the same two critic targets. During evaluation the agent plays its highest ranked move and never tries a second move.

## Results

The 0.18 mix led early. By update 256 it had 12 fewer wins than the control over 8,192 games, a difference consistent with chance across these deals. The 0.45 mix finished 523 wins behind the control. These runs tested the original one-sided update. They do not evaluate the later `--symmetric` option.

Every column in a row uses the same development deals. Each row uses new seeds. We replay the initial weights with the same move generator as the three training runs. All evaluation games finished within the 2,000-decision limit.

| Updates | Games | Initial | No second move | Mix 0.18 | Mix 0.45 |
|---:|---:|---:|---:|---:|---:|
| 64 | 4,096 | 3,229 (78.8%) | 3,202 (78.2%) | 3,364 (82.1%) | 3,291 (80.3%) |
| 128 | 4,096 | 3,326 (81.2%) | 3,318 (81.0%) | 3,376 (82.4%) | 3,220 (78.6%) |
| 192 | 4,096 | 3,318 (81.0%) | 3,353 (81.9%) | 3,342 (81.6%) | 3,170 (77.4%) |
| 256 | 8,192 | 6,573 (80.2%) | 6,815 (83.2%) | 6,803 (83.0%) | 6,292 (76.8%) |

The following table compares each paired run with the control at update 256. The change in win rate is the mean difference in the [per-deal outcomes](wins.csv). The 95% intervals extend 1.96 standard errors on either side. They measure variation across deals. We used one training seed (1,176,042) for each setting. We cannot infer variation across independent training runs from these intervals.

| Mix | New wins | Wins lost | Change in points | 95% interval |
|---:|---:|---:|---:|---:|
| 0.18 | 703 | 715 | -0.15 | -1.05 to +0.75 |
| 0.45 | 617 | 1,140 | -6.38 | -7.38 to -5.39 |

## Training cost

The runs have the same budget of primary decisions. Evaluating extra moves costs additional simulator work. We count this separately and exclude these experiments from the main training totals.

| Mix | Decisions | Extra moves | Training games | Truncated |
|---:|---:|---:|---:|---:|
| 0.00 | 8,388,608 | 0 | 37,888 | 1 |
| 0.18 | 8,388,608 | 2,067,963 | 37,041 | 0 |
| 0.45 | 8,388,608 | 1,795,452 | 37,062 | 0 |

The control run hit an unfinished game with no legal moves after 190 updates. We restored its checkpoint from update 128, including the active games, optimizer and random state. The repeated updates through 190 matched the original logged metrics, excluding timings. The updated simulator wrapper counts the stalled game as a truncation and continues with a new deal. The other runs used the original paired training implementation. None of their recorded updates encountered this failure.

## Reproduce

The [trial settings](trial.json) include the exact checkpoint hashes, software versions and seed ranges. Use a fresh environment for the linked revision and run the code below from this directory. It uses the same paired algorithm and includes the empty action table fix for all three runs. Training can take hours on CPU. Library and hardware differences can change the results.

```sh
python -m pip install "git+https://github.com/hugeson0235/baRLatro.git@2fa09aa0dd604673d3531d880c5b381275bc326a"
```

```python
import json
from pathlib import Path
from barlatro.evaluate import evaluate
from barlatro.policy import load_policy
from barlatro.train import Settings, Trainer

trial = json.loads(Path("trial.json").read_text())
config = trial["settings"]
params = {key: config[key] for key in Settings.__dataclass_fields__ if key in config}
for mix in trial["mixes"]:
    trainer = Trainer(Path(f"runs/pair-{mix}"), Settings(**params, paired_mix=mix),
                      "cpu", init="initial.npz")
    for check in trial["checks"]:
        trainer.run(check["update"] - trainer.update_count, verbose=False)
        agent, _ = load_policy(trainer.out / "latest.npz")
        start = check["first_seed"]
        deals = list(range(start, start + check["episodes"]))
        rows = evaluate(agent, deals, threads=1, batch=256)
        print(mix, trainer.update_count, rows[:, 3].sum(), "wins")
```
