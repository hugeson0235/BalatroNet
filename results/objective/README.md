# How much should PPO reward a win?

This CPU experiment tests how the training objective affects greedy play. All three runs start from the [same stage B checkpoint](initial.npz). They share the same simulator, move generator, hyperparameters and starting seeds. Only the `win_mix` setting changes. The runs use the [stage C code](https://github.com/hugeson0235/baRLatro/tree/175ba70d3e1dc6e5c95b7a86fe297a97336a888e). These extra training games are separate from the GPU policy's history.

The progress objective uses Jackdaw's shaped rewards and a bonus for clearing blinds. The win objective estimates the probability of finishing Ante 8. At a positive mix, the second critic learns this probability and the actor uses both normalized advantages. Its win weight ramps up over the first 64 updates. A value of 0 disables the extra loss and uses only the progress advantage.

## Development results

Every column in a row uses identical deals. Each row uses a new range of development seeds. The initial column replays the starting weights with the same stage C move generator. Each update includes 32,768 training decisions.

| Updates | Games | Initial | Mix 0 | Mix 0.55 | Mix 0.85 |
|---:|---:|---:|---:|---:|---:|
| 64 | 4,096 | 2,806 (68.5%) | 2,739 (66.9%) | 2,832 (69.1%) | 2,780 (67.9%) |
| 128 | 4,096 | 2,833 (69.2%) | 2,737 (66.8%) | 2,829 (69.1%) | 2,951 (72.0%) |
| 192 | 12,288 | 8,404 (68.4%) | 7,968 (64.8%) | 8,675 (70.6%) | 8,469 (68.9%) |

At update 192, the following table compares each mixed objective with the progress-only run on matched deals. The interval uses 1.96 standard errors of the per-game difference in wins.

| Mix | Additional wins | Wins lost | Gain in percentage points | 95% interval |
|---:|---:|---:|---:|---:|
| 0.55 | 1,818 | 1,111 | +5.75 | +4.90 to +6.61 |
| 0.85 | 1,923 | 1,422 | +4.08 | +3.16 to +5.00 |

The [per-game outcomes](wins.csv) record 1 for a win and 0 for a loss. No game hit the cap. The [trial settings and checksums](trial.json) identify the input and every policy evaluated. This is a single training seed per condition. The intervals capture variation across deals and cannot establish which mix would win across repeated training runs.

## Reproduce

Install the training version in a fresh Python environment, keeping this directory as the working directory. The recorded runs used the CPU builds of PyTorch and the native extension. The exact library versions are in the trial settings.

```sh
python -m pip install "git+https://github.com/hugeson0235/baRLatro.git@175ba70d3e1dc6e5c95b7a86fe297a97336a888e"
```

The following experiment trains three agents for 192 updates each. It can take hours on CPU. Use a new output directory for each attempt. Hardware and library differences may change the results.

```python
import json
from pathlib import Path

from barlatro.evaluate import evaluate
from barlatro.policy import load_policy
from barlatro.train import Settings, Trainer

trial = json.loads(Path("trial.json").read_text())
settings = trial["settings"]
params = {key: settings[key] for key in Settings.__dataclass_fields__ if key in settings}
for mix in trial["mixes"]:
    trainer = Trainer(Path(f"runs/mix-{mix}"), Settings(**params, win_mix=mix),
                      "cpu", init="initial.npz")
    for check in trial["checks"]:
        trainer.run(check["update"] - trainer.update_count, verbose=False)
        agent, _ = load_policy(trainer.out / "latest.npz")
        start = check["first_seed"]
        deals = list(range(start, start + check["episodes"]))
        scores = evaluate(agent, deals, threads=2, batch=256)
        print(mix, trainer.update_count, scores[:, 3].sum(), "wins")
```
