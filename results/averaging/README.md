# Rebuild the stage E starting policy

Stage D trained a single policy on a Colab Tesla T4. Three snapshots from that trajectory performed better together. We averaged the model parameters once on CPU. At evaluation time the agent runs one network for each decision.

All four policies below played the same 4,096 development deals, starting at seed 23,240,000. The average won 112 more games than the best of the three inputs. We used these deals to select from ten candidates, so this table measures performance on the selection set. The [training history](../history.json) records all ten candidates, their hashes, scores and inputs.

| Stage D update | Decisions through that update | Wins | Win rate | Mean blinds |
|---|---:|---:|---:|---:|
| [512](d-512.npz) | 196,083,712 | 3,442 | 84.03% | 23.74 |
| [768](d-768.npz) | 204,472,320 | 3,504 | 85.55% | 24.03 |
| [1,408](d-1408.npz) | 225,443,840 | 3,518 | 85.89% | 24.07 |
| [Equal average](initial.npz) | 225,443,840 | 3,630 | 88.62% | 24.23 |

The three checkpoints share a training history. The average inherits the step count of the last input. When transferring into stage E, we added 32 score-history inputs with zero initial weights. The [starting policy](initial.npz) contains the resulting tensors. Its metadata identifies the CPU that saved update zero and the seed for the new training run. The three input files identify the T4 that learned the weights.

## Reproduce

From the project root run `python scripts/verify_results.py` to verify each input hash, recompute the weighted average and compare every tensor with the saved starting policy. This skips the games.

To replay the selection comparison, install the [stage E package](https://github.com/hugeson0235/baRLatro/tree/0e1583ff354f4538b8ae9ea23db62704635f6e65) in a fresh environment so the same move generator is used. Run the following commands from the project root that contains this directory. The output path for the average must be new.

```sh
python -m barlatro.average results/averaging/d-512.npz \
    results/averaging/d-768.npz results/averaging/d-1408.npz \
    --out runs/stage-e-average.npz
python -m barlatro.choose results/averaging/d-512.npz \
    results/averaging/d-768.npz results/averaging/d-1408.npz \
    runs/stage-e-average.npz --start 23240000 --episodes 4096 \
    --device cpu --threads 1 --score-win-weight 256 --out runs/average-results.json
```

The training snapshot for the [stage E release](https://github.com/hugeson0235/baRLatro/blob/0e1583ff354f4538b8ae9ea23db62704635f6e65/models/best-resume.npz) restores the 256 games at the start of the new stage. The first update uses a fresh Adam optimizer.
