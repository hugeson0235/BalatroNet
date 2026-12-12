# Jackdaw reference run

We trained Jackdaw's MaskablePPO example for 1,048,576 steps on CPU. We evaluated the final model, the hand-written smart agent and random legal play on the same 1,000 Red Deck, White Stake deals. No game hit the 2,000-decision cap.

| Agent | Blinds beaten per game | Wins |
|---|---:|---:|
| Random legal action | 0.005 | 0 |
| MaskablePPO with sampling | 1.857 | 0 |
| MaskablePPO with greedy actions | 2.308 | 0 |
| Jackdaw smart agent | 5.379 | 0 |

The [run data](jackdaw.json) includes both training and evaluation settings. The [learning curve](jackdaw-learning.csv) shows the example's periodic validation on 64 different seeds. This is a short reference run. Training budgets, input features, action selection and reward shaping differ from baRLatro. A comparison with the untrained baRLatro rules on the same seeds measures the contribution of the learned policy more directly.

## Reproduce

Run these commands in a checkout of [Jackdaw v1.3.0](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975) with Rust and uv installed. The examples depend on the optional training group.

```sh
uv sync --frozen --dev --group train
uv run --no-sync python examples/train_maskable_ppo.py \
  --timesteps 1048576 --seed 42 --n-envs 32 --n-steps 256 --threads 3 --env-threads 1 \
  --batch-size 2048 --n-epochs 4 --eval-freq 131072 --eval-episodes 64 \
  --checkpoint-freq 524288 --run-dir runs --run-name seed42
uv run --no-sync python examples/evaluate_agents.py \
  --model runs/seed42/final_model.zip --episodes 1000 --seed 42 --threads 2 \
  --out runs/seed42/eval_results.json
```

The upstream project also reports a separate [30 million step experiment](https://github.com/TylerFlar/jackdaw-balatro/blob/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975/examples/README.md) with older simulator versions.
