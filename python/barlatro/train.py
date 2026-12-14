"""Clipped on-policy learning for all 15 decks and eight stakes."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import _native as n
from .curriculum import OBJECTIVE, UPDATES, distribution, planned_stakes, progress
from .games import schedule
from .policy import MODELS, act, make_policy, state_input
from .rewards import credited_ante, total
from .sample import groups, rows


@dataclass(frozen=True)
class Settings:
    size: str = "small"
    reward: str = OBJECTIVE
    curriculum_updates: int = UPDATES
    seed: int = 1600042
    envs: int = 240
    horizon: int = 128
    epochs: int = 4
    minibatch: int = 7680
    learning_rate: float = 0.0005
    clip: float = 0.2
    gae_lambda: float = 0.95
    discount: float = 0.99
    target_kl: float = 0.012
    entropy: float = 0.002
    value_weight: float = 0.5
    threads: int = 3

    def __post_init__(self):
        if self.size not in MODELS:
            raise ValueError(f"Expected one of {MODELS}")
        if self.reward != OBJECTIVE:
            raise ValueError(f"Only the {OBJECTIVE} reward is supported")
        if self.envs <= 0 or self.envs % 15:
            raise ValueError("Use a positive multiple of 15 lanes for equal deck coverage")
        if self.curriculum_updates < 2:
            raise ValueError("The curriculum needs at least two updates")
        if (
            min(self.minibatch, self.threads, self.epochs, self.horizon) <= 0
            or (self.envs * self.horizon) % self.minibatch
        ):
            raise ValueError("Use whole minibatches and positive counts")
        if not (
            0 <= self.gae_lambda <= 1
            and 0 < self.discount <= 1
            and self.learning_rate > 0
            and 0 < self.clip < 1
            and self.target_kl > 0
        ):
            raise ValueError("Invalid optimization parameters")


def reward_events(metadata):
    """Pay first Blind clears and the first victory on the transition that earned them."""
    return total(metadata[..., n.CREDITED_BLIND], metadata[..., n.FIRST_WIN])


def advantages(reward, done, value, lam, discount=1.0):
    """Generalized advantage estimation. Only true episode boundaries block credit and bootstrap."""
    a = np.empty_like(reward)
    tail = 0.0
    for i in range(len(a) - 1, -1, -1):
        tail = reward[i] - value[i] + (1.0 - done[i]) * discount * (value[i + 1] + lam * tail)
        a[i] = tail
    return a


class Trainer:
    def __init__(self, cfg, out, device):
        self.cfg = cfg
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.net = make_policy(cfg.size).to(self.device)
        self.net.reward = cfg.reward
        self.lr = cfg.learning_rate
        self.optim = torch.optim.Adam(
            self.net.parameters(), lr=self.lr, eps=1e-5, fused=self.device.type == "cuda"
        )
        self.updates = 0
        self.sim = self._simulator()
        self.frame = rows(self.sim.observe())

    def _simulator(self, episodes=None, games=None):
        if games is None:
            games = schedule(self.cfg.envs, stake=1)
        if len(games) != self.cfg.envs or any(d != 1 + i % 15 for i, (d, _) in enumerate(games)):
            raise ValueError("Expected fixed deck assignments in training lanes")
        c = self.cfg
        return n.Batch(
            list(range(c.seed, c.seed + c.envs)),
            games,
            threads=c.threads,
            episodes=episodes,
            tokenized=self.net.tokenized,
        )

    @property
    def steps(self):
        return self.updates * self.cfg.horizon * self.cfg.envs

    @classmethod
    def resume(cls, path, out, device, threads=None):
        from .checkpoint import resume

        return resume(cls, path, out, device, threads)

    def save(self):
        from .checkpoint import save

        save(self)

    def record(self, event, **extra):
        msg = dict(event=event, update=self.updates, steps=self.steps, **extra)
        with (self.out / "events.jsonl").open("a") as f:
            f.write(json.dumps(msg, allow_nan=False, separators=(",", ":")) + "\n")
        return msg

    @torch.inference_mode()
    def collect(self):
        c = self.cfg
        self.net.eval()
        p = progress(self.updates, c.curriculum_updates)
        plan = planned_stakes(c.envs, p, self.updates)
        self.sim.next_stakes(plan)
        samples = []
        transitions = []
        for _ in range(c.horizon):
            s = act(self.net, self.sim, self.frame, self.rng.random((2, c.envs)))
            samples.append(s)
            self.frame = rows(self.sim.step(s.choices.tolist()))
            transitions.append(self.frame[:, : n.META])
        metadata = np.stack(transitions)
        last = state_input(self.net, self.sim, self.frame)
        final = self.net.encode(torch.as_tensor(last, device=self.device))[2]
        values = np.stack([s.values for s in samples] + [final.cpu().numpy()])
        reward = reward_events(metadata)
        adv = advantages(reward, metadata[:, :, 1], values, c.gae_lambda, c.discount)
        targets = (adv + values[:-1]).ravel()
        normalized = (adv.ravel() - adv.mean()) / (adv.std() + 1e-6)
        stats = metadata.reshape(-1, n.META)
        done = stats[stats[:, 1] > 0]

        def cat(k):
            return np.concatenate([getattr(s, k) for s in samples])

        counts = cat("counts")
        kinds = cat("kinds")
        info = {
            "episodes": len(done),
            "wins": int(done[:, 4].sum()),
            "win_events": int(stats[:, n.FIRST_WIN].sum()),
            "credited_blinds": int(stats[:, n.CREDITED_BLIND].sum()),
            "credited_antes": int(credited_ante(stats).sum()),
            "curriculum_progress": p,
            "stake_weights": list(distribution(p)),
            "planned_slots": np.bincount(plan, minlength=9)[1:].tolist(),
            "stake_decisions": np.bincount(stats[:, n.STAKE].astype(int), minlength=9)[1:].tolist(),
            "blinds": int(stats[:, 12].sum()),
            "bosses": int(stats[:, 13].sum()),
            "unique_blinds": int(stats[:, n.FIRST_BLIND].sum()),
            "unique_antes": int(stats[:, n.FIRST_ANTE].sum()),
            "mean_unique_blinds": float(done[:, 10].mean()) if len(done) else None,
            "mean_unique_antes": float(done[:, 11].mean()) if len(done) else None,
            "truncated": int(stats[:, 6].sum()),
            "mean_blinds": float(done[:, 2].mean()) if len(done) else None,
            "mean_ante": float(done[:, 3].mean()) if len(done) else None,
            "best_ante": int(stats[:, 3].max()),
            "max_unique_blinds": int(stats[:, 10].max()),
            "max_unique_antes": int(stats[:, 11].max()),
            "mean_steps": float(done[:, 5].mean()) if len(done) else None,
            "targets": float(counts.mean()),
            "actions": np.bincount(kinds, minlength=n.KINDS).tolist(),
            "reward": round(float(reward.sum(dtype=np.float64)), 2),
            "adv_std": float(adv.std()),
        }
        arrays = np.stack((cat("logp"), normalized, targets), axis=1)
        # Keep raw player observations. PPO recomputes the encoder on every
        # pass, so gradients flow through the tokens used to score targets.
        if self.net.tokenized:
            width = max(s.state.shape[1] for s in samples)
            padded = np.zeros((c.horizon, c.envs, width), dtype=np.float32)
            for dst, sample in zip(padded, samples, strict=True):
                dst[:, : sample.state.shape[1]] = sample.state
            states = padded.reshape(-1, width)
        else:
            states = cat("state")
        return (
            states,
            kinds,
            cat("features"),
            counts,
            cat("choices"),
            arrays,
        ), info

    def learn(self, states, kinds, features, counts, choices, arrays):
        self.net.train()
        c = self.cfg

        def tensor(x):
            return torch.as_tensor(x, device=self.device)

        states, kinds, arrays = map(tensor, (states, kinds, arrays))
        # Packed CPU groups share the same immutable input across epochs.
        packed = self.net.use_cpu_kernel and not torch.is_autocast_enabled("cpu")
        if packed:
            table = n.TargetTable(features.tobytes(), counts.tolist(), choices.tolist())
        else:
            features = tensor(features)
            starts = np.cumsum(counts) - counts
        rows = len(counts)
        # Name the KL column so logging changes cannot silently alter early stopping.
        keys = ("pg", "value", "entropy", "kl", "clipped", "gradient")
        kl_column = keys.index("kl")
        metrics = []
        for _ in range(c.epochs):
            order = self.rng.permutation(rows).reshape(-1, c.minibatch)
            for ix in order:
                idx = tensor(ix)
                if packed:
                    inputs = {"packed": (table, ix)}
                else:
                    local, owner = groups(counts[ix])
                    select = np.arange(len(owner)) + (starts[ix] - local)[owner]
                    inputs = {
                        "features": features.index_select(0, tensor(select)),
                        "owner": tensor(owner),
                        "picks": tensor(local + choices[ix]),
                    }
                lp, entropy, v = self.net.loss_inputs(
                    states.index_select(0, idx), kinds.index_select(0, idx), **inputs
                )
                old, adv, returns = arrays.index_select(0, idx).unbind(1)
                change = lp - old
                ratio = change.exp()
                pg = -torch.minimum(
                    adv * ratio, adv * ratio.clamp(1.0 - c.clip, 1.0 + c.clip)
                ).mean()
                value = (v - returns).square().mean()
                ent = entropy.mean()
                loss = pg + c.value_weight * value - c.entropy * ent
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.optim.step()
                with torch.no_grad():
                    kl = (ratio - 1.0 - change).mean()
                    clipped = ((ratio - 1.0).abs() > c.clip).float().mean()
                    metrics.append(torch.stack((pg, value, ent, kl, clipped, norm)))
            if torch.stack(metrics[-len(order) :])[:, kl_column].mean().item() > 2 * c.target_kl:
                break
        stats = torch.stack(metrics).mean(0).tolist()
        if not np.isfinite(stats).all():
            raise FloatingPointError("Non-finite PPO statistics")
        result = dict(zip(keys, stats, strict=True))
        result.update(lr=self.lr, batches=len(metrics))
        if result["kl"] > 1.5 * c.target_kl:
            self.lr = max(self.lr * 0.8, c.learning_rate / 40)
        elif result["kl"] < 0.6 * c.target_kl:
            self.lr = min(self.lr * 1.08, c.learning_rate)
        for param in self.optim.param_groups:
            param["lr"] = self.lr
        return result

    def update(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        args, info = self.collect()
        split = time.perf_counter()
        metrics = self.learn(*args)
        finish = time.perf_counter()
        self.updates += 1
        if self.device.type == "cuda":
            metrics["cuda_peak_bytes"] = torch.cuda.max_memory_allocated(self.device)
        return self.record(
            "update",
            **info,
            **metrics,
            rollout_seconds=split - start,
            learn_seconds=finish - split,
            decisions_per_second=round(self.cfg.envs * self.cfg.horizon / (finish - start), 1),
        )


def main(argv=None):
    import argparse
    import shutil

    from .checkpoint import RULES
    from .evaluate import aggregate, evaluate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, required=True, help="Use a fresh directory for each invocation"
    )
    p.add_argument("--resume", type=Path, help="Continue an exact snapshot of this configuration")
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu"
    )
    p.add_argument("--updates", type=int, default=32, help="Additional PPO updates")
    p.add_argument("--checkpoint-every", type=int, default=32)
    p.add_argument(
        "--validation-games", type=int, default=480, help="Multiple of 120, or 0 to skip"
    )
    p.add_argument("--validation-start", type=int, default=23000000)
    for k, v in asdict(Settings()).items():
        if k == "reward":
            continue
        if k == "size":
            opts = MODELS
            p.add_argument("--" + k, type=str.lower, choices=opts, help=f"Default {v}")
        else:
            p.add_argument("--" + k.replace("_", "-"), type=type(v), help=f"Default {v}")
    a = p.parse_args(argv)
    if (
        min(a.updates, a.checkpoint_every) <= 0
        or a.validation_games < 0
        or a.validation_games % 120
        or a.validation_start < 0
    ):
        p.error("Invalid update or evaluation settings")
    if a.out.exists() and (not a.out.is_dir() or any(a.out.iterdir())):
        p.error("Output path is not an empty directory")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable for this job")
    cfg = {k: getattr(a, k) for k in asdict(Settings()) if getattr(a, k, None) is not None}
    if a.resume:
        if set(cfg) - {"threads"}:
            p.error("Resume uses the saved training settings. Only --threads can change.")
        tr = Trainer.resume(a.resume, a.out, a.device, a.threads)
    else:
        try:
            settings = Settings(**cfg)
        except ValueError as e:
            p.error(str(e))
        tr = Trainer(settings, a.out, a.device)
    torch.set_num_threads(tr.cfg.threads)
    print(
        json.dumps(
            tr.record(
                "resume" if a.resume else "start",
                settings=asdict(tr.cfg),
                rules=RULES,
                device=a.device,
                torch=str(torch.__version__),
            )
        ),
        flush=True,
    )
    tr.save()
    best = None
    for i in range(1, a.updates + 1):
        x = tr.update()
        print(
            json.dumps(
                {
                    k: x[k]
                    for k in (
                        "update",
                        "steps",
                        "episodes",
                        "wins",
                        "mean_blinds",
                        "best_ante",
                        "truncated",
                        "kl",
                        "decisions_per_second",
                    )
                }
            ),
            flush=True,
        )
        if i % a.checkpoint_every and i != a.updates:
            continue
        tr.save()
        if a.validation_games:
            outcome = aggregate(
                evaluate(tr.net, a.validation_start, a.validation_games, threads=tr.cfg.threads)
            )
            print(
                json.dumps(tr.record("validation", first_seed=a.validation_start, **outcome)),
                flush=True,
            )
            rank = outcome["wins"], outcome["mean_unique_blinds"], outcome["mean_ante"]
            if best is None or rank > best:
                best = rank
                shutil.copyfile(tr.out / "latest.npz", tr.out / "best.npz")
                shutil.copyfile(tr.out / "resume.npz", tr.out / "best-resume.npz")


if __name__ == "__main__":
    main()
