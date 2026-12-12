"""Vectorized PPO with a fixed-seed validation set and portable checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_

from ._native import ACTION_VERSION, META, Batch
from .checkpoint import read_manifest, restore_progress, save_progress
from .evaluate import evaluate, summarize
from .policy import FEATURES, FORMAT, Policy, load_policy, save_policy, unpack


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    cuda_graph: bool = False
    envs: int = 256
    horizon: int = 128
    threads: int = 2
    minibatch: int = 4096
    epochs: int = 4
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip: float = 0.2
    learning_rate: float = 0.0005
    entropy: float = 0.015
    target_kl: float = 0.018
    win_bonus: float = 0.0
    win_mix: float = 0.0
    paired_mix: float = 0.0
    symmetric: bool = False
    win_lambda: float = 0.98
    win_warmup: int = 64
    score_win_weight: float = 8.0
    eval_every: int = 32
    validation: int = 256
    validation_start: int = 20_000_000

    def __post_init__(self):
        if (
            min(
                self.envs,
                self.horizon,
                self.threads,
                self.minibatch,
                self.epochs,
                self.eval_every,
                self.validation,
            )
            < 1
        ):
            raise ValueError("Counts must be positive")
        if self.threads > 64 or self.envs > 8192:
            raise ValueError("At most 64 simulator threads and 8192 games are supported")
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Settings must be finite")
        if not (0 <= self.win_mix <= 1 and 0 <= self.win_lambda <= 1 and self.win_warmup >= 0):
            raise ValueError("Invalid win advantage settings")
        if not 0 <= self.paired_mix <= 1 or (self.paired_mix and not self.win_mix):
            raise ValueError("A paired mix in (0, 1] requires a win critic")
        if self.symmetric and not self.paired_mix:
            raise ValueError("Symmetric updates require paired samples")
        if self.win_bonus < 0 or self.score_win_weight < 0:
            raise ValueError("Win weights must be nonnegative")
        if self.envs * self.horizon % self.minibatch:
            raise ValueError("minibatch must divide envs * horizon")
        if not (0 < self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1):
            raise ValueError("Invalid discount, lambda or clipping parameter")
        if self.learning_rate <= 0 or self.target_kl <= 0 or self.entropy < 0:
            raise ValueError("Invalid optimizer or entropy parameter")
        if self.seed < 0 or self.validation_start < 0:
            raise ValueError("Seeds must be nonnegative")
        if self.seed >= 2**32 or self.validation_start + self.validation > 2**63:
            raise ValueError("Seed range is too large")


def gae(
    rewards: Tensor, done: Tensor, values: Tensor, bootstrap: Tensor, gamma: float, lam: float
) -> Tensor:
    """Cut both bootstrapping and traces at the finite-horizon episode boundary."""
    advantages = torch.empty_like(rewards)
    next_value = torch.cat((values[1:], bootstrap[None]), dim=0)
    discounts = gamma * (1.0 - done)
    delta = rewards + discounts * next_value - values
    last = torch.zeros_like(bootstrap)
    for t in range(len(rewards) - 1, -1, -1):
        last = delta[t] + (discounts[t] * lam) * last
        advantages[t] = last
    return advantages


def normalize(x: Tensor) -> Tensor:
    return (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-8)


def targets(
    trans: Tensor,
    values: Tensor,
    bootstrap: Tensor,
    cfg: Settings,
    update: int,
    *,
    paired: tuple[Tensor, Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Normalize advantages separately to avoid dependence on the reward units.

    The first critic uses the shaped rewards and discount. The second estimates
    the probability of a win, with no reward for individual blinds or delay.
    Its traces end at the same game boundaries. A nonterminal horizon bootstraps
    from the next state's probability. Only actor advantages are mixed.
    """
    done = trans[:, :, 1]
    reward_value = values[:, :, 0]
    a = gae(trans[:, :, 0], done, reward_value, bootstrap[:, 0], cfg.gamma, cfg.gae_lambda)
    actor = normalize(a)
    win_return = torch.zeros_like(actor)
    if cfg.win_mix:
        probs = values[:, :, 1].sigmoid()
        win = gae(trans[:, :, 4], done, probs, bootstrap[:, 1].sigmoid(), 1.0, cfg.win_lambda)
        win_return = (win + probs).clamp(0.0, 1.0)
        blend = cfg.win_mix * min(1.0, (update + 1) / max(1, cfg.win_warmup))
        win_advantage = normalize(win)
        if cfg.paired_mix:
            if paired is None:
                raise ValueError("Missing paired transitions")
            # Both samples are independent given the same state. The second
            # one-step forecast acts as an action-independent baseline. A
            # repeated move has an exactly zero difference on this deal.
            rows, alternative = paired
            following = torch.cat((probs[1:], bootstrap[None, :, 1].sigmoid()))
            main = torch.where(done > 0, trans[:, :, 4], following)
            diff = torch.zeros_like(main)
            diff.view(-1)[rows] = main.flatten()[rows] - alternative
            if cfg.symmetric:
                # Share the pairwise signal across the two independent draws.
                # The second draw has no trajectory, so only the first sees GAE.
                # The signed differences have zero mean across the two draws.
                # The scale before splitting the effect keeps its magnitude
                # comparable with ordinary PPO. With no distinct moves,
                # both halves vanish and the trajectory still contributes.
                effect = diff / diff.square().mean().sqrt().clamp_min(1e-8)
                paired_actor = blend * cfg.paired_mix * effect
                core = (1.0 - blend) * actor + blend * (1.0 - cfg.paired_mix) * win_advantage
                scale = (core + paired_actor).square().mean().sqrt().clamp_min(1e-8)
                half = 0.5 * paired_actor
                both = torch.stack((core + half, -half), -1) / scale
                returns = torch.stack((a + reward_value, win_return), -1)
                return both.flatten(0, 1), returns.flatten(0, 1)
            win_advantage = torch.lerp(win_advantage, normalize(diff), cfg.paired_mix)
        actor = normalize((1.0 - blend) * actor + blend * win_advantage)
    return actor.flatten(), torch.stack((a + reward_value, win_return), -1).flatten(0, 1)


def sample(logits: Tensor) -> tuple[Tensor, Tensor]:
    """Gumbel-max sampling avoids a per-step multinomial synchronization."""
    noise = torch.empty_like(logits).exponential_().log_()
    actions = (logits - noise).argmax(1)
    lp = logits.log_softmax(-1).gather(1, actions[:, None]).squeeze(1)
    return actions, lp


class Trainer:
    def __init__(
        self,
        out: str | Path,
        cfg: Settings,
        device: str = "cuda",
        init: str | Path | io.BytesIO | None = None,
    ):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Select a GPU runtime or explicitly pass --device cpu."
            )
        self.cfg = cfg
        self.graph = None
        torch.set_num_threads(1)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if any(
            (self.out / name).exists()
            for name in (
                "settings.json",
                "metrics.jsonl",
                "best.npz",
                "latest.npz",
                "resume.npz",
                "best-resume.npz",
            )
        ):
            raise FileExistsError("Choose a new output directory for each run")
        self.initial_steps = 0
        self.initial_digest = None
        if init is None:
            self.model = Policy().to(self.device)
        else:
            source = init.getvalue() if isinstance(init, io.BytesIO) else Path(init).read_bytes()
            self.model, previous = load_policy(io.BytesIO(source), self.device, upgrade=True)
            self.initial_digest = hashlib.sha256(source).hexdigest()
            self.initial_steps = int(previous["steps"])
        self.model.train()
        self.lr = cfg.learning_rate
        self.optim = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, eps=1e-5, fused=self.device.type == "cuda"
        )
        self.step_count, self.update_count = self.initial_steps, 0
        self.best_score = -math.inf
        self.best_summary = {}
        self.sim = Batch(list(range(cfg.seed, cfg.seed + cfg.envs)), threads=cfg.threads)
        self.frame = unpack(self.sim.observe())
        self.validation_seeds = list(
            range(cfg.validation_start, cfg.validation_start + cfg.validation)
        )
        if set(self.validation_seeds).intersection(range(cfg.seed, cfg.seed + cfg.envs)):
            raise ValueError("Training seeds overlap the validation set")
        shape = (cfg.horizon, cfg.envs)
        self.x = torch.empty((*shape, FEATURES), device=self.device)
        action_shape = (*shape, 2) if cfg.symmetric else shape
        self.actions = torch.empty(action_shape, dtype=torch.long, device=self.device)
        self.lp = torch.empty(action_shape, device=self.device)
        self.v = torch.empty((*shape, 2), device=self.device)
        self.transitions = np.empty((*shape, META), np.float32)
        self.hardware = (
            torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "CPU"
        )
        self.settings = {
            **asdict(cfg),
            "device": str(self.device),
            "hardware": self.hardware,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": platform.python_version(),
            "action_version": ACTION_VERSION,
            "policy_format": FORMAT,
            "features": FEATURES,
            "initial_steps": self.initial_steps,
            "initial_sha256": self.initial_digest,
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }
        (self.out / "settings.json").write_text(json.dumps(self.settings, indent=2) + "\n")

    @classmethod
    def resume(cls, source: str | Path, out: str | Path, device: str = "cuda") -> Trainer:
        """Continue a training snapshot in a new output directory."""
        with np.load(source, allow_pickle=False) as data:
            info, current, best = read_manifest(data)
            trainer = cls(out, Settings(**info["settings"]), device, init=io.BytesIO(current))
            restore_progress(trainer, data, info, current, best)
        return trainer

    def record(self, event: str, **fields) -> dict:
        row = {"event": event, "step": self.step_count, "update": self.update_count, **fields}
        line = json.dumps(row, allow_nan=False, separators=(",", ":"))
        with (self.out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            print(line, file=f)
        return row

    def _act(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits, value = self.model(x, dual=True)
        actions, lp = sample(logits)
        if self.cfg.paired_mix:
            noise = torch.empty_like(logits).exponential_().log_()
            actions = torch.stack((actions, (logits - noise).argmax(1)), dim=1)
            if self.cfg.symmetric:
                lp = logits.log_softmax(-1).gather(1, actions)
        return actions, lp, value

    def _graph_actions(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Reuse a fixed CUDA inference graph. Adam updates the weights in place."""
        if self.graph is None:
            self.graph_input = torch.empty_like(x)
            self.graph_input.copy_(x)
            # Warm-up must not advance the rollout sampling stream on resume.
            with torch.cuda.device(x.device), torch.random.fork_rng(devices=[x.get_device()]):
                stream = torch.cuda.Stream(device=x.device)
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        self._act(self.graph_input)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    self.graph_output = self._act(self.graph_input)
                self.graph = graph
        else:
            self.graph_input.copy_(x)
        self.graph.replay()
        return self.graph_output

    def _alternatives(self, indices: list[int], parts: list[np.ndarray]) -> tuple[Tensor, Tensor]:
        rows = torch.tensor(indices, dtype=torch.long, device=self.device)
        if not indices:
            return rows, self.v.new_empty(0)
        # Evaluate the temporary outcomes with frozen weights, in large batches.
        all_rows = torch.from_numpy(np.concatenate(parts))
        outcomes = []
        for batch in all_rows.split(self.cfg.minibatch):
            events = batch.to(self.device)
            probs = self.model.win_probability(events[:, META:])
            outcomes.append(torch.where(events[:, 1] > 0, events[:, 4], probs))
        return rows, torch.cat(outcomes)

    @torch.no_grad()
    def rollout(self):
        cfg = self.cfg
        act = self._graph_actions if cfg.cuda_graph and self.device.type == "cuda" else self._act
        changed: list[int] = []
        alternative: list[np.ndarray] = []
        for t in range(cfg.horizon):
            self.x[t].copy_(torch.from_numpy(self.frame[:, META:]))
            actions, self.lp[t], self.v[t] = act(self.x[t])
            if cfg.paired_mix:
                self.actions[t].copy_(actions if cfg.symmetric else actions[:, 0])
                main, lanes, other = self.sim.paired_step(actions.tolist())
                self.frame = unpack(main)
                if lanes:
                    changed.extend(t * cfg.envs + i for i in lanes)
                    alternative.append(unpack(other))
            else:
                self.actions[t].copy_(actions)
                self.frame = unpack(self.sim.step(actions.tolist()))
            self.transitions[t] = self.frame[:, :META]
        bootstrap = self.model(torch.from_numpy(self.frame[:, META:]).to(self.device), dual=True)[1]
        if cfg.win_bonus:
            self.transitions[:, :, 0] += cfg.win_bonus * self.transitions[:, :, 4]
        trans = torch.as_tensor(self.transitions[:, :, :5], device=self.device)
        self.alternatives = len(changed)
        paired = self._alternatives(changed, alternative) if cfg.paired_mix else None
        return targets(trans, self.v, bootstrap, cfg, self.update_count, paired=paired)

    def optimize(self, advantages, returns):
        cfg = self.cfg
        x = self.x.flatten(0, 1)
        data = self.model.prepare(x)
        actions = self.actions.view(len(x), -1)
        logp = self.lp.view_as(actions)
        weights = advantages.view_as(actions)
        metrics = []
        for _ in range(cfg.epochs):
            epoch = []
            for ix in torch.randperm(len(x), device=self.device).split(cfg.minibatch):
                logits, estimates = self.model.prepared(data, ix)
                all_logp = logits.log_softmax(-1)
                new = all_logp.gather(1, actions[ix])
                diff = new - logp[ix]
                ratio = diff.exp()
                a = weights[ix]
                actor = (
                    -torch.minimum(a * ratio, a * ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip))
                    .sum(dim=-1)
                    .mean()
                )
                value = 0.5 * (returns[ix, 0] - estimates[:, 0]).square().mean()
                win_loss = value.new_zeros(())
                if cfg.win_mix:
                    win_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        estimates[:, 1], returns[ix, 1]
                    )
                    value = value + 0.5 * win_loss
                entropy = -(all_logp.exp() * all_logp).sum(1).mean()
                loss = actor + 0.5 * value - cfg.entropy * entropy
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                grad = clip_grad_norm_(self.model.parameters(), 0.7)
                self.optim.step()
                with torch.no_grad():
                    kl = (ratio - 1.0 - diff).mean()
                    epoch.append(torch.stack((actor, value, entropy, kl, grad, win_loss)))
            mean = torch.stack(epoch).mean(0)
            metrics.append(mean)
            if mean[3].item() > 2 * cfg.target_kl:
                break
        stats = torch.stack(metrics).mean(0).cpu().numpy()
        if not np.isfinite(stats).all():
            raise FloatingPointError(
                "Non-finite PPO update. Last validated policy remains on disk."
            )
        kl = stats[3]
        if kl > cfg.target_kl * 1.3:
            self.lr = max(cfg.learning_rate * 0.08, self.lr * 0.8)
        elif kl < cfg.target_kl * 0.5:
            self.lr = min(cfg.learning_rate, self.lr * 1.04)
        for group in self.optim.param_groups:
            group["lr"] = self.lr
        return dict(
            zip(
                ("policy_loss", "value_loss", "entropy", "kl", "grad", "win_loss"),
                map(float, stats),
            )
        )

    def update(self) -> dict:
        start = time.monotonic()
        advantages, returns = self.rollout()
        middle = time.monotonic()
        metrics = self.optimize(advantages, returns)
        end = time.monotonic()
        n = self.cfg.envs * self.cfg.horizon
        self.step_count += n
        self.update_count += 1
        terminal = self.transitions[self.transitions[:, :, 1] > 0]
        return self.record(
            "train",
            seconds=end - start,
            rollout_seconds=middle - start,
            alternatives=self.alternatives,
            steps_per_second=n / (end - start),
            episodes=len(terminal),
            blinds=float(terminal[:, 2].mean()) if len(terminal) else None,
            ante=float(terminal[:, 3].mean()) if len(terminal) else None,
            wins=int(terminal[:, 4].sum()),
            truncated=int(terminal[:, 6].sum()),
            lr=self.lr,
            **metrics,
        )

    def validate(self) -> dict:
        self.model.eval()
        games = evaluate(
            self.model, self.validation_seeds, threads=self.cfg.threads, batch=self.cfg.envs
        )
        self.model.train()
        metrics = summarize(games)
        score = metrics["blinds"] + self.cfg.score_win_weight * metrics["win_rate"]
        improved = score > self.best_score
        digest = save_policy(
            self.model,
            self.out / "latest.npz",
            self.step_count,
            seed=self.cfg.seed,
            hardware=self.hardware,
        )
        if improved:
            self.best_score = score
            self.best_summary = {"step": self.step_count, **metrics}
            tmp = self.out / "best.tmp"
            tmp.write_bytes((self.out / "latest.npz").read_bytes())
            tmp.replace(self.out / "best.npz")
        save_progress(self)
        return self.record("validation", score=score, best=improved, sha256=digest, **metrics)

    def run(self, updates: int, seconds: float = math.inf, verbose: bool = True) -> dict:
        """Advance this trainer in bounded chunks, retaining Adam and current environments."""
        if updates < 1 or not seconds > 0:
            raise ValueError("Expected positive updates and seconds")
        start = time.monotonic()
        if not self.best_summary:
            result = self.validate()
            if verbose:
                print(json.dumps(result), flush=True)
        latest = None
        validations = []
        for _ in range(updates):
            if time.monotonic() - start >= seconds or (self.out / "STOP").exists():
                break
            latest = self.update()
            if self.update_count % self.cfg.eval_every == 0:
                v = self.validate()
                validations.append(v)
                if verbose:
                    print(json.dumps(v), flush=True)
            if verbose and self.update_count % 10 == 0:
                print(json.dumps(latest), flush=True)
        return {
            "last": latest,
            "validation": validations[-3:],
            "best": self.best_summary,
            "elapsed": round(time.monotonic() - start, 2),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    weights = p.add_mutually_exclusive_group()
    weights.add_argument(
        "--resume",
        type=Path,
        help="Continue a resume.npz including the optimizer and ongoing games",
    )
    weights.add_argument(
        "--init", type=Path, help="Warm-start a new run from an inference checkpoint"
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--updates", type=int, default=128)
    p.add_argument("--seconds", type=float, default=math.inf)
    for name, value in asdict(Settings()).items():
        p.add_argument(
            "--" + name.replace("_", "-"),
            **(
                {"action": argparse.BooleanOptionalAction}
                if isinstance(value, bool)
                else {"type": type(value)}
            ),
            default=argparse.SUPPRESS,
            help=f"Default {value}",
        )
    a = p.parse_args()
    changes = {k: getattr(a, k) for k in asdict(Settings()) if hasattr(a, k)}
    if a.resume:
        if changes:
            p.error("A full resume restores its settings. Use --init with a policy to change them.")
        trainer = Trainer.resume(a.resume, a.out, a.device)
    else:
        trainer = Trainer(a.out, Settings(**changes), a.device, a.init)
    cfg = trainer.cfg
    print(json.dumps(trainer.settings), flush=True)
    trainer.run(a.updates, a.seconds)
    if trainer.update_count % cfg.eval_every:
        print(json.dumps(trainer.validate()), flush=True)
    print(json.dumps(trainer.best_summary), flush=True)


if __name__ == "__main__":
    main()
