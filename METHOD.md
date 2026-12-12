# How baRLatro learns

The agent learns from its own games in [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975). A single PyTorch policy plays all 15 decks at all eight stakes. There is no other player to imitate. The agent starts from random weights with an empty Adam optimizer and newly dealt games. No teacher games, opening book, hand recommendations or Joker rankings are loaded.

## One update in plain language

A **decision** is one action. Playing five cards together counts once, just like buying a Joker, discarding a set of cards or swapping two cards. A **pair** is a deck together with a stake. A **slot** is one simulator instance. The agent uses the same neural network in every slot.

| Where experience comes from | Decisions in one update |
|---|---:|
| One Red Deck, White Stake slot | 128 |
| A second Red Deck, White Stake slot | 128 |
| Red Deck, White Stake total | 256 |
| Painted Deck, Gold Stake total | 256 |
| All 120 pairs | 30,720 |

Suppose a game ends after decision 50. Its slot starts another game on the same deck and stake for the remaining 78 decisions. Suppose a different game is still going at 128. That one continues after the network update. Equal amounts of practice can produce different numbers of finished games.

**Proximal Policy Optimization with clipping (PPO-Clip)** is the training algorithm. The policy assigns a probability to each move. A critic predicts the future reward. After a batch of games, PPO makes moves with better-than-expected outcomes more probable and weakens moves that went worse than expected. Its clipping rule reduces the incentive for a large change based on a single batch.

Section 5 of the [original PPO paper](https://arxiv.org/abs/1707.06347) describes truncated [Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) as an option for estimating advantages. PPO-Clip can also use other estimators.

**Generalized Advantage Estimation (GAE)** estimates how much better or worse a decision went than the critic predicted. A Joker bought in the shop can contribute to a clear several decisions later. GAE passes some of that later surprise back through the earlier decisions. Repeated experience with different choices helps the policy learn which effects persist.

For a small numerical example, suppose the critic predicted 0.60 points before a move. The agent earns no immediate reward, but the next state's predicted return is 0.70. With a 0.99 discount the one-step surprise is $0 + 0.99 \times 0.70 - 0.60 = 0.093$. If the next step has an estimated advantage of 0.20, GAE adds $0.99 \times 0.95 \times 0.20$. The resulting advantage is about 0.2811. This estimate affects the update. The game still gave zero immediate reward.

## What the agent is trying to do

The simulator reports an event each time a blind is beaten. Each such event earns one point. Every other decision earns zero, including skipping a blind, rearranging cards, shopping and losing. Chips help to clear a blind but do not directly enter the reward. A clear in endless mode is worth exactly as much as an earlier clear. This objective rewards sustained progress. It does not directly maximize the percentage of runs that win.

Winning is a separate measurement. With `end_on_win=False`, Jackdaw marks a win when the Ante 8 boss is beaten and continues into Ante 9. The first win event is counted once per game. Subsequent clears can still earn points. Losing later does not reverse the win. The simulator's game-over signal ends the episode. If the engine reports an unsupported transition or no legal moves remain, we count that separately as a truncation. No turn limit, consecutive swap limit or forced escape action is used.

**Why we changed the reward.** In a preliminary trial Jackdaw's built-in progress reward subtracted a point on losing before a win. With temporal discounting, an agent about to lose could make a negative reward smaller simply by waiting. In one trial repeated rearrangements came to dominate the sampled decisions. Counting only clears removes the return for delaying a loss. We kept every legal rearrangement available.

## How we distribute the experience

Each parallel simulator instance stays on its own deck and stake between games. For lane index $i$ starting at zero the deck is $1+(i\bmod 15)$ and the stake is $1+(i\bmod 8)$. Since 15 and 8 have no common factor, the first 120 lanes visit every pair exactly once. Another 120 lanes give each pair a second independent game.

The default rollout contains 240 lanes times 128 decisions, or 30,720 decisions. That gives **256 decisions per deck and stake per update**. A rollout boundary is just the time to update the model. A game in progress continues from the same state afterward. When a game ends, its lane immediately starts another game on the same deck and stake with a different seed. Long games reduce the number of completed episodes on a lane. For evaluation we instead assign an equal number of whole games to each pair.

## What the network sees

The Rust adapter uses Jackdaw's player-view encoder. It removes the encoder's best-hand flags, score suggestions and draw analysis. The inputs include public blind progress, money, hands and discards remaining, cards, hand levels, vouchers, inventory, the shop, the current pack, deck and stake. The network also sees which action types are available.

For the current hand, features include rank and suit counts. When describing a selection, we count how often each rank and suit appears in the selected and remaining cards. We include positions, adjacent-rank counts and visible modifiers. These are descriptions of the cards. No function assigns a hand type, expected payoff or strategic priority to a selection. For example, the frequency histogram can represent two ranks that appear twice without saying whether to keep them together. The policy learns those preferences through play.

The state has fixed-size slots for 12 hand cards, six Jokers, three consumables, ten shop entries and five pack cards. Overall counts and selected targets can describe cards past those slots. This is a representational limit in large inventories. It never shortens the legal action list. Face-down identities are hidden. The simulator's legality mask can still reveal that an action is possible. Seeds, future draws, future shops and transition statistics do not enter the policy.

## How one move is sampled

Jackdaw's flat Gym interface ordinarily samples up to 200 card combinations per action type and entity, and 500 moves overall. We read its public vanilla action mask and use `GymEnv.step_factored`, which can execute any move that Jackdaw offers before that sampling.

1. Compute a vector of 23 scores from the visible state. Mask out only unavailable action types. Apply a softmax and sample a type, such as playing, discarding, shopping or reordering.
2. Enumerate all valid targets for that type. Depending on the type, the target can be an item, a subset of hand cards, both or neither. Respect mandatory selections and item-specific legality from Jackdaw. Give an action that needs no target a single empty alternative.
3. Encode every valid target with shared neural weights. Take the dot product with the network's state-dependent query for the sampled action type. Normalize the scores within that group and sample a target. Jackdaw checks the completed move again before executing it.

For state $s$, action type $k$ and target $j$, the probability is

$$
\pi(k,j\mid s)=\pi_{\rm type}(k\mid s)\,\pi_{\rm target}(j\mid s,k).
$$

The training log probability adds the logarithms of the two factors. Every offered move has a path through these two distributions. No top-$K$ filter or scripted fallback is applied. With ten cards and no forced selection, a play can select $\sum_{i=1}^5 {10\choose i}=637$ different subsets. There can be 637 different discards as well. A type with hundreds of subsets does not automatically receive hundreds of times the probability of a type with one option.

The baseline samples a legal type uniformly, then a legal target uniformly. This matches the agent's decision structure. It is different from uniform sampling over all complete moves.

## What is learned

The initial network has **309,359 trainable parameters**. The state encoder combines numeric observations, the legal-type mask, a blind embedding and pooled item embeddings for four inventory zones. It uses fully connected layers with 192 and 128 units, layer normalization and SiLU activations. The policy predicts the action-type scores and a 32-dimensional query per type. The target encoder combines 62 numeric features with a learned item embedding. The critic estimates the future return $V(s)$ from the same state representation.

An auxiliary output learns to predict $\log(1+\text{chips gained})/5$ using the context and the target actually chosen. This teaches the shared representation about game outcomes, even on failed rounds. It sees one observed outcome per decision. We never simulate unchosen moves to provide labels. The prediction itself is unused when selecting an action, computing the return or deciding whether the player has won.

## How PPO updates the network

At each decision we store visible inputs, legal types, the complete target group for the sampled type, the chosen index, the old joint log probability, the old value estimate and the resulting reward. Only freshly sampled rollouts are used for policy updates.

Let $d_t$ indicate a terminal or truncated game, $r_t$ the blind-clear reward and $\gamma$ the discount. Generalized advantage estimation uses

$$
\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)
$$

$$
A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}.
$$

A positive advantage means the outcome exceeded the critic's prediction. At the end of an unfinished rollout we use the critic's estimate of the next state. A terminal step masks that estimate, so the next game's outcomes never enter the previous game's return. Winning does not set $d_t$.

We normalize advantages across the rollout. For the selected action $a_t$, PPO compares how likely it is under the current and collecting policies,

$$
\rho_t=\exp\!\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\rm old}(a_t\mid s_t)\right).
$$

The policy loss is the negative average of the smaller of $\rho_t\hat A_t$ and $\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t$. Clipping reduces the incentive for one batch to change probabilities too aggressively. It does not clip the available moves. For a move that had probability 10% in the collecting policy and a positive advantage, the clipped term stops improving after the new probability reaches 12%. For a negative advantage, it stops improving below 8%. These are relative changes in a loss term. Even larger probability changes are possible. The [implementation](python/barlatro/train.py) uses KL divergence to guard against an excessively large overall change.

Each 30,720-decision batch is shuffled and split into 12 minibatches of 2,560 decisions each. The optimizer can make up to 36 gradient steps over three passes. Rollout length, batch size and minibatch size refer to different quantities.

The value target uses the unnormalized $A_t+V_{\rm old}(s_t)$.

| Initial setting | Value |
|---|---:|
| Discount $\gamma$ | 0.99 |
| GAE $\lambda$ | 0.95 |
| PPO clipping $\epsilon$ | 0.20 |
| Epochs per rollout | Up to 3 |
| Minibatch | 2,560 decisions |
| Adam learning rate | Up to 0.0005 |
| Target approximate KL divergence | 0.012 |
| Value, chip prediction and entropy coefficients | 0.5, 0.25, 0.002 |
| Maximum gradient norm | 1 |

With $\gamma=0.99$, a blind cleared 69 decisions later has about half the weight of an immediate clear. A clear 100 decisions later has about 37% of that weight. This factor applies to every decision, including shopping and rearrangements. Timing matters even though there is no per-move penalty. It can undervalue investments that pay off late. The choice of $\lambda$ governs the tradeoff between observed outcomes and bootstrapped estimates, a separate decision from the discount.

The loss adds mean squared errors for returns and chip prediction and subtracts an entropy bonus for exploration. Entropy is computed over legal types and the target distribution of the sampled type. An epoch with mean approximate KL above twice the target ends the optimization pass. The learning rate adapts to the observed divergence. Every run records its own actual settings.

### Optional CPU acceleration

A build compiled with AVX2 can score complete groups of targets using a Rust implementation of the same 32-channel linear layer, item embedding, SiLU and query dot product. For a local x86-64 build on a machine with AVX2, install in a fresh environment using `RUSTFLAGS="-Ctarget-cpu=native" python -m pip install --no-cache-dir ".[dev]"`. Use the resulting binary only on compatible CPUs. On this host, `OMP_WAIT_POLICY=PASSIVE` reduces contention between the simulator and PyTorch's worker threads.

The scorer uses the exact zeros of the input features to skip multiplications by zero. Every legal target still goes through the network. The CPU gradient includes both the selected target's chip prediction and every logit in the probability distribution. Portable CPU builds and CUDA use the standard PyTorch implementation. We test forward scores and gradients against PyTorch. Small differences in floating-point rounding can change sampled trajectories over many updates.

## Evaluation and reproducibility

The agent samples from its learned distributions during evaluation. Always choosing the most probable move could leave it sorting indefinitely. Each game uses a separate deterministic stream keyed by seed and decision number. Model arithmetic can still differ slightly across devices and PyTorch versions. We preserve game-level outcomes and support exact replay of recorded factored moves in the upstream Jackdaw extension.

A checkpoint for inference stores the policy parameters and configuration. A training checkpoint also stores both Adam moments, optimizer steps, learning rate, the NumPy generator state, per-lane episode counters and all moves of unfinished games. On restore, the simulator replays each unfinished episode and checks a SHA-256 digest of the resulting observations. The current trainer uses no stochastic PyTorch layers. Policy sampling and minibatch shuffling both use the saved NumPy generator. The CPU test compares every parameter after one more update on both sides of a save and restore.

Validation starts at seed 23,000,000. The final comparison uses disjoint seeds starting at 38,000,000. It reports wins, blinds, ante reached, game length and interruptions. A win percentage always uses whole games as the denominator. The 95% Wilson intervals summarize uncertainty from the number of games, without accounting for variation between independently trained policies.

## Scaling experiment

This run holds the learning settings fixed while increasing the number of decisions. Measurements use three disjoint sets of game seeds and the same action sampling stream (85307). Games are assigned cyclically to all 120 deck and stake pairs. No evaluation transitions enter the training batches.

| Purpose | First seed | Games per pair | Total games per policy |
|---|---:|---:|---:|
| Frequent progress checks | 23,000,000 | 4 | 480 |
| Compare saved checkpoints | 24,000,000 | 100 | 12,000 |
| Final comparison against random play | 38,000,000 | 1,000 | 120,000 |

A few extra wins can move the result considerably in 480 games. To limit that noise, the larger comparison includes the checkpoints at 64, 128, 256 and successive doublings in updates, plus the final snapshot. It also includes the best progress check by wins, the one with the highest mean blinds and the end of the best eight consecutive checks by total wins. Duplicates count once. We use mean blinds, then mean ante, to break ties in wins. The checkpoint with the most wins on the 12,000 comparison games is selected using the same tiebreakers. The final test set is reserved for the selected policy and a random legal policy. Both receive the same seeds.

Evaluation records wins once per game, total blinds cleared including endless mode, highest ante reached, decisions taken and any truncations. A zero win count in a sample gives an upper bound on plausible win rates. It cannot establish that the policy is incapable of winning.
