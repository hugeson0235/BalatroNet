# How BalatroNet learns

The agent learns from its own games in [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975). Each of six PyTorch policies plays all 15 decks at all eight stakes. There is no other player to imitate. The agent starts from random weights with an empty Adam optimizer and newly dealt games. No teacher games, opening book, hand recommendations or Joker rankings are loaded.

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

## How the two rewards work

Each network size has two independently trained policies. Within a size they start with identical random weights and empty optimizers. Across sizes the random seed is the same but the parameter shapes and the weights differ. They see the same first games and consume the same initial stream of sampling uniforms. They can follow different trajectories as soon as the updates change their probabilities. No gradients or experience are shared.

For every game we maintain a set of cleared slots. The key is the ante number immediately **before** the clear and the slot Small, Big or Boss. Jackdaw reports a clear when a hand finishes the round and the game enters round evaluation. On a clear we test for membership and then insert the key. A skipped blind never enters the set.

- The **blind policy** receives one point if the slot was new.
- The **ante policy** receives one point if the slot was new and it was the Boss. A distinct boss slot is exactly one completed ante.
- Other decisions have reward zero. This includes the second clear of a slot, new hands within an unfinished round, purchases, skips and losses.

For example, consider the following sequence. Each column describes the reward that its policy would receive if it took the same actions.

| Event | Blind reward | Ante reward |
|---|---:|---:|
| Clear Small on Ante 2 | 1 | 0 |
| Skip Big on Ante 2 | 0 | 0 |
| Beat Boss on Ante 2 and enter Ante 3 | 1 | 1 |
| Redeem Hieroglyph and return to Ante 2 | 0 | 0 |
| Clear Small again on Ante 2 | 0 | 0 |
| Clear Big for the first time on Ante 2 | 1 | 0 |
| Beat another Boss on Ante 2 | 0 | 0 |
| Beat the Ante 3 Boss for the first time | 1 | 1 |

Petroglyph behaves identically for credit. Neither voucher erases a clear. Replacing a boss, rerolling it or buying items leaves the record intact. An ante below one is tracked by its actual number. No threshold based on the highest ante or the last round is used. This matters when a previously skipped slot is still available to earn its first point.

Each game has its own record. The simulator reconstructs it from the actions of a saved game and checks the reconstructed records against a SHA-256 digest. A new episode clears the record. The credited keys and both reward events are excluded from the observation, so the two policies receive the same type of input. The policy has no separate memory of which slots were previously paid.

The Ante 8 boss marks a win. With `end_on_win=False`, play continues into endless mode, with the same first-clear rule. The win counts once per game even if the agent loses later. A simulator truncation or an empty legal action set is reported as a truncation. Training adds no limit on turns, swaps or free moves.

A point for a Small blind gives the first agent feedback within a round. The second policy may play many games before its first reward. Both can improve or regress. We keep the learning settings fixed and compare their behavior in common units.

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

The two hidden layers have equal width within a model. Small uses 128 → 128 (247,215 trainable parameters), Medium uses 256 → 256 (508,079) and Large uses 512 → 512 (1,128,111). All three use the same 840 input features. The type, value and query heads read the second layer. The chip predictor takes that layer together with the selected target's 32 numbers and uses a 48-unit hidden layer. These parameter counts include every embedding and head.

The state encoder combines numeric observations, the legal-type mask, a blind embedding and pooled item embeddings for four inventory zones. It uses two fully connected layers at the selected width, layer normalization and SiLU activations. The policy predicts the action-type scores and a 32-dimensional query per type. The target encoder combines 62 numeric features with a learned item embedding. The critic estimates the future return $V(s)$ from the same state representation.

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

With $\gamma=0.99$, a new reward earned 69 decisions later has about half the weight of an immediate clear. A reward 100 decisions later has about 37% of that weight. This factor applies to every decision, including shopping and rearrangements. Timing matters even though there is no per-move penalty. It can undervalue investments that pay off late. The choice of $\lambda$ governs the tradeoff between observed outcomes and bootstrapped estimates, a separate decision from the discount.

The loss adds mean squared errors for returns and chip prediction and subtracts an entropy bonus for exploration. Entropy is computed over legal types and the target distribution of the sampled type. An epoch with mean approximate KL above twice the target ends the optimization pass. The learning rate adapts to the observed divergence. Every run records its own actual settings.

### Optional CPU acceleration

A build compiled with AVX2 can score complete groups of targets using a Rust implementation of the same 32-channel linear layer, item embedding, SiLU and query dot product. For a local x86-64 build on a machine with AVX2, install in a fresh environment using `RUSTFLAGS="-Ctarget-cpu=native" python -m pip install --no-cache-dir ".[dev]"`. Use the resulting binary only on compatible CPUs. On this host, `OMP_WAIT_POLICY=PASSIVE` reduces contention between the simulator and PyTorch's worker threads.

The scorer uses the exact zeros of the input features to skip multiplications by zero. Every legal target still goes through the network. The CPU gradient includes both the selected target's chip prediction and every logit in the probability distribution. Portable CPU builds and CUDA use the standard PyTorch implementation. We test forward scores and gradients against PyTorch. Small differences in floating-point rounding can change sampled trajectories over many updates.

## Evaluation and reproducibility

All six agents train for the same number of decisions per deck–stake pair. Evaluation assigns an equal number of game seeds to each pair. We compare the policies at the same update to keep decision counts equal. The random baseline samples a legal action type and then a legal target uniformly.

| Purpose | First seed | Games per pair |
|---|---:|---:|
| Quick progress checks | 23,000,000 | 4 |
| Larger comparisons during training | 24,000,000 | 100 |
| Final held-out comparison | 38,000,000 | 1,000 |

The sample sizes above are the targets for completed-game evaluations. Every report states how many games finished. Slow behavior such as repeated sorting is itself an outcome. We also measure how often games advance and how many first clears occur per fixed number of training decisions. A training update that ends during a long game never awards a win, a loss or a fresh set of rewards just because the update finished.

Each agent samples from its learned probabilities during evaluation. Completed evaluation slots can take new games immediately. Every new seed starts at decision zero, independent of the duration of previous games. Each game uses a deterministic stream keyed by seed and decision number (stream 85307). Small floating-point differences between devices and versions can change trajectories. The trace verifier independently replays the selected moves in Jackdaw and rebuilds the reward record from pre-action ante numbers and slots.

A model stores its weights, reward objective and configuration. A training snapshot also contains Adam moments, optimizer steps, learning rate, NumPy generator state, episode counters and actions of unfinished games. The trainer replays every unfinished game and verifies digests of both observations and reward histories before continuing. The current network has no stochastic PyTorch layers. Sampling and minibatch shuffling use the saved NumPy generator.

We report distinct blinds cleared and distinct antes completed alongside raw clears, maximum ante reached, wins, decisions and interruptions. Ante reached and antes completed differ. A game lost to the Ante 4 boss normally reached Ante 4 and completed three antes. A 95% Wilson interval describes finite-sample uncertainty in a win fraction. It does not measure variation between independently initialized training runs.

## Interpreting the paired report

The [comparison code](python/barlatro/compare.py) checks that both agents trained for the same number of decisions. It matches each game by seed, deck and stake. Every difference is the result with blind rewards minus the result with ante rewards. Win differences are fractions. Multiply by 100 to express them in percentage points.

The report separates games won by both agents, by just one and by neither. The approximate 95% interval for the win difference uses two 97.5% Wilson intervals for the two exclusive win categories. Subtracting opposite endpoints provides a conservative interval even when no games are won. The two-sided exact McNemar test uses the number of games won by just one agent. An individual subgroup can have few wins, and the many deck and stake summaries are exploratory. These intervals describe game sampling, with one training seed.

### Comparing widths

[The size comparison](scripts/compare_sizes.py) matches each model file to its evaluation by SHA-256. It checks the training settings, decision counts, game order, seed range and sampling stream. Within each reward objective, it compares Medium with Small, Large with Small and Large with Medium. All differences here are **larger minus smaller**. For example, a negative difference in decisions means the larger policy played shorter games.

Win differences use the same conservative interval and exact paired test as the reward comparison. For distinct clears and decisions, we subtract within each matched game, take the average difference and report an approximate 95% interval of the mean using 1.96 standard errors. These are exploratory comparisons across six trained policies. The intervals do not account for multiple comparisons or variation across training seeds.

[The training chart](scripts/plot_training.py) counts first clears per 1,000 decisions, including decisions in unfinished games. Each point averages up to the stated number of preceding updates including the current one. Sorting or swapping consumes one decision. The bottom row shows what fraction of all decisions the agents spend on these moves. This helps distinguish clearing more blinds per game from clearing them more efficiently.

### Checking the reward record

The [voucher replay test](tests/test_rewards.py) reproduces a complete recorded sequence that purchases both Hieroglyph and Petroglyph. Its 20 blind clears include two full revisits, giving 14 distinct slots and four distinct boss antes. Each policy would receive its corresponding count over that trajectory. The fixture is for tests only.
