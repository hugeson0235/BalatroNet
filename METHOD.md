# How BalatroNet learns

Each model learns from the actions it samples in [Jackdaw](https://github.com/TylerFlar/jackdaw-balatro/tree/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975). The Transformer and optional MLP baselines have separate weights and optimizers. Fresh runs use the same initial deals, training seed and curriculum. A decision is one simulator action, such as playing a hand, buying a Joker or swapping two cards.

## First clears and victory

Each run keeps a set of cleared (ante number, blind slot) pairs. The slot is Small, Big or Boss, taken from the state just before the clear. Each first clear earns 0.01. A first win adds 1.00 on the same action. We track completed antes for reporting only.

A skip leaves the slot available. Revisiting the same ante with Hieroglyph or Petroglyph preserves the set, even if the boss changes. A fresh game starts with an empty set.

| Event in a run | Reward |
|---|---:|
| Clear Small on Ante 2 for the first time | 0.01 |
| Skip Big | 0 |
| Beat the Ante 2 boss | 0.01 |
| Play Ante 2 Small again after Hieroglyph | 0 |
| Clear the previously skipped Big on Ante 2 | 0.01 |
| Clear another boss at the same ante number | 0 |
| Beat the Ante 8 boss for the first win | 1.01 |

The simulator uses `end_on_win=True` in training, evaluation and replay. On a win the training slot records the completed game and resets to a new deal. No decisions are spent on endless play. The [voucher test](tests/test_rewards.py) checks 20 clears including six repeats. Its 14 distinct blinds earn $14(0.01) = 0.14$. The [victory test](tests/test_curriculum.py) checks the final reward, the next stake and the fresh game state after a reset.

## White-to-Gold curriculum

Let $u$ be the count of completed PPO updates and $U=32768$. Before collecting the next rollout, set $p=\min(1,u/(U-1))$. For stake index $k$ from zero through seven, the weight is

$$
w_k(p)=\binom{7}{k}p^k(1-p)^{7-k}.
$$

The indices correspond to White, Red, Green, Black, Blue, Purple, Orange and Gold. The weights sum to one. The expected zero-based stake index is $7p$. At the midpoint the weights are the seventh row of binomial coefficients divided by 128.

[The scheduler](python/barlatro/curriculum.py) divides the cumulative probability range into 16 equal intervals. Each deck receives one quantile in every interval. The 15 deck offsets rotate within each interval at each update, distributing rounding error without consuming policy randomness. The result approximates each target stake weight to within one slot globally and within one slot for any deck. All 240 lanes start on White.

Only a newly started game takes the scheduled stake. No ongoing game resets when the schedule changes. Each deck retains 16 slots and contributes exactly 2,048 decisions per update, or **67,108,864 decisions** over the full schedule. Each update records the theoretical weights, planned slot counts and actual decision counts by stake. Long games can make actual exposure lag the planned weights.

## What the network sees

The Rust adapter uses Jackdaw's player-view encoder. It removes the encoder's best-hand flags, score suggestions and draw analysis. The inputs include public blind progress, money, hands and discards remaining, cards, hand levels, vouchers, inventory, the shop, the current pack, deck and stake. The network also sees which action types are available.

The [Transformer adapter](src/tokens.rs) builds one sequence per decision. The global token combines 310 numeric inputs and a learned blind embedding. The numeric inputs are 23 action flags, 235 Jackdaw features with the final 24 hint fields zeroed, five area counts, 23 deck and stake indicators, and 24 summaries of visible hand ranks and suits. The current state is observed afresh at each decision. The encoder has no memory of earlier turns.

| Area | Numeric features per entity | Order |
|---|---:|---|
| Hand | 15 | Current hand order |
| Jokers | 15 | Current Joker order |
| Consumables | 7 | Inventory order |
| Shop | 9 | Stock, vouchers, then boosters |
| Pack | 15 | Pack order |

Each area has its own input projection. The model adds embeddings for area and visible card identity, plus a sinusoidal position that starts at zero in each area. This lets the model distinguish the same cards in different orders, including swaps that change the sequence of scoring effects. Face-down cards keep only area and position. Legality can still reveal that an action is possible. Seeds, future draws, future shops and transition statistics stay outside the policy.

Every entity gets a token. The adapter pads the current game batch for inference and the current rollout for PPO. A key mask excludes padding in every attention layer, and targets only reference real entities. A game with no entities still has its global token. There is no learned maximum position. Memory grows with the longest sequence and with the number of legal targets.

## How one move is sampled

Jackdaw's flat Gym interface ordinarily samples up to 200 card combinations per action type and entity, and 500 moves overall. We use `GymEnv.step_factored` to choose from all legal targets before that sampling. BalatroNet also disables Jackdaw's default cutoff of 10,000 decisions per game.

Training, evaluation and replay use [Jackdaw's free-move rule](https://github.com/TylerFlar/jackdaw-balatro/blob/8a26e59a9675eb4bb63a3ae94ca9cf43f1e6e975/docs/rl-guide.md#free-moves). Hand-card swaps, Joker swaps and sorts by rank or suit share a limit of 10 consecutive free moves. Each sort counts once. Moving the same card several slots in the same direction counts as one drag, even though each adjacent swap takes a separate policy decision. Reversing direction starts another drag. After move 10, only a continuation of that drag remains available among free moves. Any non-free action resets the count. Replaying a checkpoint's move history restores the count and the current drag.

The policy can swap cards and sort the hand by rank or suit. Jackdaw scores played cards in hand order. For example, a level-one Pair of tens with a Mult Card followed by a Glass Card scores $30(2+4)\times 2=360$. Reversing the cards scores $30(2\times 2+4)=240$. The policy learns when to reorder cards through play.

1. Compute a vector of 23 scores from the visible state. Mask out only unavailable action types. Apply a softmax and sample a type, such as playing, discarding, shopping or reordering.
2. Enumerate all valid targets for that type. Depending on the type, the target can be an item, a subset of hand cards, both or neither. Respect mandatory selections and item-specific legality from Jackdaw. Give an action that needs no target a single empty alternative.
3. Encode every valid target with shared neural weights. Take the dot product with the network's state-dependent query for the sampled action type. Normalize the scores within that group and sample a target. Jackdaw checks the completed move again before executing it.

For state $s$, action type $k$ and target $j$, the probability is

$$
\pi(k,j\mid s)=\pi_{\rm type}(k\mid s)\,\pi_{\rm target}(j\mid s,k).
$$

The training log probability adds the logarithms of the two factors. Every offered move has a path through these two distributions. No top-$K$ filter or scripted fallback is applied. With ten cards and no forced selection, a play can select $\sum_{i=1}^5 {10\choose i}=637$ different subsets. There can be 637 different discards as well. A type with hundreds of subsets does not automatically receive hundreds of times the probability of a type with one option.

The baseline samples a legal type uniformly, then a legal target uniformly. This matches the agent's decision structure. It is different from uniform sampling over all complete moves.

## Transformer actor and critic

The [shared encoder](python/barlatro/transformer.py) has **1,102,680 trainable parameters including its heads**. Four bidirectional blocks operate on 128-dimensional tokens. Each block uses pre-LayerNorm, four attention heads of width 32, residual connections and a 128 → 512 → 128 feed-forward layer with GELU. Dropout is zero. A final LayerNorm precedes the heads.

The global token produces 23 action logits, a scalar value estimate and a 64-dimensional query for each action type. For the sampled type the adapter supplies one row per legal candidate. A row identifies the selected hand cards, the source item or card, the other card in a swap and the number of cards selected. For example, using a Tarot card on two hand cards refers to all three entities in their current positions. The five hand references per candidate reflect Jackdaw's limit on a single vanilla selection. A larger hand still contributes every token. The pinned simulator stores selection indices as unsigned bytes.

Three learned projections map contextual entity tokens to 64 dimensions for the selected cards, source and swap partner. The model sums the corresponding vectors, adds an embedding of the selection size and applies SiLU. The target score is the dot product with the sampled type's query divided by $\sqrt{64}$. Within a selection the sum is invariant to enumeration order. The card representations retain their original positions.

To limit peak memory, the model scores up to 65,536 candidates at a time and recomputes intermediate activations for large groups during backpropagation. Normalization always spans the complete legal group for each decision. PPO stores the original inputs and references and runs the encoder again on every pass, so both heads train the same token representations.

## MLP baselines

The MLPs use fixed observation slots for 12 hand cards, six Jokers, three consumables, ten shop entries and five pack cards. Their selection features include rank and suit frequencies in the selected and remaining cards, positions, adjacent ranks and visible modifiers. These fixed slots apply only to the MLP state encoder. All architectures use the same legal move enumeration.

The two hidden layers have equal width within a model. Small uses 128 → 128 (239,438 trainable parameters), Medium uses 256 → 256 (494,158) and Large uses 512 → 512 (1,101,902). All three use the same 840 input features. The type, value and query heads read the second layer. These parameter counts include every embedding and head.

The state encoder combines numeric observations, the legal-type mask, a blind embedding and pooled item embeddings for four inventory zones. It uses two fully connected layers at the selected width, layer normalization and SiLU activations. The policy predicts the action-type scores and a 32-dimensional query per type. The target encoder combines 62 numeric features with a learned item embedding. The critic estimates the future return $V(s)$ from the same state representation.

## How PPO updates the network

At each decision we store visible inputs, legal types, the complete target group for the sampled type, the chosen index, the old joint log probability, the old value estimate and the resulting reward. Only freshly sampled rollouts are used for policy updates.

Let $d_t$ indicate a terminal or truncated game, $r_t$ the immediate reward and $\gamma$ the discount. Generalized advantage estimation uses

$$
\delta_t=r_t+\gamma(1-d_t)V(s_{t+1})-V(s_t)
$$

$$
A_t=\delta_t+\gamma\lambda(1-d_t)A_{t+1}.
$$

A positive advantage means the outcome exceeded the critic's prediction. At the end of an unfinished rollout we use the critic's estimate of the next state. A terminal step masks that estimate, so the next game's outcomes never enter the previous game's return. Both a win and a loss set $d_t=1$.

We normalize advantages across the rollout. For the selected action $a_t$, PPO compares how likely it is under the current and collecting policies,

$$
\rho_t=\exp\!\left(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\rm old}(a_t\mid s_t)\right).
$$

The policy loss is the negative average of the smaller of $\rho_t\hat A_t$ and $\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t$. Clipping reduces the incentive for one batch to change probabilities too aggressively. It does not clip the available moves. For a move that had probability 10% in the collecting policy and a positive advantage, the clipped term stops improving after the new probability reaches 12%. For a negative advantage, it stops improving below 8%. These are relative changes in a loss term. Even larger probability changes are possible. The [implementation](python/barlatro/train.py) uses KL divergence to guard against an excessively large overall change.

An epoch is one complete pass over the 30,720 decisions collected in a rollout. At the start of each epoch, the trainer shuffles the decisions and splits them into 4 minibatches of 7,680. Each decision appears once per epoch. Each minibatch produces one optimizer step, so four complete epochs give 16 steps. Over 32,768 rollouts, the maximum is 524,288 optimizer steps per model. Early stopping can reduce this count. Reusing a rollout adds no new decisions to the training budget.

The value target uses the unnormalized $A_t+V_{\rm old}(s_t)$.

| Initial setting | Value |
|---|---:|
| Discount $\gamma$ | 0.99 |
| GAE $\lambda$ | 0.95 |
| PPO clipping $\epsilon$ | 0.20 |
| Epochs per rollout | Up to 4 |
| Minibatch | 7,680 decisions |
| Adam learning rate | Up to 0.0005 |
| Target approximate KL divergence | 0.012 |
| Value loss and entropy coefficients | 0.5, 0.002 |
| Maximum gradient norm | 1 |

With $\gamma=0.99$, a new reward earned 69 decisions later has about half the weight of an immediate clear. A reward 100 decisions later has about 37% of that weight. This factor applies to every decision, including shopping and rearrangements. Timing matters even though there is no per-move penalty. It can undervalue investments that pay off late. The choice of $\lambda$ governs the tradeoff between observed outcomes and bootstrapped estimates, a separate decision from the discount.

The optimizer minimizes the following loss.

$$
L = L_{\mathrm{clip}} + 0.5\,\mathbb{E}[(V(s_t)-R_t)^2] - 0.002\,\mathbb{E}[H_t].
$$

Here $L_{\mathrm{clip}}$ is the negative clipped policy objective above, $R_t$ is the value target and $H_t$ is the entropy estimate. These are the only training terms. Entropy is computed over legal types and the target distribution of the sampled type. An epoch with mean approximate KL above twice the target ends the optimization pass. The learning rate adapts to the observed divergence. Every run records its own actual settings.

### Optional MLP acceleration on CPU

A build compiled with AVX2 can score complete groups of targets using a Rust implementation of the same 32-channel linear layer, item embedding, SiLU and query dot product. For a local x86-64 build on a machine with AVX2, install in a fresh environment using `RUSTFLAGS="-Ctarget-cpu=native" python -m pip install --no-cache-dir ".[dev]"`. Use the resulting binary only on compatible CPUs. On this host, `OMP_WAIT_POLICY=PASSIVE` reduces contention between the simulator and PyTorch's worker threads.

The scorer uses the exact zeros of the input features to skip multiplications by zero. Every legal target still goes through the network. The CPU gradient uses the joint action log probability and the entropy of the legal distributions. Portable CPU builds and CUDA use the standard PyTorch implementation. We test forward scores and gradients against PyTorch. Small differences in floating-point rounding can change sampled trajectories over many updates.


## Evaluation and reproducibility

Use `barlatro.evaluate` for individual Transformer or MLP checkpoints. The [three-way MLP comparison](python/barlatro/compare.py) checks training settings and decision counts. Evaluation gives each deck–stake pair the same number of games. Models sample actions on the same seeds using uniforms keyed by game seed and decision number. The random baseline samples a legal action type and then a legal target uniformly. A new seed replaces a completed game immediately.

Win rates have 95% Wilson intervals. Each paired report measures the larger model minus the smaller one on the same deals. It uses an exact McNemar test on the games that only one agent won. For other metrics, the size summary subtracts within deal before computing the mean and a normal approximation to its 95% interval. These exploratory intervals describe variability across game seeds with one training seed.

Training snapshots contain model weights, Adam moments, the current learning rate, random generator state, curriculum update, live deck and stake IDs, episode counters and the action history of each unfinished game. Replay reconstructs these games and verifies both observations and credit histories. The [independent verifier](python/barlatro/replay.py) checks traces using the upstream Jackdaw Python extension. Install that extension separately from the pinned Jackdaw revision for the replay command.

```bash
python -m barlatro.evaluate --model "$OUT/transformer/latest.npz" --episodes 1 --trace runs/example.jsonl
python -m barlatro.replay runs/example.jsonl
```
