//! Vectorized Jackdaw, with all legal action targets exposed to the policy.
#![forbid(unsafe_code)]
mod actions;
mod features;
mod games;
mod reward;
mod targets;
mod tokens;
use features::{Features, Hand, STATE, WIDTH};
use games::{GameId, spec};
use jackdaw_core::card::{Card, Facing};
use jackdaw_core::state::Phase;
use jackdaw_env::action::{
    ActionType as T, FactoredAction as A, NUM_ACTION_TYPES as KINDS, Selection,
};
use jackdaw_env::env::{DEFAULT_MAX_FREE_MOVES, EnvConfig, GymEnv};
use jackdaw_env::mask::{ActionMask, Legality};
use jackdaw_env::observation::Encoder;
use jackdaw_env::reward::Reward;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict};
use rayon::prelude::*;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const END_ON_WIN: bool = true;

// Policy observations exclude all transition metadata. Fields 0 and 7 track first
// clears, 8 marks a victory and 9 marks a blind eligible for payment.
const META: usize = 17;
const ROW: usize = META + KINDS + STATE;
type Move = (usize, Option<u32>, Option<Vec<usize>>);
type Episode = (u64, Vec<Move>);

fn serial(a: &A) -> Move {
    (
        a.action_type.index(),
        a.entity_target,
        a.card_target.map(|s| s.to_vec()),
    )
}
fn parse((t, e, s): Move) -> Result<A, String> {
    Ok(A {
        action_type: T::from_index(t).ok_or("Invalid action type")?,
        entity_target: e,
        card_target: if let Some(ix) = s {
            Some(Selection::new(&ix).ok_or("Invalid selection")?)
        } else {
            None
        },
    })
}

struct Lane {
    env: GymEnv,
    game: GameId,
    next_stake: u8,
    start: u64,
    episodes: u64,
    history: Vec<Move>,
    clears: reward::Clears,
    mask: ActionMask,
    encoder: Encoder,
    options: Vec<A>,
    features: Vec<Features>,
    tokens: Option<tokens::Tokens>,
    finished: bool,
}

impl Lane {
    fn new(
        seed: u64,
        game: GameId,
        (episodes, history): Episode,
        tokenized: bool,
        row: &mut [f32],
    ) -> Result<Self, String> {
        let cfg = EnvConfig {
            max_steps: u64::MAX,
            end_on_win: END_ON_WIN,
            reward: Reward::None,
            max_free_moves: Some(DEFAULT_MAX_FREE_MOVES),
        };
        let env = GymEnv::new(&spec(game, &seed.to_string()), cfg, seed)?;
        let mut lane = Self {
            env,
            game,
            next_stake: game.1,
            start: seed,
            episodes,
            history: Vec::new(),
            clears: reward::Clears::default(),
            mask: ActionMask::new(),
            encoder: Encoder::new(),
            options: Vec::new(),
            features: Vec::new(),
            tokens: tokenized.then(tokens::Tokens::default),
            finished: false,
        };
        if episodes > 0 {
            lane.reset()?;
        }
        for m in &history {
            let a = parse(m.clone())?;
            let r = lane.env.step_factored(a).map_err(|e| e.to_string())?;
            lane.clears.record(&r.transition)?;
            if r.transition.done() || lane.env.table().is_empty() {
                return Err("Checkpoint contains a finished game".into());
            }
        }
        lane.history = history;
        lane.encode(row)?;
        Ok(lane)
    }
    fn reset(&mut self) -> Result<(), String> {
        let seed = format!("TRAIN{}_{}", self.start, self.episodes);
        let rng = self
            .start
            .wrapping_add(self.episodes.wrapping_mul(0x9e3779b97f4a7c15));
        self.env.reset(&spec(self.game, &seed), Some(rng))?;
        self.history.clear();
        self.clears.reset();
        Ok(())
    }
    fn encode(&mut self, row: &mut [f32]) -> Result<(), String> {
        let (types, state) = row[META..].split_at_mut(KINDS);
        self.mask.compute(self.env.game(), Legality::Vanilla);
        // Mirror GymEnv::refresh before enumerating our unsampled targets.
        // Jackdaw tracks consecutive drags and which swap can continue the last one.
        if self.env.free_moves_spent() {
            self.mask
                .forbid_free_moves_but(self.env.free_moves().carry());
        }
        for t in T::ALL {
            if !self.mask.allows(t) {
                continue;
            }
            // The mask can permit a consumable type but have no completion
            // when a forced card is ineligible for every entity.
            if matches!(t, T::UseConsumable | T::PickPackCard) {
                actions::list(self.env.game(), &self.mask, t, &mut self.options);
                if self.options.is_empty() {
                    continue;
                }
            }
            types[t.index()] = 1.;
        }
        self.options.clear();
        if !types.contains(&1.) {
            return Err("No action available in a live game".into());
        }
        let gs = &self.env.game().gs;
        if let Some(tokens) = &mut self.tokens {
            tokens.encode(&mut self.encoder, gs, self.game, state);
        } else {
            features::state(&mut self.encoder, gs, self.game, state);
        }
        Ok(())
    }
    fn targets(&mut self, kind: usize) {
        self.features.clear();
        self.options.clear();
        if self.finished {
            // One inert padding row for a *completed* fixed evaluation lane.
            if let Some(tokens) = &mut self.tokens {
                tokens.targets.clear();
                tokens.targets.push([0; tokens::REFS]);
            } else {
                self.features.push([0; WIDTH]);
            }
            return;
        }
        let game = self.env.game();
        actions::list(game, &self.mask, T::ALL[kind], &mut self.options);
        if let Some(tokens) = &mut self.tokens {
            tokens.index_targets(&game.gs, &self.options);
        } else {
            let h = Hand::of(&game.gs);
            self.features
                .extend(self.options.iter().map(|&a| h.record(&game.gs, a)));
        }
    }

    fn target_count(&self) -> usize {
        if self.finished { 1 } else { self.options.len() }
    }

    fn transition(&mut self, ix: usize, row: &mut [f32], auto: bool) -> Result<(), String> {
        row.fill(0.);
        if self.finished {
            row[META] = 1.;
            return Ok(());
        }
        let a = self.options[ix];
        self.options.clear();
        let r = self
            .env
            .step_factored(a)
            .map_err(|e| format!("seed {} episode {}: {e}", self.start, self.episodes))?;
        let t = r.transition;
        let stalled = !t.done() && self.env.table().is_empty();
        let done = t.done() || stalled;
        let (first_blind, first_ante, paid, bonus) = self.clears.record(&t)?;
        row[0] = f32::from(first_blind);
        row[1] = f32::from(done);
        row[2] = self.env.blinds_beaten as f32;
        row[3] = self.env.max_ante as f32;
        row[4] = f32::from(self.clears.won);
        row[5] = self.env.episode_length as f32;
        row[6] = f32::from(r.truncated() || stalled);
        row[7] = f32::from(first_ante);
        row[8] = f32::from(bonus);
        row[9] = f32::from(paid);
        row[10] = self.clears.marks.len() as f32;
        row[11] = self.clears.antes as f32;
        row[12] = f32::from(t.blind_beaten());
        row[13] = f32::from(t.boss_beaten());
        row[14] = self.clears.bosses as f32;
        row[15] = f32::from(self.game.1);
        row[16] = self.clears.paid as f32;
        if done {
            if !auto {
                self.finished = true;
                if let Some(tokens) = &mut self.tokens {
                    tokens.entities.clear();
                }
                row[META] = 1.;
                return Ok(());
            }
            self.episodes = self
                .episodes
                .checked_add(1)
                .ok_or("Episode counter overflow")?;
            self.game.1 = self.next_stake;
            self.reset()?;
        } else if auto {
            self.history.push(serial(&a));
        }
        self.encode(row)
    }
}

#[pyclass(module = "barlatro._native")]
struct Batch {
    lanes: Vec<Lane>,
    rows: Vec<f32>,
    pool: rayon::ThreadPool,
    auto: bool,
    prepared: bool,
    tokenized: bool,
    buffer: Vec<u8>,
}

#[pymethods]
impl Batch {
    #[new]
    #[pyo3(signature=(seeds,games,threads=2,auto=true,*,episodes=None,tokenized=false))]
    fn new(
        seeds: Vec<u64>,
        games: Vec<GameId>,
        threads: usize,
        auto: bool,
        episodes: Option<Vec<Episode>>,
        tokenized: bool,
    ) -> PyResult<Self> {
        if seeds.is_empty()
            || seeds.len() != games.len()
            || !games.iter().all(games::valid)
            || threads == 0
        {
            return Err(PyValueError::new_err(
                "Expected one deck (1-15) and stake (1-8) per seed and at least one worker",
            ));
        }
        if episodes
            .as_ref()
            .is_some_and(|e| !auto || e.len() != seeds.len())
        {
            return Err(PyValueError::new_err(
                "One episode per training lane is required",
            ));
        }
        let episodes = episodes.unwrap_or_else(|| vec![Episode::default(); seeds.len()]);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let mut rows = vec![0f32; seeds.len() * ROW];
        let lanes = pool
            .install(|| {
                seeds
                    .into_par_iter()
                    .zip(games)
                    .zip(episodes)
                    .zip(rows.par_chunks_mut(ROW))
                    .map(|(((seed, game), episode), row)| {
                        Lane::new(seed, game, episode, tokenized, row)
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            lanes,
            rows,
            pool,
            auto,
            prepared: false,
            tokenized,
            buffer: Vec::new(),
        })
    }
    fn observe<'py>(&self, py: Python<'py>) -> Bound<'py, PyByteArray> {
        PyByteArray::new(py, bytemuck::cast_slice(&self.rows))
    }
    /// Compact observation batch. Only the longest live sequence determines padding.
    fn tokens<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyByteArray>> {
        if !self.tokenized {
            return Err(PyValueError::new_err("Use a tokenized batch"));
        }
        let entities = |l: &Lane| l.tokens.as_ref().unwrap().entities.len();
        let longest = self.lanes.iter().map(entities).max().unwrap_or(0);
        let stride = (tokens::PREFIX + longest * tokens::WIDTH) * size_of::<f32>();
        PyByteArray::new_with(py, stride * self.lanes.len(), |buf| {
            for ((lane, row), out) in self
                .lanes
                .iter()
                .zip(self.rows.as_chunks::<ROW>().0)
                .zip(buf.chunks_exact_mut(stride))
            {
                let prefix = bytemuck::cast_slice(&row[META..META + tokens::PREFIX]);
                let data = bytemuck::cast_slice(&lane.tokens.as_ref().unwrap().entities);
                out[..prefix.len()].copy_from_slice(prefix);
                out[prefix.len()..prefix.len() + data.len()].copy_from_slice(data);
                out[prefix.len() + data.len()..].fill(0);
            }
            Ok(())
        })
    }

    fn targets<'py>(
        &mut self,
        py: Python<'py>,
        kinds: Vec<usize>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyByteArray>)> {
        self.prepared = false;
        if kinds.len() != self.lanes.len()
            || kinds
                .iter()
                .zip(self.rows.as_chunks::<ROW>().0)
                .any(|(&k, row)| k >= KINDS || row[META + k] != 1.)
        {
            return Err(PyValueError::new_err(
                "Select one legal action type per lane",
            ));
        }
        py.detach(|| {
            self.pool.install(|| {
                self.lanes
                    .par_iter_mut()
                    .zip(kinds)
                    .for_each(|(l, k)| l.targets(k));
            })
        });
        let counts: Vec<_> = self.lanes.iter().map(Lane::target_count).collect();
        if counts.contains(&0) {
            return Err(PyRuntimeError::new_err("Legal type has no targets"));
        }
        self.buffer.clear();
        let width = if self.tokenized {
            tokens::REFS * size_of::<u32>()
        } else {
            WIDTH
        };
        self.buffer.reserve(counts.iter().sum::<usize>() * width);
        for l in &self.lanes {
            let bytes = match &l.tokens {
                Some(t) => bytemuck::cast_slice(&t.targets),
                None => bytemuck::cast_slice(&l.features),
            };
            self.buffer.extend_from_slice(bytes);
        }
        self.prepared = true;
        Ok((counts, PyByteArray::new(py, &self.buffer)))
    }
    fn choices(&self, lane: usize) -> PyResult<Vec<Move>> {
        if !self.prepared {
            return Err(PyValueError::new_err("Choose types before targets"));
        }
        self.lanes
            .get(lane)
            .map(|l| l.options.iter().map(serial).collect())
            .ok_or_else(|| PyValueError::new_err("Unknown lane"))
    }
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        choices: Vec<usize>,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        if !self.prepared
            || choices.len() != self.lanes.len()
            || choices
                .iter()
                .zip(&self.lanes)
                .any(|(&i, l)| i >= l.target_count())
        {
            return Err(PyValueError::new_err(
                "Expected a legal target of the chosen type per lane",
            ));
        }
        self.prepared = false;
        let auto = self.auto;
        py.detach(|| {
            self.pool.install(|| {
                self.lanes
                    .par_iter_mut()
                    .zip(self.rows.par_chunks_mut(ROW))
                    .zip(choices)
                    .try_for_each(|((lane, row), i)| lane.transition(i, row, auto))
            })
        })
        .map_err(PyRuntimeError::new_err)?;
        Ok(self.observe(py))
    }
    /// A finished evaluation slot can immediately begin the next fixed seed.
    /// Return just the new rows so live games retain their exact observations.
    fn refill<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
        seeds: Vec<u64>,
        games: Vec<GameId>,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        if self.auto
            || self.prepared
            || indices.is_empty()
            || indices.len() != seeds.len()
            || indices.len() != games.len()
            || indices.windows(2).any(|w| w[0] >= w[1])
            || indices
                .iter()
                .any(|&i| !self.lanes.get(i).is_some_and(|lane| lane.finished))
            || !games.iter().all(games::valid)
        {
            return Err(PyValueError::new_err(
                "Expected sorted completed evaluation lanes with one seed and game each",
            ));
        }
        let mut rows = vec![0f32; indices.len() * ROW];
        let replacements = seeds
            .into_iter()
            .zip(games)
            .zip(rows.as_chunks_mut::<ROW>().0)
            .map(|((seed, game), row)| {
                Lane::new(seed, game, Episode::default(), self.tokenized, row)
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(PyRuntimeError::new_err)?;
        for ((i, lane), row) in indices
            .into_iter()
            .zip(replacements)
            .zip(rows.as_chunks::<ROW>().0)
        {
            self.lanes[i] = lane;
            self.rows[i * ROW..(i + 1) * ROW].copy_from_slice(row);
        }
        Ok(PyByteArray::new(py, bytemuck::cast_slice(&rows)))
    }
    fn episodes(&self) -> PyResult<Vec<Episode>> {
        if !self.auto {
            return Err(PyValueError::new_err("Only training lanes are resumable"));
        }
        Ok(self
            .lanes
            .iter()
            .map(|l| (l.episodes, l.history.clone()))
            .collect())
    }
    fn credited(&self) -> Vec<Vec<(i64, &'static str)>> {
        self.lanes.iter().map(|l| l.clears.keys()).collect()
    }
    fn reward_state(&self) -> Vec<(usize, bool)> {
        self.lanes
            .iter()
            .map(|l| (l.clears.paid, l.clears.won))
            .collect()
    }
    /// A change applies on the next natural reset. Live games are unchanged.
    fn next_stakes(&mut self, stakes: Vec<u8>) -> PyResult<()> {
        if !self.auto
            || self.prepared
            || stakes.len() != self.lanes.len()
            || stakes.iter().any(|s| !(1..=8).contains(s))
        {
            return Err(PyValueError::new_err(
                "Expected a stake from 1 to 8 for each training lane between decisions",
            ));
        }
        for (lane, stake) in self.lanes.iter_mut().zip(stakes) {
            lane.next_stake = stake;
        }
        Ok(())
    }
    fn games(&self) -> Vec<GameId> {
        self.lanes.iter().map(|l| l.game).collect()
    }
    /// Explain one candidate before advancing the game. Hidden identities
    /// stay hidden in the trace, just as they do in the policy input.
    fn describe<'py>(
        &self,
        py: Python<'py>,
        lane: usize,
        choice: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let l = self
            .lanes
            .get(lane)
            .ok_or_else(|| PyValueError::new_err("Unknown lane"))?;
        if !self.prepared || choice >= l.options.len() {
            return Err(PyValueError::new_err(
                "Expected an available move in a live game",
            ));
        }
        let a = l.options[choice];
        let gs = &l.env.game().gs;
        let item = PyDict::new(py);
        let name = |card: &Card| {
            if card.facing == Facing::Back {
                "?"
            } else {
                card.name()
            }
        };
        let show = |card: &Card| {
            if card.facing == Facing::Back {
                return "?".to_owned();
            }
            if let Some(b) = card.base.filter(|_| !card.is_stone()) {
                return format!("{}{}", b.value.letter(), b.suit.letter());
            }
            card.name().to_owned()
        };
        let blind = if gs.phase == Phase::BlindSelect {
            gs.blind_on_deck
                .and_then(|s| gs.round_resets.blind_choice(s))
        } else {
            gs.blind.as_ref().and_then(|b| b.key)
        };
        item.set_item("phase", gs.phase.name())?;
        item.set_item("slot", gs.blind_on_deck.map(|s| s.name()))?;
        item.set_item("ante", gs.round_resets.ante)?;
        item.set_item("blind", blind.map(|b| b.get().name))?;
        item.set_item("dollars", gs.dollars)?;
        item.set_item(
            "jokers",
            gs.areas.jokers().iter().map(name).collect::<Vec<_>>(),
        )?;
        item.set_item("hand", gs.areas.hand().iter().map(show).collect::<Vec<_>>())?;
        item.set_item("type", a.action_type.index())?;
        item.set_item("action", a.action_type.name())?;
        item.set_item("entity", a.entity_target)?;
        item.set_item("target", features::target(gs, a).map(show))?;
        item.set_item("cards", a.card_target.map(|s| s.to_vec()))?;
        Ok(item)
    }
}
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Batch>()?;
    m.add_class::<targets::TargetOps>()?;
    m.add_class::<targets::TargetTable>()?;
    m.add("CPU_SIMD", cfg!(target_feature = "avx2"))?;
    m.add("END_ON_WIN", END_ON_WIN)?;
    m.add("MAX_FREE_MOVES", DEFAULT_MAX_FREE_MOVES)?;
    m.add("META", META)?;
    m.add("FIRST_BLIND", 0)?;
    m.add("FIRST_ANTE", 7)?;
    m.add("FIRST_WIN", 8)?;
    m.add("CREDITED_BLIND", 9)?;
    m.add("STAKE", 15)?;
    m.add("PAID_COUNT", 16)?;
    let names = jackdaw_env::action::ActionType::ALL.map(|action| action.name());
    m.add("ACTIONS", names.to_vec())?;
    m.add("TAGS", jackdaw_data::TAGS.len())?;
    m.add("BLINDS", jackdaw_data::BLINDS.len())?;
    m.add("TOKEN_PREFIX", tokens::PREFIX)?;
    m.add("TOKEN_WIDTH", tokens::WIDTH)?;
    m.add("REFERENCE_WIDTH", tokens::REFS)?;
    m.add("STATE", STATE)?;
    m.add("KINDS", KINDS)?;
    m.add("WIDTH", WIDTH)?;
    m.add("ACTION_VERSION", jackdaw_env::ACTION_VERSION)?;
    m.add("CENTERS", jackdaw_data::CENTERS.len())?;
    Ok(())
}
